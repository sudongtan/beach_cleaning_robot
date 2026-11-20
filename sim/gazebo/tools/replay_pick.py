#!/usr/bin/env python3
"""R2 replay (notes/logs/replay.md "R2 non-sim part"): re-run a row's picks from their R1 snapshots in a
running sim, without the walk between them. Cases come from replay_cases.py; per case: every scene object to
its case pose (Gazebo set_pose), the robot teleported to the snapshot pose and left to stand still, basket
items set relative to it, the person's loop phase matched, then /grasp/pick on the world-model item at the
target and what the row did next (store into the row's compartment, put back, or nothing). A held item is
put back (else detached) at the end of the case. The rig never commands the arm; its difference from the
snapshot's joints is logged. Run on the full skeleton with the task stopped:
`KEEP=1 TOOL=replay_pick.py nav_walk_test.sh 5 r2 --cases cases_s5.json --out replay_s5.jsonl`.

    replay_pick.py --seed 5 --cases cases_s5.json --out replay_s5.jsonl [--only 0,3] [--reset teleport|walk]

One JSON line per case: status (ran | skipped + reason), drift at the pick goal, phase wait, wall time,
the pick (success, message, class), the held-item offset in the jaw-tips frame, the next action's result.
replay_fidelity.py compares them with the row.
"""

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from beach_interfaces.action import PickObject, PlaceObject
from beach_interfaces.msg import WorldModel
from beach_interfaces.srv import SimAttach
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.transport13 import Node as GzNode
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_msgs.msg import String

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
from replay_cases import TipsFK, message_class, quat_mul, quat_to_R  # noqa: E402

ROBOT = 'beach_robot'
ARM = ['arm_waist', 'arm_shoulder', 'arm_elbow', 'arm_forearm_roll', 'arm_wrist_angle', 'arm_wrist_rotate']
TIMEOUT_MS = 2000


def centre(pose, height):
    """Gazebo model origin [x y z qx qy qz qw] -> the bbox centre the recorder stores (+ R (0, 0, h/2))."""
    return (np.array(pose[:3]) + quat_to_R(*pose[3:7]) @ np.array([0.0, 0.0, height / 2.0])).tolist()


def rpy_quat(r, p, y):
    cr, sr, cp, sp, cy, sy = (math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2),
                              math.cos(y / 2), math.sin(y / 2))
    return [sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy]


def yaw_of(q):
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def phase_wait(t, phase, period):
    """Sim seconds from t until the person's loop is at `phase` again."""
    return (phase - t % period) % period


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--cases', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', default='', help='case numbers, comma separated')
    ap.add_argument('--view-m', type=float, default=0.8, help='look at the item from this far first (teleport)')
    ap.add_argument('--reset', choices=['teleport', 'walk'], default='teleport')
    ap.add_argument('--phase-tol', type=float, default=0.25)
    ap.add_argument('--still-speed', type=float, default=0.02, help='m/s, base speed for "standing still"')
    ap.add_argument('--still-s', type=float, default=1.0, help='sim s window for "standing still" (task.yaml settle_s)')
    ap.add_argument('--still-radius', type=float, default=0.02, help='m, max xy distance from the window mean (task.yaml settle_band_m)')
    ap.add_argument('--setup-est', type=float, default=15.0, help='sim s a setup takes (for the case order)')
    ap.add_argument('--world', default='beach')
    a, _ = ap.parse_known_args()
    cases = json.loads(Path(a.cases).read_text())
    if a.only:
        keep = {int(v) for v in a.only.split(',')}
        cases = [c for c in cases if c['case'] in keep]
    rclpy.init()
    n = Node('replay_pick', parameter_overrides=[Parameter('use_sim_time', value=True)])
    st = {'q': None, 'wm': [], 'base': None, 'base_t': None, 'v': None, 'still_since': None, 'clock': None,
          'poses': {}, 'safety': set(), 'vz': [], 'xy': []}

    def on_base(m):
        p = m.pose.pose.position
        t = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
        if st['base'] is not None and t > st['base_t']:
            b = st['base'].pose.pose.position
            st['v'] = math.hypot(p.x - b.x, p.y - b.y) / (t - st['base_t'])
            st['vz'] = [x for x in st['vz'] if t - x[0] <= 5.0] + [(t, st['v'], p.z)]
            # still: over the last --still-s every xy sample stays within --still-radius of their mean
            # (a per-sample speed against --still-speed read a 1-2 cm sway in place as walking, s0 c4; 1 cm over 2 s
            # rejected robot_lab's ~1.2 cm/s creep at a dune pose, s7 c0: the task's own settle is 1 s, 2 cm band)
            st['xy'] = [x for x in st['xy'] if t - x[0] <= a.still_s] + [(t, p.x, p.y)]
            w = st['xy']
            mx, my = sum(x[1] for x in w) / len(w), sum(x[2] for x in w) / len(w)
            if t - w[0][0] >= 0.9 * a.still_s and max(math.hypot(x[1] - mx, x[2] - my) for x in w) <= a.still_radius:
                st['still_since'] = st['still_since'] if st['still_since'] is not None else t - a.still_s
            else:
                st['still_since'], st['xy'] = None, []
        st['base'], st['base_t'] = m, t

    n.create_subscription(Odometry, '/sim/ground_truth/pose', on_base, 10)
    n.create_subscription(JointState, '/joint_states', lambda m: st.update(q=dict(zip(m.name, m.position))), 50)
    n.create_subscription(WorldModel, '/world_model', lambda m: st.update(wm=list(m.items)), 10)
    n.create_subscription(String, '/safety/state',
                          lambda m: (st['safety'].add(m.data), st.update(safety_now=m.data)),
                          QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    n.create_subscription(Clock, '/clock', lambda m: st.update(clock=m.clock.sec + 1e-9 * m.clock.nanosec), 10)
    gz = GzNode()
    gz.subscribe(Pose_V, f'/world/{a.world}/pose/info', lambda m: st.update(poses={
        p.name: [p.position.x, p.position.y, p.position.z,
                 p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w] for p in reversed(m.pose)}))
    fk = TipsFK()
    pick = ActionClient(n, PickObject, '/grasp/pick')
    place = ActionClient(n, PlaceObject, '/grasp/place')
    detach = n.create_client(SimAttach, '/sim/detach')
    pick.wait_for_server(timeout_sec=60.0)
    place.wait_for_server(timeout_sec=60.0)

    def spin(sec):
        t0 = time.monotonic()
        while time.monotonic() - t0 < sec:
            rclpy.spin_once(n, timeout_sec=0.05)

    def sim_now():
        while st['clock'] is None:
            rclpy.spin_once(n, timeout_sec=0.1)
        return st['clock']

    def set_poses(poses):
        """[(name, xyz, quat)] -> the names that failed. In a fresh process (gz_set_poses.py): in this one a
        gz node answered only its first set_pose request (r2_setpose_probe.py, 2026-11-20)."""
        if not poses:
            return []
        r = subprocess.run([sys.executable, str(TOOLS / 'gz_set_poses.py'), '--world', a.world,
                            '--timeout-ms', str(TIMEOUT_MS)],
                           input=json.dumps([[n_, list(map(float, x)), list(map(float, q))] for n_, x, q in poses]),
                           capture_output=True, text=True, check=False)
        try:
            return json.loads(r.stdout.strip().splitlines()[-1])
        except (IndexError, ValueError):
            return [p[0] for p in poses]

    def run(client, goal):
        f = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(n, f)
        r = f.result().get_result_async()
        rclpy.spin_until_future_complete(n, r, timeout_sec=900.0)
        return r.result().result if r.done() else None

    def set_scene(case, srcs):
        poses = []
        for sid, s in case['scene'].items():
            if s['src'] not in srcs:
                continue
            if 'pose6' in s:
                xyz, quat = s['pose6'][:3], rpy_quat(*s['pose6'][3:6])
            elif 'rel' in s:
                b = st['base'].pose.pose
                bq = [b.orientation.x, b.orientation.y, b.orientation.z, b.orientation.w]
                xyz = (np.array([b.position.x, b.position.y, b.position.z]) + quat_to_R(*bq) @ s['rel'][:3]).tolist()
                quat = quat_mul(bq, s['rel'][3:7])
            else:
                xyz, quat = s['pose'][:3], (s['pose'][3:7] if len(s['pose']) >= 7 else [0, 0, 0, 1])
            poses.append((sid, xyz, quat))
        return set_poses(poses)

    def wait_still(timeout):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            rclpy.spin_once(n, timeout_sec=0.05)
            if st['still_since'] is not None and st['base_t'] - st['still_since'] >= a.still_s:
                return True
        return False

    def wm_item(case):
        """The world-model item at the case's target pose (within 1 cm), waiting up to 30 s; then the
        nearest item on the ground with the case's scene id (not required to be seen just now: the item
        may be outside the camera's view from the pick pose; wm_err_m logs the cost). The world model
        averages an item's position over every detection within dedup_radius_m (0.55 m), so an item
        the row had moved keeps part of its old position (R2 seed 3, 2026-11-20: 2 skips). Returns
        (item, distance to the target)."""
        t = case['scene'][case['scene_id']]
        target = np.array(t.get('centre', t['pose'])[:3])        # the world model holds bbox centres
        dist = lambda it: float(np.linalg.norm(np.array([it.pose.pose.position.x, it.pose.pose.position.y,
                                                         it.pose.pose.position.z]) - target))
        t0 = time.monotonic()
        while time.monotonic() - t0 < 30.0:
            rclpy.spin_once(n, timeout_sec=0.1)
            near = [(dist(it), it) for it in st['wm'] if dist(it) <= 0.01]
            if near:
                return min(near, key=lambda x: x[0])[::-1]
        t1 = time.monotonic()
        while time.monotonic() - t1 < 5.0:
            rclpy.spin_once(n, timeout_sec=0.1)
            same = [(dist(it), it) for it in st['wm'] if it.scene_id == case['scene_id'] and it.status in (0, 3)]
            if same:
                return min(same, key=lambda x: x[0])[::-1]
        return None

    def offset(sid, size):
        """The held item's offset in the jaw-tips frame now (ground-truth base, measured joints, gz item pose),
        at the bbox centre as the row's (replay_cases.TipsFK on the recorder's pose)."""
        spin(1.0)
        if sid not in st['poses'] or st['base'] is None or st['q'] is None:
            return None
        b = st['base'].pose.pose
        snap = {'arm': {j: st['q'][j] for j in ARM if j in st['q']},
                'robot': {'x': b.position.x, 'y': b.position.y, 'z': b.position.z,
                          'quat': [b.orientation.x, b.orientation.y, b.orientation.z, b.orientation.w]},
                'item_pose': {'pose': centre(st['poses'][sid], size[2]) + list(st['poses'][sid][3:7]), 'size': size}}
        return fk.offset(snap), fk.long_axis(snap)

    def release(sid, iid):
        r = run(place, PlaceObject.Goal(target=PlaceObject.Goal.GROUND, item_id=iid, bin_id=''))
        if r and r.success:
            return 'put_back'
        if detach.wait_for_service(timeout_sec=5.0):
            f = detach.call_async(SimAttach.Request(object_id=sid))
            rclpy.spin_until_future_complete(n, f, timeout_sec=10.0)
            if f.done() and f.result().success:
                return 'detached'
        return 'still_held'

    def one(case):
        rec = {'case': case['case'], 'seed': a.seed, 't_row': case['t'], 'scene_id': case['scene_id'],
               'status': 'ran'}
        w0 = time.monotonic()
        r = case['robot']
        rec['scene_set_failed'] = set_scene(case, {'target', 'neighbour', 'placed', 'last', 'sdf'})
        if a.reset == 'teleport':
            # First look at the item from the row's approach distance: from the pick pose it lies under the
            # camera's view (camera 20 deg down, ~47 deg lower edge; the item ~60 deg down), so a fresh world
            # model never detects it (R2 seed 1, 2026-11-20: nearest item 0.67 m). The task approaches from
            # standoff_m 0.7 (config/task.yaml); stand 0.8 m from the item, facing it, then wait for it.
            c = np.array(case['scene'][case['scene_id']].get('centre', case['scene'][case['scene_id']]['pose'])[:3])
            yaw = math.atan2(c[1] - r['y'], c[0] - r['x'])
            v = [c[0] - a.view_m * math.cos(yaw), c[1] - a.view_m * math.sin(yaw), r['z'] + 0.02]
            rec['scene_set_failed'] += set_poses([(ROBOT, v, [0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)])])
            st['still_since'], st['xy'] = None, []
            rec['view_still'] = wait_still(30.0)
            t1 = time.monotonic()
            while time.monotonic() - t1 < 10.0 and not any(
                    it.scene_id == case['scene_id'] and it.status in (0, 3) for it in st['wm']):
                rclpy.spin_once(n, timeout_sec=0.1)
            rec['view_seen'] = any(it.scene_id == case['scene_id'] and it.status in (0, 3) for it in st['wm'])
        # A second teleport if the robot isn't still within 30 s (R2 2026-11-20: seed 5 case 1 stood in
        # one run and not in the next)
        for _ in range(2):
            if a.reset == 'teleport':
                rec['scene_set_failed'] += set_poses([(ROBOT, [r['x'], r['y'], r['z'] + 0.02], r['quat'])])
            else:
                subprocess.run([sys.executable, str(TOOLS / 'goto.py'), f"{r['x']},{r['y']}", '--yaw', str(r['yaw']),
                                '--tol', '0.03', '--seed', str(a.seed), '--accel', '0.3', '--ang-accel', '0.5'],
                               check=False)
            st['still_since'], st['xy'] = None, []
            if wait_still(30.0):
                break
            rec['stand_retries'] = rec.get('stand_retries', 0) + 1
        else:
            # diagnostics (R2 seed 3 case 6, 2026-11-20: two teleports, never still): base speed and
            # height over the last 5 s sim
            v, z = [x[1] for x in st['vz']], [x[2] for x in st['vz']]
            rec.update(status='skipped', reason='not_standing', wall_s=round(time.monotonic() - w0, 1),
                       last5s=({'v_median': round(float(np.median(v)), 4), 'v_max': round(max(v), 4),
                                'z_min': round(min(z), 4), 'z_max': round(max(z), 4), 'n': len(v)} if v else None))
            return rec
        rec['scene_set_failed'] += set_scene(case, {'basket', 'target', 'neighbour'})
        spin(1.0)
        found = wm_item(case)
        it = found[0] if found else None
        if it is not None:
            rec['wm_err_m'] = round(found[1], 4)
        if it is None:
            # diagnostics: the nearest world-model item and where the item settled (gz centre)
            t = case['scene'][case['scene_id']]
            target = np.array(t.get('centre', t['pose'])[:3])
            d = [float(np.linalg.norm(np.array([i.pose.pose.position.x, i.pose.pose.position.y,
                                                i.pose.pose.position.z]) - target)) for i in st['wm']]
            gz = st['poses'].get(case['scene_id'])
            rec.update(status='skipped', reason='not_in_world_model', wall_s=round(time.monotonic() - w0, 1),
                       wm_nearest_m=round(min(d), 4) if d else None, wm_items=len(d),
                       settled_centre=[round(v, 4) for v in centre(gz, case['size'][2])] if gz else None)
            return rec
        if case['person_period']:
            t0 = sim_now()
            rec['phase_wait_s'] = round(phase_wait(t0, case['person_phase'], case['person_period']), 2)
            while abs(math.remainder(sim_now() % case['person_period'] - case['person_phase'],
                                     case['person_period'])) > a.phase_tol:
                rclpy.spin_once(n, timeout_sec=0.02)
        b = st['base'].pose.pose
        bq = [b.orientation.x, b.orientation.y, b.orientation.z, b.orientation.w]
        rec['drift'] = {'xy_m': round(math.hypot(b.position.x - r['x'], b.position.y - r['y']), 4),
                        'z_m': round(b.position.z - r['z'], 4),
                        'yaw_rad': round(math.remainder(yaw_of(bq) - r['yaw'], 2 * math.pi), 4)}
        if st['q']:
            rec['arm_diff_rad'] = round(max(abs(st['q'][j] - case['arm'][j]) for j in ARM
                                            if j in st['q'] and j in case['arm']), 4)
        st['safety'] = {st['safety_now']} if st.get('safety_now') else set()   # latched: no repeat
        res = run(pick, PickObject.Goal(id=it.id, pose=it.pose, size=it.size))
        rec['pick'] = {'success': bool(res and res.success), 'message': res.message if res else 'no result'}
        rec['pick']['class'] = message_class(rec['pick']['message'])
        held = rec['pick']['success']
        if held:
            rec['offset'], rec['long_axis'] = offset(case['scene_id'], case['size']) or (None, None)
        nxt = case['row']['next']
        if held and nxt['action'] == 'store':
            res = run(place, PlaceObject.Goal(target=PlaceObject.Goal.COMPARTMENT, item_id=it.id, bin_id=nxt['bin']))
            rec['next'] = {'action': 'store', 'success': bool(res and res.success),
                           'message': res.message if res else 'no result'}
            held = not rec['next']['success']
        elif held and nxt['action'] == 'put_back':
            rec['next'] = {'action': 'put_back'}
        if held:
            rec['release'] = release(case['scene_id'], it.id)
        rec['safety_seen'] = sorted(st['safety'])
        rec['wall_s'] = round(time.monotonic() - w0, 1)
        return rec

    todo = list(cases)
    with open(a.out, 'a') as out:
        while todo:
            if any(c['person_period'] for c in todo):
                t = sim_now() + a.setup_est
                c = min(todo, key=lambda c: phase_wait(t, c['person_phase'], c['person_period'])
                        if c['person_period'] else 0.0)
            else:
                c = todo[0]
            todo.remove(c)
            rec = one(c)
            print(json.dumps(rec), flush=True)
            out.write(json.dumps(rec) + '\n')
            out.flush()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
