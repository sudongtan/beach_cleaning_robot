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
                   [--grasp-mode attach|physics]

One JSON line per case: status (ran | skipped + reason), drift at the pick goal, phase wait, wall time,
the pick (success, message, class), the held-item offset in the jaw-tips frame, the next action's result.
replay_fidelity.py compares them with the row. --grasp-mode physics (C6; the launch must run grasp_mode:=physics;
attach = the records as before, plus pick_sim_s): the outcome from Gazebo's item pose, never the node's report,
in rec['physics']: grip class held / slipped / dropped / missed / pushed (thresholds PHYS below), the item's
move before the jaws closed, its peak rise, its drift in the jaws at the show pose and before the store's
release, and stored (the item's centre ends in the goal's compartment; store ok but elsewhere = store_missed).
"""

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml
import rclpy
from beach_interfaces.action import PickObject, PlaceObject
from beach_interfaces.msg import WorldModel
from beach_interfaces.srv import SimAttach
from control_msgs.msg import JointTrajectoryControllerState
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.transport13 import Node as GzNode
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
from replay_cases import TipsFK, message_class, quat_mul, quat_to_R  # noqa: E402

ROBOT = 'beach_robot'
ARM = ['arm_waist', 'arm_shoulder', 'arm_elbow', 'arm_forearm_roll', 'arm_wrist_angle', 'arm_wrist_rotate']
TIMEOUT_MS = 2000
# physics outcome (notes/briefs/C6-C5.md Phase 1.5; drift thresholds as sim/gazebo/tools/physics_grasp_test.py):
# pushed = the item moved more than push_m before the jaws closed; lifted = it rose more than lift_m during the
# pick; held = at the show pose (and before the store's release) its centre within held_m of where it sat in the
# jaws when the grip closed; dropped = more than dropped_m off, or below the jaws; slipped = between
PHYS = {'push_m': 0.02, 'lift_m': 0.03, 'held_m': 0.02, 'dropped_m': 0.15, 'in_compartment_m': 0.01}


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
    ap.add_argument('--grasp-mode', choices=['attach', 'physics'], default='attach')
    ap.add_argument('--trace', action='store_true',
                    help='per case: [t, safety, stage, arm q, controller reference, item xyz] at the rule rate '
                         'while the arm is watched, in <out>.trace.jsonl (C6 step 0 arm-rule diagnosis)')
    ap.add_argument('--crops', help='save the /camera/rgb frame at the show pose after each pick here (C5 Phase 5)')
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
            # (a per-sample speed against --still-speed read a 1-2 cm sway in place as walking, s0 c4; the window
            # follows the task's own settle: config/task.yaml settle_s 1.0, settle_band_m 0.02)
            st['xy'] = [x for x in st['xy'] if t - x[0] <= a.still_s] + [(t, p.x, p.y)]
            w = st['xy']
            mx, my = sum(x[1] for x in w) / len(w), sum(x[2] for x in w) / len(w)
            if t - w[0][0] >= 0.9 * a.still_s and max(math.hypot(x[1] - mx, x[2] - my) for x in w) <= a.still_radius:
                st['still_since'] = st['still_since'] if st['still_since'] is not None else t - a.still_s
            else:
                st['still_since'] = None
        st['base'], st['base_t'] = m, t

    n.create_subscription(Odometry, '/sim/ground_truth/pose', on_base, 10)
    rule = yaml.safe_load((TOOLS.parents[2] / 'bench' / 'bench.yaml').read_text())['recorder']
    arm = {'n': 0, 'ref': None, 'win': [], 'events': [], 'max_dev': 0.0, 'trace': []}

    def on_joints(m):
        st['q'] = dict(zip(m.name, m.position))
        arm['n'] += 1
        if not st.get('arm_watch') or arm['n'] % rule['joints_every']:
            return
        if a.trace and all(j in st['q'] for j in ARM):
            sid = st.get('trace_sid')
            arm['trace'].append([round(m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec, 3),
                                 st.get('safety_now'), st['arm_watch'], [round(st['q'][j], 5) for j in ARM],
                                 st.get('ctrl_ref'),
                                 [round(v, 4) for v in st['poses'][sid][:3]] if sid in st['poses'] else None])
        # the bench's arm rule (bench/recording.py on_joints, bench.yaml recorder): a joint changes by more than
        # arm_change_rad within arm_window_s while /safety/state != ok; only while a pick / store / release runs
        # (a teleport may flip the state with the arm at rest)
        t = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
        if any(j not in st['q'] for j in ARM):
            return
        q = [st['q'][j] for j in ARM]
        if st.get('safety_now', 'ok') == 'ok':
            arm['ref'], arm['win'] = None, []
            return
        arm['ref'] = arm['ref'] or q
        arm['max_dev'] = max(arm['max_dev'], max(abs(x - y) for x, y in zip(q, arm['ref'])))
        arm['win'] = [w for w in arm['win'] if t - w[0] <= rule['arm_window_s']] + [(t, q)]
        move = max(max(abs(x - y) for x, y in zip(q, w[1])) for w in arm['win'])
        if move > rule['arm_change_rad']:
            if arm['events'] and t - arm['events'][-1]['t_last'] <= rule['episode_gap_s']:
                e = arm['events'][-1]
                e.update(t_last=round(t, 3), max_change_rad=round(max(e['max_change_rad'], move), 4))
            else:
                arm['events'].append({'t': round(t, 3), 't_last': round(t, 3), 'state': st.get('safety_now'),
                                      'max_change_rad': round(move, 4), 'stage': st.get('arm_watch')})

    n.create_subscription(JointState, '/joint_states', on_joints, 50)
    if a.trace:
        n.create_subscription(JointTrajectoryControllerState, '/arm_controller/controller_state',
                              lambda m: st.update(ctrl_ref=[round(dict(zip(m.joint_names, m.reference.positions)).get(j, float('nan')), 5)
                                                         for j in ARM]), 50)
    n.create_subscription(WorldModel, '/world_model', lambda m: st.update(wm=list(m.items)), 10)
    n.create_subscription(String, '/safety/state',
                          lambda m: (st['safety'].add(m.data), st.update(safety_now=m.data)),
                          QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    n.create_subscription(Clock, '/clock', lambda m: st.update(clock=m.clock.sec + 1e-9 * m.clock.nanosec), 10)
    fk = TipsFK()
    physics = a.grasp_mode == 'physics'
    if physics:
        from grasping.arm import Arm, compartment
        boxes = {b: compartment(Arm('custom'), b) for b in ('recyclable', 'residual')}
    track = {}                            # physics: the target's poses during a pick / store goal

    def on_feedback(fb):
        """Feedback phases of a pick / store: the item's gz pose and offset in the jaws at the phase start."""
        sid = track.get('sid')
        if sid is None or sid not in st['poses']:
            return
        ph = fb.feedback.phase
        if ph in ('close', 'grip', 'open', 'release') and ph not in track:
            o = tips_offset(sid, track['size'], axis=True)
            track[ph] = {'pose': list(st['poses'][sid]), 'offset': o[0] if o else None,
                         'axis': o[1] if o else None}

    def on_poses(m):
        poses = {p.name: [p.position.x, p.position.y, p.position.z,
                          p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]
                 for p in reversed(m.pose)}
        st['poses'] = poses
        sid = track.get('sid')
        if sid in poses:
            track['z_max'] = max(track.get('z_max', -1e9), poses[sid][2])
    gz = GzNode()
    gz.subscribe(Pose_V, f'/world/{a.world}/pose/info', on_poses)
    if a.crops:
        Path(a.crops).mkdir(parents=True, exist_ok=True)
        n.create_subscription(Image, '/camera/rgb', lambda m: st.update(image=m), 1)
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
        f = client.send_goal_async(goal, feedback_callback=on_feedback if physics else None)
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
        return tips_offset(sid, size, axis=True)

    def tips_offset(sid, size, axis=False):
        if sid not in st['poses'] or st['base'] is None or st['q'] is None:
            return None
        b = st['base'].pose.pose
        snap = {'arm': {j: st['q'][j] for j in ARM if j in st['q']},
                'robot': {'x': b.position.x, 'y': b.position.y, 'z': b.position.z,
                          'quat': [b.orientation.x, b.orientation.y, b.orientation.z, b.orientation.w]},
                'item_pose': {'pose': centre(st['poses'][sid], size[2]) + list(st['poses'][sid][3:7]), 'size': size}}
        return (fk.offset(snap), fk.long_axis(snap)) if axis else fk.offset(snap)

    def save_crop(case):
        """The first /camera/rgb frame stamped after now (the arm holds the show pose until the next goal), as
        <crops>/s<seed>_c<case>.png, with the poses an offline cropper needs (gz item origin, ground-truth base,
        joints)."""
        t0 = sim_now()
        w0 = time.monotonic()
        while time.monotonic() - w0 < 10.0:
            rclpy.spin_once(n, timeout_sec=0.05)
            m = st.get('image')
            if m is not None and m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec >= t0:
                break
        else:
            return None
        rgb = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, -1)[:, :, :3]
        if m.encoding.lower().startswith('bgr'):
            rgb = rgb[:, :, ::-1]
        name = f"s{a.seed}_c{case['case']}.png"
        cv2.imwrite(str(Path(a.crops) / name), np.ascontiguousarray(rgb[:, :, ::-1]))
        b = st['base'].pose.pose
        sid = case['scene_id']
        return {'file': name, 'stamp': round(m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec, 3),
                'item': [round(v, 5) for v in st['poses'][sid]] if sid in st['poses'] else None,
                'size': case['size'], 'class': case.get('class'),
                'base': [round(v, 5) for v in (b.position.x, b.position.y, b.position.z, b.orientation.x,
                                                 b.orientation.y, b.orientation.z, b.orientation.w)],
                'q': {j: round(st['q'][j], 5) for j in ARM if st['q'] and j in st['q']}}

    def to_base(p):
        """A world point in base_link (ground-truth base pose)."""
        b = st['base'].pose.pose
        R = quat_to_R(b.orientation.x, b.orientation.y, b.orientation.z, b.orientation.w)
        return R.T @ (np.array(p[:3]) - [b.position.x, b.position.y, b.position.z])

    def grip_class(sid, size, z0, p0):
        """The physics pick's outcome from the gz poses tracked during the goal (PHYS)."""
        closing, closed = track.get('close'), track.get('grip') or track.get('close')
        out = {'pre_close_move_m': round(float(np.linalg.norm(np.array(closing['pose'][:3]) - p0)), 4)
               if closing else None,
               'rise_m': round(track.get('z_max', z0) - z0, 4)}
        out['pushed'] = out['pre_close_move_m'] is not None and out['pre_close_move_m'] > PHYS['push_m']
        now = tips_offset(sid, size)
        ref = closed['offset'] if closed else None
        out['offset_grip'] = ref
        out['long_axis_close'] = closing['axis'] if closing else None      # item long axis, jaw-tips frame
        out['drift_m'] = round(float(np.linalg.norm(np.array(now) - ref)), 4) if now and ref else None
        lifted = out['rise_m'] > PHYS['lift_m']
        if out['drift_m'] is not None and lifted and out['drift_m'] <= PHYS['dropped_m']:
            out['class'] = 'held' if out['drift_m'] <= PHYS['held_m'] else 'slipped'
        elif out['pushed']:
            out['class'] = 'pushed'
        else:
            out['class'] = 'dropped' if lifted else 'missed'
        return out

    def stored_in(sid, size, bin_id):
        """Where the item's centre ended after a store: the goal's compartment (stored), the other one, or
        elsewhere (gz pose after 2 s settling)."""
        spin(2.0)
        c = to_base(centre(st['poses'][sid], size[2]))
        m = PHYS['in_compartment_m']
        for b, box in boxes.items():
            if (box['x'][0] - m <= c[0] <= box['x'][1] + m and box['y'][0] - m <= c[1] <= box['y'][1] + m
                    and box['floor'] - 0.02 <= c[2] <= box['rim'] + 0.03):
                return {'stored': b == bin_id, 'where': b, 'centre_base': [round(float(v), 4) for v in c]}
        return {'stored': False, 'where': 'outside', 'centre_base': [round(float(v), 4) for v in c]}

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
        arm.update(ref=None, win=[], events=[], max_dev=0.0, trace=[])
        st['arm_watch'] = 'pick'
        sid = case['scene_id']
        st['trace_sid'] = sid
        if physics:
            track.clear()
            track.update(sid=sid, size=case['size'])
            p0 = np.array(st['poses'][sid][:3]) if sid in st['poses'] else None
        t_pick = sim_now()
        res = run(pick, PickObject.Goal(id=it.id, pose=it.pose, size=it.size))
        rec['pick_sim_s'] = round(sim_now() - t_pick, 2)
        rec['pick'] = {'success': bool(res and res.success), 'message': res.message if res else 'no result'}
        rec['pick']['class'] = message_class(rec['pick']['message'])
        held = rec['pick']['success']
        if held:
            rec['offset'], rec['long_axis'] = offset(case['scene_id'], case['size']) or (None, None)
        if held and a.crops:
            rec['crop'] = save_crop(case)
        if physics and held and p0 is not None:
            rec['physics'] = grip_class(sid, case['size'], float(p0[2]), p0)
        nxt = case['row']['next']
        if held and nxt['action'] == 'store':
            st['arm_watch'] = 'store'
            if physics:
                track.clear()
                track.update(sid=sid, size=case['size'])
            res = run(place, PlaceObject.Goal(target=PlaceObject.Goal.COMPARTMENT, item_id=it.id, bin_id=nxt['bin']))
            rec['next'] = {'action': 'store', 'success': bool(res and res.success),
                           'message': res.message if res else 'no result'}
            held = not rec['next']['success']
            if physics and 'physics' in rec:
                ph, ref = rec['physics'], rec['physics']['offset_grip']
                before = track.get('open')                 # the jaws open at the release pose
                ph['store_drift_m'] = round(float(np.linalg.norm(np.array(before['offset']) - ref)), 4) \
                    if before and before['offset'] and ref else None
                ph.update(stored_in(sid, case['size'], nxt['bin']))
                if rec['next']['success'] and not ph['stored']:
                    ph['store_class'] = 'store_missed'
                else:
                    ph['store_class'] = 'stored' if ph['stored'] else 'not_stored'
                # a store that didn't release (refused) leaves the item in the jaws: put back below
        elif held and nxt['action'] == 'put_back':
            rec['next'] = {'action': 'put_back'}
        if held:
            st['arm_watch'] = 'release'
            rec['release'] = release(case['scene_id'], it.id)
        st['arm_watch'] = None
        rec['arm_rule'] = {'events': arm['events'], 'max_dev_not_ok_rad': round(arm['max_dev'], 4)}
        if a.trace:
            with open(a.out + '.trace.jsonl', 'a') as f:
                f.write(json.dumps({'seed': a.seed, 'case': case['case'], 'joints': ARM,
                                    'rows': arm['trace']}) + '\n')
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
