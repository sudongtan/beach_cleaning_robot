#!/usr/bin/env python3
"""P3 (notes/briefs/D1_probes.md): does each arm joint settle under the controllers with the body held still?

Runs on a live stack started with the root held (bridge.yaml probe.hold_base_m via BEACH_BRIDGE_OVERRIDES).
For each arm joint in turn: from the current pose, a FollowJointTrajectory goal to arm_controller that moves
only that joint by --step rad in `--dur` s, toward arm_poses.yaml `ground_front` (the direction of the A0
collision-checked rest -> ground_front move; + where they're equal), then waits --settle s. /joint_states
(header stamps, sim time) is recorded throughout; probe_logic.judge_arm_step decides per joint.

    python3 sim/isaac/probes/arm_probe.py --out DIR [--step 0.2] [--dur 1.0] [--settle 1.0]

Writes DIR/arm_probe.json (per joint: verdict, details, the trace) and prints one line per joint and
'P3 ARM PASS' / 'P3 ARM FAIL'. Exit 0 = pass. Simulator-agnostic (ROS only): the same probe runs on Gazebo.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ISAAC = HERE.parent
REPO = ISAAC.parents[1]
sys.path.insert(0, str(ISAAC))
import probe_logic  # noqa: E402

POSES = REPO / 'packages' / 'beach_description' / 'config' / 'arm_poses.yaml'
ARM = ['arm_waist', 'arm_shoulder', 'arm_elbow', 'arm_forearm_roll', 'arm_wrist_angle', 'arm_wrist_rotate']


def step_targets(current, toward, step):
    """{joint: goal} per joint: current + step toward `toward` (+ where equal)."""
    out = {}
    for j, q in current.items():
        d = toward.get(j, q) - q
        out[j] = q + (step if d >= 0 else -step)
    return out


def main():
    import rclpy
    import rclpy.parameter
    from control_msgs.action import FollowJointTrajectory
    from rclpy.action import ActionClient
    from sensor_msgs.msg import JointState
    from trajectory_msgs.msg import JointTrajectoryPoint
    from builtin_interfaces.msg import Duration

    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--step', type=float, default=0.2)
    ap.add_argument('--dur', type=float, default=1.0)
    ap.add_argument('--settle', type=float, default=1.0)
    ap.add_argument('--joints', default=','.join(ARM), help='comma list (the controller\'s joints; default all six)')
    ap.add_argument('--wall-time', action='store_true', help='no /clock (mock hardware rehearsal)')
    a = ap.parse_args()
    joints = a.joints.split(',')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ground = dict(zip(ARM, yaml.safe_load(POSES.read_text())['poses']['ground_front']['arm']))

    rclpy.init()
    n = rclpy.create_node('arm_probe', parameter_overrides=[
        rclpy.parameter.Parameter('use_sim_time', value=not a.wall_time)])
    samples = []        # (t, {name: (q, dq)})

    def on_js(m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        samples.append((t, {nm: (m.position[i], m.velocity[i] if i < len(m.velocity) else 0.0)
                            for i, nm in enumerate(m.name)}))
    n.create_subscription(JointState, '/joint_states', on_js, 200)
    ac = ActionClient(n, FollowJointTrajectory, '/arm_controller/follow_joint_trajectory')
    if not ac.wait_for_server(timeout_sec=120):
        print('P3 ARM FAIL: no arm_controller action server')
        return 1
    t_wait = time.time()
    while not samples and time.time() - t_wait < 60:
        rclpy.spin_once(n, timeout_sec=0.1)

    def spin_sim(seconds):
        t0 = samples[-1][0]
        while samples[-1][0] < t0 + seconds:
            rclpy.spin_once(n, timeout_sec=0.05)

    spin_sim(1.0)                                      # the arm at rest first
    report, ok_all = {}, True
    for j in joints:
        cur = {k: samples[-1][1][k][0] for k in joints}
        goal = step_targets({j: cur[j]}, ground, a.step)[j]
        g = FollowJointTrajectory.Goal()
        g.trajectory.joint_names = joints
        pt = JointTrajectoryPoint()
        pt.positions = [goal if k == j else cur[k] for k in joints]
        pt.velocities = [0.0] * len(joints)
        pt.time_from_start = Duration(sec=int(a.dur), nanosec=int((a.dur % 1) * 1e9))
        g.trajectory.points = [pt]
        i0 = len(samples)
        t_start = samples[-1][0]
        fut = ac.send_goal_async(g)
        rclpy.spin_until_future_complete(n, fut, timeout_sec=60)
        gh = fut.result()
        rfut = gh.get_result_async() if gh is not None and gh.accepted else None
        if rfut is not None:
            rclpy.spin_until_future_complete(n, rfut, timeout_sec=60 + 10 * a.dur)
        success = bool(rfut is not None and rfut.result() is not None and rfut.result().result.error_code == 0)
        err_str = rfut.result().result.error_string if rfut is not None and rfut.result() is not None else 'no result'
        spin_sim(a.settle)
        tr = [(t, s[j][0], s[j][1]) for t, s in samples[i0:] if j in s]
        t_, q_, dq_ = (list(v) for v in zip(*tr)) if tr else ([], [], [])
        ok, d = probe_logic.judge_arm_step(t_, q_, dq_, goal, t_start + a.dur, success, settle_s=min(0.5, a.settle))
        d['error_string'] = err_str
        ok_all &= ok
        report[j] = {'ok': ok, 'goal': goal, 'start': cur[j], 'details': d,
                     'trace': [[round(t, 4), round(q, 5), round(dq, 5)] for t, q, dq in tr[::5]]}
        print(f"{'ok  ' if ok else 'FAIL'} {j}: {d}", flush=True)
        back = FollowJointTrajectory.Goal()                     # back to where it was, not judged
        back.trajectory.joint_names = joints
        bp = JointTrajectoryPoint()
        bp.positions = [cur[k] for k in joints]
        bp.velocities = [0.0] * len(joints)
        bp.time_from_start = pt.time_from_start
        back.trajectory.points = [bp]
        bf = ac.send_goal_async(back)
        rclpy.spin_until_future_complete(n, bf, timeout_sec=60)
        if bf.result() is not None and bf.result().accepted:
            rclpy.spin_until_future_complete(n, bf.result().get_result_async(), timeout_sec=60 + 10 * a.dur)
        spin_sim(0.5)
    (out / 'arm_probe.json').write_text(json.dumps(report, indent=1))
    print('P3 ARM ' + ('PASS' if ok_all else 'FAIL'), flush=True)
    n.destroy_node()
    rclpy.try_shutdown()
    return 0 if ok_all else 1


if __name__ == '__main__':
    sys.exit(main())
