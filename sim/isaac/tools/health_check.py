#!/usr/bin/env python3
"""Start-of-run health check (notes/briefs/D1_probes.md §1.4): ~20 s of sim on a live stack, then PASS / FAIL.

    python3 sim/isaac/tools/health_check.py [--secs 20] [--log LAUNCH_LOG] [--out FILE.json] [--wall-time]

Records /sim/ground_truth/pose and /imu orientations and /joint_states stamps; counts 'PhysX error' lines in
LAUNCH_LOG; judged by probe_logic.judge_health (frozen IMU, IMU tilt vs ground truth, manager cycle, PhysX
errors). Exit 0 = healthy. The session scripts run it after stand-up and stop the step on FAIL: a broken run
costs a minute, not 25 (2026-11-25: a frozen IMU and 49 140 PhysX errors were found only afterwards).
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import probe_logic  # noqa: E402


def physx_errors(log):
    if not log or not Path(log).is_file():
        return 0
    with open(log, errors='replace') as f:
        return sum(1 for line in f if 'PhysX error' in line)


def main():
    import rclpy
    import rclpy.parameter
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu, JointState

    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--secs', type=float, default=20.0)
    ap.add_argument('--log')
    ap.add_argument('--out')
    ap.add_argument('--wall-time', action='store_true')
    ap.add_argument('--max-wall', type=float, default=300.0, help='give up after this many wall s (RTF ~0.15: 20 sim s = ~135 s)')
    a = ap.parse_args()
    rclpy.init()
    n = rclpy.create_node('health_check', parameter_overrides=[
        rclpy.parameter.Parameter('use_sim_time', value=not a.wall_time)])
    gt, imu, js = [], [], []

    def q(o):
        return [o.w, o.x, o.y, o.z]
    n.create_subscription(Odometry, '/sim/ground_truth/pose', lambda m: gt.append(q(m.pose.pose.orientation)), 50)
    n.create_subscription(Imu, '/imu', lambda m: imu.append(q(m.orientation)), 200)
    n.create_subscription(JointState, '/joint_states',
                          lambda m: js.append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9), 500)
    t0 = time.time()
    while (not js or js[-1] - js[0] < a.secs) and time.time() - t0 < a.max_wall:
        rclpy.spin_once(n, timeout_sec=0.05)
    ok, d = probe_logic.judge_health(gt, imu, js, physx_errors(a.log))
    d['samples'] = {'ground_truth': len(gt), 'imu': len(imu), 'joint_states': len(js)}
    if a.out:
        Path(a.out).write_text(json.dumps({'pass': ok, **d}, indent=1))
    print(('HEALTH PASS ' if ok else 'HEALTH FAIL ') + json.dumps(d), flush=True)
    n.destroy_node()
    rclpy.try_shutdown()
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
