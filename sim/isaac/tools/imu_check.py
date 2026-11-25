#!/usr/bin/env python3
"""Does the IMU see the robot's tilt? (D1, 2026-11-25)

The 2026-11-25 GPU session found Isaac's /imu orientation frozen at identity and its specific force not
turning with the body (+g on z with the robot lying on its side), so neither the walking policy nor the
adapter's / task's fall detection saw the falls. Likely cause: PhysX -> USD write-back off (bridge.yaml
physics.usd_writeback false, D1-2), which the IMU sensor needs. This check compares, over a walk bag:

- the tilt from each IMU topic's orientation with the ground-truth tilt (/sim/ground_truth/pose);
- the tilt implied by the specific force (accelerometer, at rest-ish samples) with the ground-truth tilt.

    python3 sim/isaac/tools/imu_check.py BAG [--topics /imu /imu_sensor_broadcaster/imu] [--tol-deg 3]

Prints one line per topic and PASS / FAIL; exit 0 = every topic present tracks the ground truth. Needs
rosbag2_py (host or Jazzy container); the comparison itself (`compare`) is plain numpy (Mac tests).
"""

import argparse
import bisect
import math
import sys

import numpy as np


def tilt_from_quat(x, y, z, w):
    """Angle (deg) between the body z axis and world up."""
    zz = 1.0 - 2.0 * (x * x + y * y)
    return math.degrees(math.acos(max(-1.0, min(1.0, zz))))


def tilt_from_accel(ax, ay, az):
    """Tilt (deg) implied by the specific force of a body near rest (it points along body-frame 'up')."""
    n = math.sqrt(ax * ax + ay * ay + az * az)
    return math.degrees(math.acos(max(-1.0, min(1.0, az / n)))) if n > 1e-6 else float('nan')


def compare(gt, imu, tol_deg=3.0, accel_tol_deg=10.0):
    """gt: [(t, tilt_deg)]; imu: [(t, (qx, qy, qz, qw), (ax, ay, az))]. Returns a dict with the worst
    orientation-tilt error, the worst accel-tilt error over samples with |a| within 15 % of g, the ground
    truth's tilt range, and ok (both within tolerance). A frozen orientation fails once the robot tilts."""
    if not gt or not imu:
        return {'ok': False, 'reason': 'no samples', 'n': len(imu)}
    ti = [s[0] for s in imu]
    err_q, err_a, gts = [], [], []
    for t, g in gt:
        i = min(bisect.bisect_left(ti, t), len(ti) - 1)
        _, q, a = imu[i]
        gts.append(g)
        err_q.append(abs(tilt_from_quat(*q) - g))
        n = math.sqrt(sum(v * v for v in a))
        if abs(n - 9.81) < 0.15 * 9.81:
            err_a.append(abs(tilt_from_accel(*a) - g))
    res = {'n': len(imu), 'gt_tilt_range_deg': [round(min(gts), 1), round(max(gts), 1)],
           'orientation_err_max_deg': round(max(err_q), 1),
           'accel_err_p90_deg': round(float(np.percentile(err_a, 90)), 1) if err_a else None}
    res['ok'] = res['orientation_err_max_deg'] <= tol_deg and (res['accel_err_p90_deg'] is None
                                                                  or res['accel_err_p90_deg'] <= accel_tol_deg)
    return res


def read_bag(bag, topics):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id='mcap'), rosbag2_py.ConverterOptions('cdr', 'cdr'))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    gt, imu = [], {k: [] for k in topics if k in types}
    while r.has_next():
        topic, data, t_ns = r.read_next()
        if topic == '/sim/ground_truth/pose':
            o = deserialize_message(data, get_message(types[topic])).pose.pose.orientation
            gt.append((t_ns * 1e-9, tilt_from_quat(o.x, o.y, o.z, o.w)))
        elif topic in imu:
            m = deserialize_message(data, get_message(types[topic]))
            o, a = m.orientation, m.linear_acceleration
            imu[topic].append((t_ns * 1e-9, (o.x, o.y, o.z, o.w), (a.x, a.y, a.z)))
    return gt, imu


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('bag')
    ap.add_argument('--topics', nargs='+', default=['/imu', '/imu_sensor_broadcaster/imu'])
    ap.add_argument('--tol-deg', type=float, default=3.0)
    a = ap.parse_args(argv)
    gt, imu = read_bag(a.bag, a.topics)
    ok = bool(imu)
    for topic in a.topics:
        if topic not in imu:
            print(f'{topic}: not in the bag')
            continue
        res = compare(gt, imu[topic], a.tol_deg)
        ok &= res['ok']
        print(f"{'ok  ' if res['ok'] else 'FAIL'} IMU {topic}: {res}")
    print('IMU PASS' if ok else 'IMU FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
