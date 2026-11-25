#!/usr/bin/env python3
"""Gait and controller-timing numbers from a C.7 walk bag (D1, 2026-11-25), for Gazebo and Isaac alike.

Runs where rosbag2_py is (the Jazzy container or the host), no simulator:

    python3 sim/isaac/tools/bag_gait.py BAG_DIR [--from S --to S] [--json OUT]

Prints, over the window (sim seconds; default: the 0.2 m/s step found from /cmd_vel):
- /joint_states: message count, rate and the sim-time gaps between stamps (median, p99, max): gaps much
  longer than the broadcaster's period mean the controller manager skipped cycles;
- per thigh joint: peak-to-peak swing (rad, 5th-95th percentile) and the dominant frequency (Hz, FFT of
  the position resampled at 200 Hz);
- /locomotion/control_input count (the adapter's command to the controller).
"""

import argparse
import json
import sys

import numpy as np


def read(bag_dir, topics, count_only=()):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=str(bag_dir), storage_id='mcap'),
           rosbag2_py.ConverterOptions('cdr', 'cdr'))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    out = {t: [] for t in topics}
    while r.has_next():
        topic, data, t_ns = r.read_next()
        if topic in out:
            msg = None if topic in count_only else deserialize_message(data, get_message(types[topic]))
            out[topic].append((t_ns * 1e-9, msg))
    return out


def stamp(msg, t_log):
    h = getattr(msg, 'header', None)
    if h is not None and (h.stamp.sec or h.stamp.nanosec):
        return h.stamp.sec + h.stamp.nanosec * 1e-9
    return t_log


def walk_window(cmds, speed=0.2, tol=0.01):
    """[t0, t1] of the longest run of /cmd_vel with linear.x == speed (sim s), trimmed 1 s at the start."""
    best, cur = None, None
    for t, m in cmds:
        on = abs(m.linear.x - speed) < tol and abs(m.angular.z) < tol
        if on:
            cur = [cur[0], t] if cur else [t, t]
        else:
            if cur and (best is None or cur[1] - cur[0] > best[1] - best[0]):
                best = cur
            cur = None
    if cur and (best is None or cur[1] - cur[0] > best[1] - best[0]):
        best = cur
    return (best[0] + 1.0, best[1]) if best else None


def gaps_stats(ts):
    g = np.diff(np.sort(np.asarray(ts)))
    if not len(g):
        return {}
    return {'median_ms': round(float(np.median(g)) * 1e3, 3), 'p99_ms': round(float(np.percentile(g, 99)) * 1e3, 3),
            'max_ms': round(float(g.max()) * 1e3, 3)}


def dominant_hz(t, q, fs=200.0):
    if len(t) < 10 or t[-1] - t[0] < 1.0:
        return None
    tt = np.arange(t[0], t[-1], 1.0 / fs)
    x = np.interp(tt, t, q)
    x = x - x.mean()
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    f = np.fft.rfftfreq(len(x), 1.0 / fs)
    band = (f > 0.5) & (f < 20)
    return round(float(f[band][np.argmax(spec[band])]), 2)


def analyse(bag_dir, t_from=None, t_to=None):
    d = read(bag_dir, ['/joint_states', '/cmd_vel', '/locomotion/control_input'],
             count_only=('/locomotion/control_input',))      # legubiao's message type: counted, not decoded
    if t_from is None:
        w = walk_window(d['/cmd_vel'])
        if w is None:
            raise SystemExit('no 0.2 m/s step in /cmd_vel: pass --from / --to')
        t_from, t_to = w
    js = [(stamp(m, t), m) for t, m in d['/joint_states'] if t_from <= stamp(m, t) <= t_to]
    res = {'window_s': [round(t_from, 2), round(t_to, 2)], 'joint_states': len(js)}
    if js:
        ts = [s for s, _ in js]
        res['joint_states_hz'] = round(len(ts) / max(1e-9, ts[-1] - ts[0]), 1)
        res['joint_states_gaps'] = gaps_stats(ts)
        names = list(js[0][1].name)
        thighs = [n for n in names if n.endswith('thigh_joint')]
        res['thigh'] = {}
        for n in thighs:
            i = names.index(n)
            t = np.array([s for s, m in js if len(m.position) > i])
            q = np.array([m.position[i] for s, m in js if len(m.position) > i])
            res['thigh'][n] = {'swing_rad': round(float(np.percentile(q, 95) - np.percentile(q, 5)), 3),
                               'freq_hz': dominant_hz(t, q)}
        sw = [v['swing_rad'] for v in res['thigh'].values()]
        fr = [v['freq_hz'] for v in res['thigh'].values() if v['freq_hz']]
        res['thigh_mean'] = {'swing_rad': round(float(np.mean(sw)), 3) if sw else None,
                             'freq_hz': round(float(np.mean(fr)), 2) if fr else None}
    ci = [t for t, _ in d['/locomotion/control_input'] if t_from <= t <= t_to]
    res['control_input'] = len(ci)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('bag')
    ap.add_argument('--from', dest='t_from', type=float)
    ap.add_argument('--to', dest='t_to', type=float)
    ap.add_argument('--json')
    a = ap.parse_args(argv)
    res = analyse(a.bag, a.t_from, a.t_to)
    print(json.dumps(res, indent=1))
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(res, f, indent=1)
    return 0


if __name__ == '__main__':
    sys.exit(main())
