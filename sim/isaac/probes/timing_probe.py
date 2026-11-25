#!/usr/bin/env python3
"""P2 (notes/briefs/D1_probes.md): do the controllers run at the configured rates?

On a live stack: records /joint_states header stamps (sim time) and the controller manager's statistics
(/controller_manager/statistics/names + /values, pal_statistics_msgs) for --secs of sim time. Judges the
manager's cycle from the stamps (probe_logic.judge_timing) and, when the statistics carry a periodicity
for the leg controller, its update rate against --leg-hz (the Isaac config: policy_rate_hz).

    python3 sim/isaac/probes/timing_probe.py --out DIR [--secs 10] [--leg rl_robot_lab_controller] [--leg-hz 200]

Writes DIR/timing_probe.json (stamps stats, every statistics name with 'periodicity' and its last value, the
verdict) and prints 'P2 TIMING PASS' / 'FAIL'. --wall-time: no /clock (mock hardware rehearsal).
"""

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import probe_logic  # noqa: E402


def stat(stats, controller, suffix='stats/periodicity/average'):
    """A statistic by entity name ('<entity>.stats/periodicity/average' in Jazzy; measured: Hz)."""
    for name, v in stats.items():
        if name.startswith(controller + '.') and name.endswith(suffix):
            return float(v)
    return None


def leg_period_s(stats, controller, manager_hz):
    """The leg controller's update period in manager-clock seconds, from the ratio of its periodicity to the
    hardware's read cycle (both run on the manager's clock, so the ratio holds whether ros2_control measures in
    sim or wall time: at RTF 0.2 a wall-time reading of a 200 Hz controller would say ~40 Hz). None if absent.
    Names and units measured on a real 1 kHz manager (run_probe_test.sh): '<controller>.stats/periodicity/average'
    and '<hardware>.stats/read_cycle/periodicity/average', in Hz."""
    leg = stat(stats, controller)
    ref = next((float(v) for k, v in stats.items() if k.endswith('.stats/read_cycle/periodicity/average')), None)
    if not leg or not ref:
        return None
    return (ref / leg) / float(manager_hz)


def main():
    import rclpy
    import rclpy.parameter
    from sensor_msgs.msg import JointState

    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--secs', type=float, default=10.0)
    ap.add_argument('--leg', default='rl_robot_lab_controller')
    ap.add_argument('--leg-hz', type=float, default=200.0)
    ap.add_argument('--period-ms', type=float, default=1.0, help="the manager's cycle")
    ap.add_argument('--wall-time', action='store_true')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    n = rclpy.create_node('timing_probe', parameter_overrides=[
        rclpy.parameter.Parameter('use_sim_time', value=not a.wall_time)])
    stamps, names, values = [], {}, {}
    n.create_subscription(JointState, '/joint_states',
                          lambda m: stamps.append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9), 500)
    try:
        from pal_statistics_msgs.msg import StatisticsNames, StatisticsValues
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
        # values: best effort (a reliable subscriber gets nothing: "incompatible QoS", mock rehearsal);
        # names: latched, published when the set changes
        n.create_subscription(StatisticsNames, '/controller_manager/statistics/names',
                              lambda m: names.__setitem__(m.names_version, list(m.names)),
                              QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                                         durability=DurabilityPolicy.TRANSIENT_LOCAL))
        n.create_subscription(StatisticsValues, '/controller_manager/statistics/values',
                              lambda m: values.__setitem__(m.names_version, list(m.values)), qos_profile_sensor_data)
        stats_ok = True
    except ImportError:
        stats_ok = False
    t0 = time.time()
    while (not stamps or stamps[-1] - stamps[0] < a.secs) and time.time() - t0 < 30 * a.secs + 120:
        rclpy.spin_once(n, timeout_sec=0.05)
    stats = {}
    for ver, nm in names.items():
        if ver in values and len(values[ver]) == len(nm):
            stats.update(dict(zip(nm, values[ver])))
    lp = leg_period_s(stats, a.leg, 1000.0 / a.period_ms)
    ok, d = probe_logic.judge_timing(stamps, period_s=a.period_ms / 1000.0, leg_period=lp,
                                     leg_expected_s=1.0 / a.leg_hz if a.leg_hz else None)
    res = {'pass': ok, 'judge': d, 'leg_hz_from_statistics': stat(stats, a.leg), 'statistics_available': stats_ok,
           'periodicity': {k: v for k, v in stats.items() if 'periodicity' in k.lower()},
           'execution_time': {k: v for k, v in stats.items() if 'execution' in k.lower()}}
    (out / 'timing_probe.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ('judge', 'leg_hz_from_statistics', 'periodicity')})[:3000])
    print('P2 TIMING ' + ('PASS' if ok else 'FAIL'), flush=True)
    n.destroy_node()
    rclpy.try_shutdown()
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
