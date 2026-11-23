#!/usr/bin/env python3
"""Judge an Isaac C.7 walk summary against Gazebo's (D1-2): D0b's pass rules, robot.yaml `walk.pass`.

Both summaries come from d0_from_laptop/tools/c7_summary.py (standing, walk_0.2, turn_0.3 blocks).
Checks: standing trunk height within standing_height_tol_m; walk_0.2 speed and turn_0.3 yaw rate within
speed_rel_tol of Gazebo's. A fall is judged from the run (velocity_track_test RESULT fell=...).

    walk_compare.py ISAAC_SUMMARY.yaml GAZEBO_SUMMARY.yaml [--test-log test.log]   exit 0 = PASS
"""

import argparse
import re
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def compare(isaac, gazebo, rules, fell=None):
    """Rows [(check, isaac, gazebo, ok, detail)] and the overall verdict."""
    rows = []
    hi, hg = isaac['standing']['trunk_above_ground_m']['mean'], gazebo['standing']['trunk_above_ground_m']['mean']
    tol = rules['standing_height_tol_m']
    rows.append(('standing trunk height m', hi, hg, abs(hi - hg) <= tol, f'+-{tol}'))
    rel = rules['speed_rel_tol']
    for block, key, label in (('walk_0.2', 'speed_mps', 'walk 0.2 speed m/s'),
                              ('turn_0.3', 'yaw_rate_radps', 'turn 0.3 yaw rate rad/s')):
        vi, vg = float(isaac[block][key]), float(gazebo[block][key])
        r = vi / vg - 1.0 if vg else float('inf')
        rows.append((label, vi, vg, abs(r) <= rel, f'{r:+.0%} (+-{rel:.0%})'))
    if fell is not None:
        rows.append(('fell', fell, False, not fell, ''))
    return rows, all(r[3] for r in rows)


def fell_from_log(text):
    m = None
    for m in re.finditer(r'RESULT fell=(True|False)', text):
        pass
    return None if m is None else m.group(1) == 'True'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('isaac')
    ap.add_argument('gazebo')
    ap.add_argument('--test-log')
    a = ap.parse_args()
    rules = yaml.safe_load((HERE / 'robot.yaml').read_text())['walk']['pass']
    fell = fell_from_log(Path(a.test_log).read_text()) if a.test_log else None
    rows, ok = compare(yaml.safe_load(Path(a.isaac).read_text()), yaml.safe_load(Path(a.gazebo).read_text()),
                       rules, fell)
    for name, vi, vg, good, detail in rows:
        print(f"{'ok  ' if good else 'FAIL'} {name:26s} isaac {vi!s:>10.10} gazebo {vg!s:>10.10} {detail}")
    print('PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
