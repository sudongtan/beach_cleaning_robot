#!/usr/bin/env python3
"""D1-3 pass rule for one bench-runner run JSON (notes/briefs/D1.md §8): a normal end (done / sim_cap /
wall_cap / fell), the recorder's JSON final, and 0 tracebacks in the launch log while the run was live.

    judge_run.py results/runs/<row>_s<seed>.json        exit 0 = pass; prints one line per rule
"""

import json
import sys
from pathlib import Path

NORMAL_ENDS = ('done', 'sim_cap', 'wall_cap', 'fell')


def judge(run):
    rules = [('normal end', run.get('end_reason') in NORMAL_ENDS, f"{run.get('end_reason')}: {run.get('end_detail')}"),
             ('recorder JSON final', run.get('recorder_final') is True, str(run.get('recorder_final'))),
             ('0 tracebacks while live', run.get('tracebacks_in_launch_log') == 0,
              str(run.get('tracebacks_in_launch_log')))]
    return rules, all(ok for _, ok, _ in rules)


def main():
    p = Path(sys.argv[1])
    if not p.is_file():
        print(f'FAIL no run JSON at {p}')
        return 1
    run = json.loads(p.read_text())
    rules, ok = judge(run)
    for name, good, detail in rules:
        print(f"{'ok  ' if good else 'FAIL'} {name:24s} {detail}")
    print(f"{'PASS' if ok else 'FAIL'} {run.get('run_id')} sim {run.get('sim_end_t')} s, wall {run.get('wall_s')} s")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
