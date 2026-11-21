#!/usr/bin/env python3
"""R2 fidelity check (notes/logs/replay.md, pass rule fixed 2026-11-18 21:17 UTC): replay_pick.py's results
against the row's outcomes in replay_cases.py's cases.

  F1 outcome agreement >= 90 %: pick success, for a refusal its message class, and the store's success
     where the row stored (over the cases that ran)
  F2 median 3-D |offset_replay - offset_row| <= 1.0 cm, over the cases where both picks succeeded
  F3 reported: drift, phase wait, time per case, skips
  More than 10 % of the cases skipped fails the check.

    replay_fidelity.py --cases cases_s5.json [cases_s1.json ...] --replay replay_s5.jsonl [replay_s1.jsonl ...]
"""

import argparse
import math
import json
from pathlib import Path

import numpy as np

AGREE_MIN = 0.90
OFFSET_MAX_M = 0.010
SKIP_MAX = 0.10


def agree(case, rec):
    """Whether the replay's outcome matches the row's, and why not."""
    row = case['row']
    if rec['pick']['success'] != row['pick']['success']:
        return False, f"pick {row['pick']['success']} -> {rec['pick']['success']} ({rec['pick']['message']})"
    if not row['pick']['success'] and rec['pick']['class'] != row['pick']['class']:
        return False, f"refusal {row['pick']['class']} -> {rec['pick']['class']}"
    if row['pick']['success'] and row['next']['action'] == 'store':
        got = rec.get('next', {}).get('success')
        if got != row['next']['success']:
            return False, f"store {row['next']['success']} -> {got} ({rec.get('next', {}).get('message')})"
    return True, ''


def evaluate(cases, recs):
    by_key = {(c['seed'], c['case']): c for c in cases}
    ran, skipped, agreed, diffs, misses, angles = [], [], 0, [], [], []
    for r in recs:
        c = by_key[(r['seed'], r['case'])]
        if r['status'] != 'ran':
            skipped.append((r['seed'], r['case'], r.get('reason')))
            continue
        ran.append(r)
        ok, why = agree(c, r)
        agreed += ok
        if not ok:
            misses.append((r['seed'], r['case'], c['scene_id'], why))
        if c['row']['pick']['success'] and r['pick']['success'] and c['row'].get('offset') and r.get('offset'):
            diffs.append(float(np.linalg.norm(np.array(r['offset']) - c['row']['offset'])))
        if c['row'].get('long_axis') and r.get('long_axis'):
            angles.append(math.degrees(math.acos(min(1.0, abs(float(np.dot(r['long_axis'], c['row']['long_axis'])))))))
    total = len(recs)
    out = {
        'cases': total, 'ran': len(ran), 'skipped': skipped,
        'skip_share': len(skipped) / total if total else 1.0,
        'agreement': agreed / len(ran) if ran else 0.0, 'misses': misses,
        'offset_median_m': float(np.median(diffs)) if diffs else None, 'offset_n': len(diffs),
        'offset_max_m': max(diffs) if diffs else None,
        'axis_median_deg': float(np.median(angles)) if angles else None,
        'axis_max_deg': max(angles) if angles else None,
        'drift_xy_p95_m': (float(np.percentile([r['drift']['xy_m'] for r in ran], 95)) if ran else None),
        'drift_yaw_p95_rad': (float(np.percentile([abs(r['drift']['yaw_rad']) for r in ran], 95)) if ran else None),
        'phase_wait_mean_s': (float(np.mean([r['phase_wait_s'] for r in ran if 'phase_wait_s' in r]))
                              if any('phase_wait_s' in r for r in ran) else None),
        'wall_per_case_s': (float(np.mean([r['wall_s'] for r in recs])) if recs else None),
    }
    out['F1'] = out['agreement'] >= AGREE_MIN
    out['F2'] = out['offset_median_m'] is not None and out['offset_median_m'] <= OFFSET_MAX_M
    out['skips_ok'] = out['skip_share'] <= SKIP_MAX
    out['pass'] = out['F1'] and out['F2'] and out['skips_ok']
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cases', nargs='+', required=True)
    ap.add_argument('--replay', nargs='+', required=True)
    args = ap.parse_args()
    cases = [c for p in args.cases for c in json.loads(Path(p).read_text())]
    recs = [json.loads(line) for p in args.replay for line in Path(p).read_text().splitlines() if line.strip()]
    # replay_pick appends: a rerun of a case replaces its earlier record (R2 2026-11-20: three trial runs mixed)
    recs = list({(r['seed'], r['case']): r for r in recs}.values())
    r = evaluate(cases, recs)
    for m in r['misses']:
        print(f'  miss seed {m[0]} case {m[1]} {m[2]}: {m[3]}')
    for s in r['skipped']:
        print(f'  skipped seed {s[0]} case {s[1]}: {s[2]}')
    med = r['offset_median_m']
    print(f"F1 agreement {r['agreement']:.2%} over {r['ran']} ran (>= {AGREE_MIN:.0%}): "
          f"{'pass' if r['F1'] else 'FAIL'}")
    print(f"F2 offset median {med * 100 if med is not None else float('nan'):.2f} cm over {r['offset_n']} "
          f"(<= {OFFSET_MAX_M * 100:.1f} cm): {'pass' if r['F2'] else 'FAIL'}")
    print(f"skips {len(r['skipped'])}/{r['cases']} (<= {SKIP_MAX:.0%}): {'pass' if r['skips_ok'] else 'FAIL'}")
    print(f"F3 drift xy p95 {r['drift_xy_p95_m']} m, yaw p95 {r['drift_yaw_p95_rad']} rad, phase wait mean "
          f"{r['phase_wait_mean_s']} s, wall per case {r['wall_per_case_s']} s")
    print(f"F3 held long axis vs row: median {r['axis_median_deg']} deg, max {r['axis_max_deg']} deg")
    print(f"RESULT {'PASS' if r['pass'] else 'FAIL'}")


if __name__ == '__main__':
    main()
