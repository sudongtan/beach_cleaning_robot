#!/usr/bin/env python3
"""C3 x C4 chain score (notes/briefs/C3-C4.md Phase 5 step 4), reported only (no pass rule).

  python3 packages/perception/tools/chain_score.py --far results/c3c4_eval/judge/cl_box3d.json \
      --close results/c3c4_eval/close/judge_own_mid_q0.9.json --score results/c3c4_eval/close/judge_score_own.json

Per class (model): the fraction of the judge layouts' objects C3 proposes within 4 m (far_eval.py's
`proposed`) x the fraction of that model's close views C4 calls trash with its pose within the limits
(distractors: called trash, the chain's false picks). Per distance bin: C3's trash box recall in the bin x
C4's trash rate over all close views (the close views are all at the close-look distance, so C4 does not
depend on the far bin).
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--far', required=True)
    ap.add_argument('--close', required=True)
    ap.add_argument('--score', required=True)
    ap.add_argument('--json')
    a = ap.parse_args()
    far = json.loads(Path(a.far).read_text())['rows'][0]
    views = json.loads(Path(a.close).read_text())['views']
    called = json.loads(Path(a.score).read_text())['called']
    model_of, cls_of = {}, {}
    c4 = defaultdict(lambda: [0, 0, 0])                 # model -> views, called trash, called trash with pose ok
    for v in views:
        model_of[v['object']], cls_of[v['model']] = v['model'], v['class']
        c = c4[v['model']]
        c[0] += 1
        c[1] += called[v['image']]
        c[2] += called[v['image']] and v['pose_ok']
    c3 = defaultdict(lambda: [0, 0])                    # model -> objects, proposed
    for key, p in far['proposed'].items():
        m = model_of.get(key.split('/', 1)[1])
        if m is None:                                   # an object without a close view (none expected)
            continue
        c3[m][0] += 1
        c3[m][1] += p
    rows = {}
    for m in sorted(c4):
        n, cal, ok = c4[m]
        on, op = c3[m]
        p3 = op / on if on else None
        good = ok if cls_of[m] == 'trash' else cal
        rows[m] = {'class': cls_of[m], 'objects': on, 'c3_proposed': round(p3, 3) if p3 is not None else None,
                   'close_views': n, 'c4_rate': round(good / n, 3),
                   'chain': round(p3 * good / n, 3) if p3 is not None else None}
    tr = [c4[m] for m in c4 if cls_of[m] == 'trash']
    c4_trash = sum(c[2] for c in tr) / sum(c[0] for c in tr)
    c4_trash_verdict = sum(c[1] for c in tr) / sum(c[0] for c in tr)
    bins = {b: {'boxes': n, 'c3_recall': r, 'chain': round(r * c4_trash, 3), 'chain_verdict_only': round(r * c4_trash_verdict, 3)}
            for b, (n, r) in far['recall_by_distance'].items()}
    obj_t = [(c3[m], rows[m]) for m in rows if cls_of[m] == 'trash']
    total = sum(c[1] * r['c4_rate'] for c, r in obj_t) / sum(c[0] for c, r in obj_t)
    out = {'per_model': rows, 'per_distance': bins, 'c4_trash_pose_ok_rate': round(c4_trash, 3),
           'c4_trash_called_rate': round(c4_trash_verdict, 3), 'chain_trash_overall': round(total, 3)}
    print(json.dumps(out, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
