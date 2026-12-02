#!/usr/bin/env python3
"""C3 pass-rule numbers for far_detect.py predictions (rule: notes/logs/C3-C4.md "Pass rules").

  python3 packages/perception/tools/far_eval.py --preds results/c3c4/far/<name>.json [--confs 0.02 0.05 ...]
      [--json results/c3c4/far/<name>_eval.json]

Labels are the dataset's projected 3D boxes (manifest `boxes`, every object in view). Matching is
class-agnostic, greedy by score, IoU >= 0.5 against all labelled boxes of the image (an object matched once).
  recall:    trash boxes within --within m (camera to object, ground plane) matched by a candidate
  bare sand: candidates matching no object box of `boxes_all` (every object with any part in view, truncated
             and occluded ones included) at IoU 0.5 and with less than half their area inside one; counted only when the depth image puts them within --within m
             (median range in the box; range >= ground distance, so this errs towards counting them);
             candidates matched to an object beyond --within are left out of both numerator and denominator
  distractor fraction (reported): candidates matched to a distractor within --within m
Per object (for the chain score): proposed in >= 1 view where it is within --within m.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from eval_detection import iou  # noqa: E402

BINS = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 6.5)]


def match(preds, gts, thr=0.5):
    used, out = set(), []
    for p in sorted(preds, key=lambda p: -p['score']):
        best, best_v = None, thr
        for k, g in enumerate(gts):
            v = iou(p['box'], g['box'])
            if k not in used and v >= best_v:
                best, best_v = k, v
        if best is not None:
            used.add(best)
        out.append((p, None if best is None else gts[best]))
    return out


def inside(a, b):
    """Fraction of box a's area inside box b."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return ix * iy / area if area > 0 else 0.0


def on_object(box, objs):
    return any(iou(box, g['box']) >= 0.5 or inside(box, g['box']) >= 0.5 for g in objs)


def box_range(depth, box):
    h, w = depth.shape
    u0, v0, u1, v1 = (int(round(x)) for x in box)
    patch = depth[max(0, v0):min(h, v1), max(0, u0):min(w, u1)]
    patch = patch[np.isfinite(patch) & (patch > 0)]
    return float(np.median(patch)) if patch.size else None


def score(manifest, preds, conf, within, ds):
    n = defaultdict(int)
    per_bin = {b: [0, 0] for b in BINS}
    proposed = defaultdict(bool)                       # (layout, object) -> proposed within `within`
    group_of = {}
    for m in manifest:
        ps = [p for p in preds.get(m['image'], []) if p['score'] >= conf]
        gts = m['boxes']
        pairs = match(ps, gts)
        hit = {id(g) for _, g in pairs if g is not None}
        for g in gts:
            if g['group'] not in ('trash', 'distractor'):
                continue
            if g['distance_m'] <= within:
                key = (m['layout'], g['object'])
                group_of[key] = g['group']
                proposed[key] |= id(g) in hit
            if g['group'] == 'trash':
                for b in BINS:
                    if b[0] < g['distance_m'] <= b[1]:
                        per_bin[b][0] += 1
                        per_bin[b][1] += id(g) in hit
                if g['distance_m'] <= within:
                    n['trash'] += 1
                    n['trash_hit'] += id(g) in hit
        depth = None
        for p, g in pairs:
            if g is not None:
                if g['distance_m'] > within:
                    continue
                n['cand'] += 1
                n['cand_distractor'] += g['group'] == 'distractor'
                continue
            if on_object(p['box'], m.get('boxes_all', gts)):
                continue                               # on an object left out of the judged boxes
            r = p.get('range_m')
            if r is None:
                if depth is None:
                    depth = np.load(ds / m['depth'])['depth']
                r = box_range(depth, p['box'])
            if r is None or r <= within:
                n['cand'] += 1
                n['cand_bare'] += 1
    objs = defaultdict(lambda: [0, 0])
    for key, g in group_of.items():
        objs[g][0] += 1
        objs[g][1] += proposed[key]
    f = lambda a, b: round(a / b, 4) if b else None  # noqa: E731
    return {'conf': conf, 'within_m': within, 'trash_boxes': n['trash'], 'recall': f(n['trash_hit'], n['trash']),
            'candidates': n['cand'], 'bare_fraction': f(n['cand_bare'], n['cand']),
            'distractor_fraction': f(n['cand_distractor'], n['cand']),
            'recall_by_distance': {f'{a}-{b}': [c, f(h, c)] for (a, b), (c, h) in per_bin.items()},
            'objects_proposed': {g: [c, f(h, c)] for g, (c, h) in objs.items()},
            'proposed': {f'{k[0]}/{k[1]}': v for k, v in proposed.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preds', required=True)
    ap.add_argument('--confs', type=float, nargs='+', default=[0.02, 0.05, 0.1, 0.15, 0.25])
    ap.add_argument('--within', type=float, default=4.0)
    ap.add_argument('--json', default='')
    a = ap.parse_args()
    P = json.loads(Path(a.preds).read_text())
    ds = Path(P['dataset'])
    manifest = [m for m in json.loads((ds / 'manifest.json').read_text()) if m['kind'] == 'far']
    rows = [score(manifest, P['preds'], c, a.within, ds) for c in a.confs]
    for r in rows:
        print(json.dumps({k: r[k] for k in ('conf', 'recall', 'bare_fraction', 'distractor_fraction', 'candidates')}))
    if a.json:
        Path(a.json).write_text(json.dumps({'preds': a.preds, 'args': P['args'], 'ms_per_image_p50': P['ms_per_image_p50'],
                                            'rows': rows}, indent=1))


if __name__ == '__main__':
    main()
