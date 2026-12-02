#!/usr/bin/env python3
"""C4 pass-rule numbers from close_eval.py (pose + features) and a verdict: (a) CLIP P(trash) from
close_clip.py, (b) own features (logistic regression on close_eval's features). Thresholds (and the own
model) are fitted on tune with --fit and written to --rule; the judge set is scored with that rule unchanged.

  close_score.py --pose tune_own.json --clip tune_clip.json --fit --rule results/c3c4/close/rule_clip.json
  close_score.py --pose judge_own.json --clip judge_clip.json --rule results/c3c4/close/rule_clip.json --json ...
  close_score.py --pose tune_own.json --own --fit --rule results/c3c4/close/rule_own.json

Threshold choice on tune: the one maximising min(kept - 0.90, 0.10 - distractors called trash) (both rules'
margins). A view without a found blob (own) or a crop (CLIP) is "none": not trash.
Rule (3) literal: every trash view called trash has pose_ok; reported beside the pose-ok fraction, per model.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

FEATS = ['height_m', 'long_m', 'narrow_m', 'sat_mean', 'sat_p90', 'hue_spread', 'val_mean', 'rect', 'solidity']


def own_x(views):
    return np.array([[v['features'][f] for f in FEATS] if v.get('found') else [np.nan] * len(FEATS) for v in views])


def fit_logreg(x, y, l2=1e-2, iters=3000, lr=0.1):
    mu, sd = x.mean(axis=0), x.std(axis=0) + 1e-9
    z = np.c_[(x - mu) / sd, np.ones(len(x))]
    w = np.zeros(z.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-z @ w))
        w -= lr * (z.T @ (p - y) / len(y) + l2 * np.r_[w[:-1], 0])
    return {'mu': mu.tolist(), 'sd': sd.tolist(), 'w': w.tolist(), 'features': FEATS}


def own_p(model, x):
    z = np.c_[(x - np.array(model['mu'])) / np.array(model['sd']), np.ones(len(x))]
    return 1 / (1 + np.exp(-z @ np.array(model['w'])))


def rates(p, cls, thr):
    t = cls == 'trash'
    called = np.nan_to_num(p, nan=-1) >= thr
    return float(called[t].mean()), float(called[~t].mean()), called


def choose(p, cls):
    best = None
    for thr in np.unique(np.r_[np.nan_to_num(p[np.isfinite(p)]), 0.0, 1.0]):
        k, c, _ = rates(p, cls, thr)
        m = min(k - 0.90, 0.10 - c)
        if best is None or m > best[0]:
            best = (m, float(thr))
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pose', required=True)
    ap.add_argument('--clip', default='')
    ap.add_argument('--own', action='store_true')
    ap.add_argument('--fit', action='store_true')
    ap.add_argument('--rule', required=True)
    ap.add_argument('--json', default='')
    a = ap.parse_args()
    views = json.loads(Path(a.pose).read_text())['views']
    cls = np.array([v['class'] for v in views])
    if a.clip:
        cv = {v['image']: v for v in json.loads(Path(a.clip).read_text())['views']}
        p = np.array([np.nan if cv[v['image']]['p_trash'] is None else cv[v['image']]['p_trash'] for v in views])
    if a.fit:
        rule = {'verdict': 'clip' if a.clip else 'own', 'fitted_on': a.pose}
        if a.own:
            x = own_x(views)
            ok = np.isfinite(x).all(axis=1)
            rule['model'] = fit_logreg(x[ok], (cls[ok] == 'trash').astype(float))
            p = np.full(len(views), np.nan)
            p[ok] = own_p(rule['model'], x[ok])
        rule['threshold'] = choose(p, cls)
        Path(a.rule).write_text(json.dumps(rule, indent=1))
    rule = json.loads(Path(a.rule).read_text())
    if rule['verdict'] == 'own':
        x = own_x(views)
        ok = np.isfinite(x).all(axis=1)
        p = np.full(len(views), np.nan)
        p[ok] = own_p(rule['model'], x[ok])
    kept, dcalled, called = rates(p, cls, rule['threshold'])
    by = defaultdict(lambda: {'views': 0, 'called': 0, 'pose_ok': 0, 'xy': [], 'yaw': [], 'top': []})
    for v, c in zip(views, called):
        s = by[v['model']]
        s['views'] += 1
        s['called'] += bool(c)
        if c and v['class'] == 'trash':
            s['pose_ok'] += bool(v.get('pose_ok'))
            if v.get('found'):
                s['xy'].append(v['err']['xy_m'])
                s['yaw'].append(v['err']['yaw_rad'])
                s['top'].append(v['err']['top_m'])
    tc = [(v, c) for v, c in zip(views, called) if v['class'] == 'trash' and c]
    pose_ok = sum(bool(v.get('pose_ok')) for v, _ in tc)
    pct = lambda xs, q: round(float(np.percentile(xs, q)), 4) if xs else None  # noqa: E731
    out = {'pose': a.pose, 'rule': a.rule, 'threshold': rule['threshold'], 'views': len(views),
           'trash_views': int((cls == 'trash').sum()), 'distractor_views': int((cls != 'trash').sum()),
           'trash_kept': round(kept, 4), 'distractors_called_trash': round(dcalled, 4),
           'trash_called': len(tc), 'pose_ok': pose_ok, 'pose_ok_fraction': round(pose_ok / len(tc), 4) if tc else None,
           'rule3_literal': pose_ok == len(tc),
           'per_model': {m: {'views': s['views'], 'called': s['called'], 'pose_ok': s['pose_ok'],
                             'xy_p50_p95': [pct(s['xy'], 50), pct(s['xy'], 95)],
                             'yaw_p50_p95': [pct(s['yaw'], 50), pct(s['yaw'], 95)],
                             'top_p50_p95': [pct(s['top'], 50), pct(s['top'], 95)]} for m, s in sorted(by.items())},
           'called': {v['image']: bool(c) for v, c in zip(views, called)}}
    print(json.dumps({k: v for k, v in out.items() if k not in ('called', 'per_model')}))
    for m, s in out['per_model'].items():
        print(m, s)
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
