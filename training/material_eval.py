#!/usr/bin/env python3
"""Offline check of a material classifier on the labelled crop set (C4).

The crop folder holds images and manifest.json: [{"file", "item", "material", "view"}]. Within each
item the even views calibrate and the odd views judge. own is fitted on the calibration half only
(so its calibration confidence is optimistic; the judged half isn't). The threshold is the lowest
one with contamination <= the limit in config/perception.yaml on the calibration half, and only the
judged half counts. Writes results/c4/<name>.json.
C5 (C6-C5 Phase 5): a manifest from training/c5_crops.py carries `split` (tune | judged, fixed by mesh before any
score); then that split is used instead of the views, --box sets the crop box and --out-dir the result folder;
--item-box M crops each frame to its own item box (the manifest's `box`, px) scaled by M per side (off: one box).

Run from the repo root with a Python that has perception on its path, for clip with open_clip:
  python3 training/material_eval.py --crops DIR --mode own --save
"""

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from perception import config
from perception.material_backends import ClipBackend
from perception.material_logic import (NearestCentroids, best, choose_threshold, color_features, confusion,
                                       contamination, crop, split_views, to_bins)


def item_crop_box(px_box, margin, width, height):
    """A manifest item box [u0 v0 u1 v1] (px) scaled by margin per side about its centre, clipped to the frame,
    as crop()'s image fractions."""
    u0, v0, u1, v1 = px_box
    cu, cv, hw, hh = (u0 + u1) / 2, (v0 + v1) / 2, (u1 - u0) * margin / 2, (v1 - v0) * margin / 2
    return {'u': [max(0.0, (cu - hw) / width), min(1.0, (cu + hw) / width)],
            'v': [max(0.0, (cv - hh) / height), min(1.0, (cv + hh) / height)]}


def read(rows, root, box, item_margin=None):
    out = []
    for r in rows:
        img = cv2.cvtColor(cv2.imread(str(root / r['file'])), cv2.COLOR_BGR2RGB)
        b = box if item_margin is None else item_crop_box(r['box'], item_margin, img.shape[1], img.shape[0])
        out.append(crop(img, b))
    return out


def predict(probs_of, images, classes):
    out, times = [], []
    for img in images:
        t0 = time.perf_counter()
        out.append(best(probs_of(img), classes))
        times.append(time.perf_counter() - t0)
    return [o[0] for o in out], [o[1] for o in out], float(np.median(times) * 1e3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--crops', type=Path, required=True)
    ap.add_argument('--mode', choices=['clip', 'own'], required=True)
    ap.add_argument('--repo', type=Path, default=Path('.'))
    ap.add_argument('--name', help='result file name (default: the mode)')
    ap.add_argument('--save', action='store_true', help='own: write the model to the path in the config')
    ap.add_argument('--calibration-only', action='store_true', help='numbers of the calibration half; the judged half stays closed')
    ap.add_argument('--box', help='crop box u0,u1,v0,v1 (image fractions; default: config perception.yaml)')
    ap.add_argument('--out-dir', type=Path, help='result folder (default: <repo>/results/c4)')
    ap.add_argument('--item-box', type=float, help='crop each frame to its manifest box x this per side (C5)')
    args = ap.parse_args()

    cfg = config.load(args.repo)
    mc, sorting = cfg['perception']['material_classifier'], cfg['sorting']
    classes = sorted(cfg['materials'])
    rows = json.load(open(args.crops / 'manifest.json'))
    if all('split' in r for r in rows):
        cal, judged = [r for r in rows if r['split'] == 'tune'], [r for r in rows if r['split'] == 'judged']
    else:
        cal, judged = split_views(rows)
    box = mc['crop']
    if args.box:
        u0, u1, v0, v1 = (float(x) for x in args.box.split(','))
        box = {'u': [u0, u1], 'v': [v0, v1]}
    cal_img, judged_img = read(cal, args.crops, box, args.item_box), read(judged, args.crops, box, args.item_box)

    if args.mode == 'clip':
        probs_of = ClipBackend(mc['clip'], classes).probs
    else:
        model = NearestCentroids.fit([color_features(i) for i in cal_img], [r['material'] for r in cal], classes)
        probs_of = lambda img: model.probs(color_features(img))
        if args.save:
            path = args.repo / mc['own']['model']
            path.parent.mkdir(parents=True, exist_ok=True)
            model.save(path)

    rules, fallback, limit = sorting['rules'], sorting['fallback_bin'], mc['contamination_limit']
    pred, conf, _ = predict(probs_of, cal_img, classes)
    threshold = choose_threshold([r['material'] for r in cal], pred, conf, rules, fallback, limit)
    if args.calibration_only:
        truth = [r['material'] for r in cal]
        bins = to_bins(pred, conf, threshold, rules, fallback) if threshold is not None else [fallback] * len(truth)
        recyclable = [b == 'recyclable' for t, b in zip(truth, bins) if rules[t] == 'recyclable']
        print(json.dumps({'mode': args.mode, 'threshold': threshold, 'contamination': contamination(truth, bins, rules)[0],
                          'recyclable_reaching_their_bin': float(np.mean(recyclable)) if recyclable else 0.0,
                          'accuracy': float(np.mean([p == t for p, t in zip(pred, truth)]))}, indent=2))
        return
    pred, conf, ms = predict(probs_of, judged_img, classes)
    truth = [r['material'] for r in judged]
    rate, sent = (None, 0) if threshold is None else contamination(truth, to_bins(pred, conf, threshold, rules, fallback), rules)
    recyclable = [b == 'recyclable' for t, b in zip(truth, to_bins(pred, conf, threshold, rules, fallback)) if rules[t] == 'recyclable'] if threshold is not None else []
    recall = float(np.mean(recyclable)) if recyclable else 0.0
    result = {'mode': args.mode, 'classes': classes, 'crops_calibration': len(cal), 'crops_judged': len(judged),
              'threshold': threshold, 'contamination_limit': limit, 'contamination': rate, 'in_recyclable_bin': sent,
              'recyclable_reaching_their_bin': recall,
              'accuracy': float(np.mean([p == t for p, t in zip(pred, truth)])),
              'confusion_rows_true_columns_predicted': confusion(truth, pred, classes).tolist(),
              'median_latency_ms': ms, 'passed': rate is not None and rate <= limit}
    result['crop_box'] = box if args.item_box is None else {'item_box_margin': args.item_box}
    out = (args.out_dir or args.repo / 'results' / 'c4') / f'{args.name or args.mode}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(out, 'w'), indent=2)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
