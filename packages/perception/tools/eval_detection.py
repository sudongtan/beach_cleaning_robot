#!/usr/bin/env python3
"""B6 check 1: YOLOE on the Gazebo dataset (sim/gazebo/tools/detection_dataset.py).

  ~/venvs/beach_perception/bin/python packages/perception/tools/eval_detection.py [--dataset results/b6/dataset]
      [--model models/yoloe-26s-seg_openvino_model] [--conf 0.25] [--json results/b6/check1_<model>.json]

1. Ultralytics `val` on the dataset (data.yaml): P, R, mAP50, mAP50-95 overall and per class (phrase).
2. Our own matching at --conf (greedy by score, IoU >= 0.5, same phrase class): precision / recall per
   group (trash, distractor, bins) and per distance bin (<= 2 m, 2-4 m, 4-6 m), and how often a
   distractor is called trash (the confusion the task can't recover from: it would be picked).
3. The numbers of the pass rule (`rule`, class-agnostic within a group: the material is the classifier's job,
   and the phrase is only a way to find the object): within --within m, trash precision and recall at IoU 0.5
   and distractors called trash. A trash prediction on a trash box beyond --within is ignored; one on nothing
   counts as a false positive whatever its distance (no distance is known for it), so precision errs low.
The pass rule lives in the B6 brief / log, not here.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
BINS = [(0.0, 2.0), (2.0, 4.0), (4.0, 1e9)]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(preds, gts, thr=0.5, same_class=True):
    """Greedy by score: [(pred, gt or None)], unmatched gts."""
    used, out = set(), []
    for p in sorted(preds, key=lambda p: -p['score']):
        best, best_i = None, thr
        for k, g in enumerate(gts):
            if k in used or (same_class and g['phrase'] != p['phrase']):
                continue
            v = iou(p['box'], g['box'])
            if v >= best_i:
                best, best_i = k, v
        if best is not None:
            used.add(best)
        out.append((p, None if best is None else gts[best]))
    return out, [g for k, g in enumerate(gts) if k not in used]


def add_rule_counts(n, preds, gts, within):
    """Add one image to the rule counters (trash tp/fp/fn within `within`, distractors called trash)."""
    trash = [p for p in preds if p['group'] == 'trash']
    pairs, missed = match(trash, [g for g in gts if g['group'] == 'trash'], same_class=False)
    pairs_all, _ = match(trash, gts, same_class=False)
    on_trash = {id(p) for p, g in pairs if g is not None}
    for p, g in pairs:
        if g is not None:
            n['tp' if g['distance_m'] <= within else 'ignored'] += 1
    for p, g in pairs_all:
        if id(p) not in on_trash:
            n['fp'] += 1
    n['fn'] += sum(1 for g in missed if g['distance_m'] <= within)
    near = [g for g in gts if g['group'] == 'distractor' and g['distance_m'] <= within]
    called, _ = match(trash, near, same_class=False)
    n['distractors'] += len(near)
    n['distractors_as_trash'] += sum(1 for p, g in called if g is not None)


def rule_numbers(n, within):
    tp, fp, fn = n['tp'], n['fp'], n['fn']
    return {'within_m': within, 'tp': tp, 'fp': fp, 'fn': fn, 'ignored_beyond': n['ignored'],
            'precision': round(tp / (tp + fp), 3) if tp + fp else None,
            'recall': round(tp / (tp + fn), 3) if tp + fn else None,
            'distractors': n['distractors'],
            'distractors_as_trash': round(n['distractors_as_trash'] / n['distractors'], 3) if n['distractors'] else None}


def main():
    cfg = yaml.safe_load(open(REPO / 'config' / 'perception.yaml'))['perception']['yoloe']
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default=str(REPO / 'results' / 'b6' / 'dataset'))
    ap.add_argument('--model', default=str(REPO / cfg['export_dir'] / f"{Path(cfg['model']).stem}_openvino_model"))
    ap.add_argument('--conf', type=float, default=cfg['min_confidence'])
    ap.add_argument('--json', default='')
    ap.add_argument('--no-val', action='store_true')
    ap.add_argument('--within', type=float, default=4.0, help='distance limit of the rule numbers (m)')
    a = ap.parse_args()
    ds = Path(a.dataset)
    names = list(cfg['prompts'])
    groups = cfg['prompts']
    from ultralytics import YOLO
    model = YOLO(a.model, task='segment')
    res = {'model': a.model, 'conf': a.conf, 'dataset': str(ds)}
    if not a.no_val:
        m = model.val(data=str(ds / 'data.yaml'), imgsz=cfg['imgsz'], batch=1, plots=False, verbose=False)
        res['val'] = {'precision': round(float(m.box.mp), 3), 'recall': round(float(m.box.mr), 3),
                      'mAP50': round(float(m.box.map50), 3), 'mAP50_95': round(float(m.box.map), 3),
                      'per_class_mAP50': {names[int(c)]: round(float(v), 3)
                                          for c, v in zip(m.box.ap_class_index, m.box.ap50)}}
    manifest = json.loads((ds / 'manifest.json').read_text())
    tp, fp, fn = defaultdict(int), defaultdict(int), defaultdict(int)
    tp_d, fn_d = defaultdict(int), defaultdict(int)
    distractor_as_trash = distractors_seen = 0
    ms = []
    rule = defaultdict(int)
    for item in manifest:
        r = model.predict(str(ds / item['image']), imgsz=cfg['imgsz'], conf=a.conf, verbose=False)[0]
        ms.append(sum(r.speed.values()))
        preds = [{'phrase': names[int(c)], 'group': groups[names[int(c)]], 'score': float(s),
                  'box': [float(v) for v in b]}
                 for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy)]
        gts = item['boxes']
        pairs, missed = match(preds, gts)
        for p, g in pairs:
            (tp if g is not None else fp)[p['group']] += 1
            if g is not None:
                tp_d[(g['group'], next(i for i, (lo, hi) in enumerate(BINS) if lo <= g['distance_m'] < hi))] += 1
        for g in missed:
            fn[g['group']] += 1
            fn_d[(g['group'], next(i for i, (lo, hi) in enumerate(BINS) if lo <= g['distance_m'] < hi))] += 1
        add_rule_counts(rule, preds, gts, a.within)
        # group-level confusion: a distractor box matched (any class, IoU >= 0.5) by a trash prediction
        anyc, _ = match(preds, [g for g in gts if g['group'] == 'distractor'], same_class=False)
        distractors_seen += sum(1 for g in gts if g['group'] == 'distractor')
        distractor_as_trash += sum(1 for p, g in anyc if g is not None and p['group'] == 'trash')
    out = {}
    for grp in sorted(set(groups.values())):
        t, f_, n = tp[grp], fp[grp], fn[grp]
        out[grp] = {'precision': round(t / (t + f_), 3) if t + f_ else None,
                    'recall': round(t / (t + n), 3) if t + n else None, 'tp': t, 'fp': f_, 'fn': n,
                    'recall_by_distance': {f"{lo:g}-{hi:g} m": (round(tp_d[(grp, i)] / (tp_d[(grp, i)] + fn_d[(grp, i)]), 3)
                                                                if tp_d[(grp, i)] + fn_d[(grp, i)] else None)
                                           for i, (lo, hi) in enumerate(BINS)}}
    res['own'] = out
    res['rule'] = rule_numbers(rule, a.within)
    res['distractor_called_trash'] = round(distractor_as_trash / distractors_seen, 3) if distractors_seen else None
    res['images'] = len(manifest)
    res['ms_per_image_median'] = round(sorted(ms)[len(ms) // 2], 1) if ms else None
    print(json.dumps(res, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
