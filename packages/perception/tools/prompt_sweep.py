#!/usr/bin/env python3
"""C3 check 1, failure order: score prompt sets and confidences on the dataset, offline (PyTorch checkpoint).

  ~/venvs/beach_perception/bin/python packages/perception/tools/prompt_sweep.py --sizes s m --json results/c3/prompt_sweep.json

Each set keeps the distractor and bin phrases of config/perception.yaml and swaps the trash phrases. Predicts once at
the lowest confidence, then filters, so every confidence sees the same detections. Rule numbers (eval_detection) are given
per layout half: choose on the even layouts, judge on the odd ones (the sets are tried on the data they are scored on).
"""
import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import yaml

from eval_detection import add_rule_counts, rule_numbers

REPO = Path(__file__).resolve().parents[3]
CONFS = [0.25, 0.15, 0.1, 0.05, 0.02]
TRASH_SETS = {
    'config': None,
    'short': ['bottle', 'can', 'jar', 'cup', 'box', 'container'],
    'scene': ['plastic bottle on the sand', 'metal can on the sand', 'glass bottle on the sand', 'glass jar on the sand',
              'cup on the sand', 'cardboard box on the sand', 'food tin on the sand'],
    'generic': ['trash', 'litter', 'garbage', 'object'],
}


def main():
    cfg = yaml.safe_load(open(REPO / 'config' / 'perception.yaml'))['perception']['yoloe']
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default=str(REPO / 'results' / 'b6' / 'dataset'))
    ap.add_argument('--sizes', nargs='+', default=['s'])
    ap.add_argument('--sets', nargs='+', default=list(TRASH_SETS))
    ap.add_argument('--within', type=float, default=4.0)
    ap.add_argument('--json', default='')
    a = ap.parse_args()
    ds = Path(a.dataset).resolve()
    a.json = str(Path(a.json).resolve()) if a.json else ''
    os.chdir(REPO / cfg['export_dir'])              # checkpoints and the text encoder are here
    manifest = json.loads((ds / 'manifest.json').read_text())
    from ultralytics import YOLOE
    keep = {k: v for k, v in cfg['prompts'].items() if v != 'trash'}
    out = []
    for size in a.sizes:
        model = YOLOE(f'yoloe-26{size}-seg.pt')
        for name in a.sets:
            trash = TRASH_SETS[name] or [k for k, v in cfg['prompts'].items() if v == 'trash']
            names = trash + list(keep)
            groups = {**{t: 'trash' for t in trash}, **keep}
            model.set_classes(names)
            counts = {(c, h): defaultdict(int) for c in CONFS for h in (0, 1)}
            for item in manifest:
                r = model.predict(str(ds / item['image']), imgsz=cfg['imgsz'], conf=min(CONFS), verbose=False)[0]
                preds = [{'phrase': names[int(c)], 'group': groups[names[int(c)]], 'score': float(s),
                          'box': [float(v) for v in b]}
                         for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy)]
                half = int(item['layout']) % 2
                for c in CONFS:
                    add_rule_counts(counts[(c, half)], [p for p in preds if p['score'] >= c], item['boxes'], a.within)
            for c in CONFS:
                row = {'size': size, 'set': name, 'conf': c,
                       'even': rule_numbers(counts[(c, 0)], a.within), 'odd': rule_numbers(counts[(c, 1)], a.within)}
                out.append(row)
                print(json.dumps({k: row[k] for k in ('size', 'set', 'conf')} | {
                    h: {x: row[h][x] for x in ('precision', 'recall', 'distractors_as_trash')} for h in ('even', 'odd')}), flush=True)
                if a.json:
                    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
                    Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
