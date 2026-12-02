#!/usr/bin/env python3
"""Export YOLOE-26 with our text prompts baked in (B6), for perception:=yoloe | classical.

  ~/venvs/beach_perception/bin/python packages/perception/tools/export_yoloe.py [--model yoloe-26s-seg.pt]
      [--format openvino] [--predict IMAGE]

Reads config/perception.yaml `yoloe` (model, prompts, imgsz), sets the classes (the first run downloads
the checkpoint and the ~254 MB MobileCLIP text encoder; Ultralytics docs "YOLOE"), saves the prompt
embeddings (.npz) and exports to <export_dir>/<model stem>_<format>_model. Exports are static: the
classes are fixed in the weights. Weights and exports are git-ignored; this script regenerates them.
"""
import argparse
import os
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]


def main():
    cfg = yaml.safe_load(open(REPO / 'config' / 'perception.yaml'))['perception']['yoloe']
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=cfg['model'])
    ap.add_argument('--format', default='openvino')
    ap.add_argument('--predict', default='', help='an image to run once after export (check)')
    a = ap.parse_args()
    out = REPO / cfg['export_dir']
    out.mkdir(exist_ok=True)
    os.chdir(out)                                   # checkpoints and the text encoder land here
    from ultralytics import YOLOE
    names = list(cfg['prompts'])
    model = YOLOE(a.model)
    model.set_classes(names)
    stem = Path(a.model).stem
    model.save_prompt_embeddings(f'{stem}_prompts.npz')
    path = model.export(format=a.format, imgsz=cfg['imgsz'])
    print('exported', path, 'classes', names)
    if a.predict:
        exported = YOLOE(path) if a.format == 'pt' else __import__('ultralytics').YOLO(path, task='segment')
        r = exported.predict(a.predict, imgsz=cfg['imgsz'], conf=cfg['min_confidence'], verbose=False)[0]
        print('predict:', [(r.names[int(c)], round(float(s), 2)) for c, s in zip(r.boxes.cls, r.boxes.conf)])


if __name__ == '__main__':
    main()
