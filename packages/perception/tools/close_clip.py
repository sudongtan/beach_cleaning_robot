#!/usr/bin/env python3
"""C4 verdict variant (a): CLIP (the C5 backend, config perception.material_classifier.clip) on the ground crop
around the projected candidate of every close view; P(trash) = the summed softmax over the trash phrases
against the distractor phrases and sand. Same candidates as close_eval.py (true centre + the seeded offset).

  ~/venvs/beach_perception/bin/python packages/perception/tools/close_clip.py --dataset /data/xd/c3c4/tune \
      --json results/c3c4/close/tune_clip.json

The crop: close_eval.search_box (cylinder --search-m, sand to --top-m) made square around its centre, side
max(box side) * --pad, at least --min-px; clipped to the image.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(REPO / 'packages' / 'perception'))
import close_eval as ce  # noqa: E402
from perception import depth_geometry as dg  # noqa: E402
from perception.material_logic import clip_probs, normalize, text_ensemble  # noqa: E402

TRASH = ['a photo of a plastic bottle', 'a photo of an aluminium can', 'a photo of a tin can',
         'a photo of a glass bottle', 'a photo of a glass jar', 'a photo of a plastic cup',
         'a photo of a cigarette pack', 'a photo of a plastic food container']
OTHER = ['a photo of a rock', 'a photo of a seashell', 'a photo of seaweed', 'a photo of driftwood',
         'a photo of sand']


def crop_box(box, w, h, pad, min_px):
    cu, cv = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    s = max(min_px, pad * max(box[2] - box[0], box[3] - box[1])) / 2
    return [int(max(0, cu - s)), int(max(0, cv - s)), int(min(w, cu + s)), int(min(h, cv + s))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--json', required=True)
    ap.add_argument('--offset-m', type=float, default=0.10)
    ap.add_argument('--search-m', type=float, default=0.15)
    ap.add_argument('--top-m', type=float, default=0.25)
    ap.add_argument('--pad', type=float, default=1.2)
    ap.add_argument('--min-px', type=int, default=64)
    a = ap.parse_args()
    import cv2
    import open_clip
    import torch
    from PIL import Image
    cfg = yaml.safe_load(open(REPO / 'config' / 'perception.yaml'))['perception']['material_classifier']['clip']
    camc = yaml.safe_load(open(REPO / 'config' / 'sensors.yaml'))['camera']
    K = dg.intrinsics(camc['width'], camc['height'], camc['horizontal_fov_rad'])
    torch.set_num_threads(cfg['threads'])
    model, _, pre = open_clip.create_model_and_transforms(cfg['model'], pretrained=cfg['pretrained'])
    model.eval()
    tok = open_clip.get_tokenizer(cfg['model'])
    phrases = TRASH + OTHER
    with torch.no_grad():
        text = normalize(model.encode_text(tok(phrases)).numpy())
    classes = text_ensemble(text, [[i] for i in range(len(phrases))])
    scale = float(model.logit_scale.exp())
    ds = Path(a.dataset).resolve()
    man = [m for m in json.loads((ds / 'manifest.json').read_text()) if m['kind'] == 'close']
    out = []
    for k, m in enumerate(man):
        t = m['target']
        rng = np.random.default_rng([m['layout'], k])      # the same offset as close_eval.py
        r, phi = a.offset_m * math.sqrt(rng.uniform()), rng.uniform(-math.pi, math.pi)
        rough = [t['centre'][0] + r * math.cos(phi), t['centre'][1] + r * math.sin(phi)]
        rgb = cv2.cvtColor(cv2.imread(str(ds / m['image'])), cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        box = ce.search_box(rough, m['camera'], K, w, h, a.search_m, a.top_m)
        rec = {'image': m['image'], 'object': t['object'], 'model': t['model'], 'class': t['class']}
        if box is None:
            rec['p_trash'] = None
            out.append(rec)
            continue
        c = crop_box(box, w, h, a.pad, a.min_px)
        with torch.no_grad():
            f = model.encode_image(pre(Image.fromarray(rgb[c[1]:c[3], c[0]:c[2]])).unsqueeze(0)).numpy()[0]
        p = clip_probs(f, classes, scale)
        rec.update({'crop': c, 'p_trash': round(float(p[:len(TRASH)].sum()), 4),
                    'top': phrases[int(np.argmax(p))]})
        out.append(rec)
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps({'dataset': str(ds), 'args': vars(a), 'phrases': phrases, 'views': out}))
    print(f'{len(out)} close views -> {a.json}')


if __name__ == '__main__':
    main()
