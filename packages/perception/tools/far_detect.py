#!/usr/bin/env python3
"""C3 far detection on the shared layout set (sim/gazebo/tools/detection_dataset.py --layout-seeds): predict
candidates for every far image of a set, write them to a JSON (far_eval.py scores them).

  ~/venvs/beach_perception/bin/python packages/perception/tools/far_detect.py --dataset /data/xd/c3c4/tune \
      --variant yoloe --size s --prompts config+generic --imgsz 1280 --mode full --json results/c3c4/far/<name>.json
  python3 packages/perception/tools/far_detect.py --dataset ... --variant classical --json ...

Candidates are class-agnostic (the close look decides, C4): every box a variant reports is one, with its score.
YOLOE predicts once at --conf (the lowest of the sweep); far_eval.py filters by confidence.
  --mode full:  the whole image at --imgsz
  --mode strip: full at 640 + the band below the horizon (rows --strip, where 1.3-6 m lands) upscaled 2x
  --mode sahi:  full at 640 + overlapping slices (SAHI's scheme, Akyon et al. 2022: slice, predict, shift back,
                merge with the full-image pass by NMS); our own slicing, the sahi package has no YOLOE wrapper
classical: depth only, no model (perception/far_classical.py, the code of the far_classical node).
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[3]
GENERIC = ['object', 'item on the sand']


def nms(preds, thr=0.5):
    """Class-agnostic greedy NMS on [{'box', 'score'}]."""
    from eval_detection import iou
    out = []
    for p in sorted(preds, key=lambda p: -p['score']):
        if all(iou(p['box'], q['box']) < thr for q in out):
            out.append(p)
    return out


def prompt_names(cfg, prompts):
    names = []
    for part in prompts.split('+'):
        names += list(cfg['prompts']) if part == 'config' else GENERIC if part == 'generic' else [part]
    return list(dict.fromkeys(names))


class Yoloe:
    def __init__(self, a, cfg):
        from ultralytics import YOLOE
        os.chdir(REPO / cfg['export_dir'])               # the checkpoints and the text encoder are here
        self.model = YOLOE(f'yoloe-26{a.size}-seg.pt')
        self.names = prompt_names(cfg, a.prompts)
        self.model.set_classes(self.names)
        self.a = a

    def run(self, img, imgsz, du=0.0, dv=0.0, scale=1.0):
        r = self.model.predict(img, imgsz=imgsz, conf=self.a.conf, verbose=False)[0]
        return [{'box': [float(b[0]) / scale + du, float(b[1]) / scale + dv, float(b[2]) / scale + du,
                         float(b[3]) / scale + dv], 'score': float(s), 'phrase': self.names[int(c)]}
                for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy)]

    def __call__(self, rgb, depth):
        import cv2
        a = self.a
        if a.mode == 'full':
            return nms(self.run(rgb, a.imgsz))
        preds = self.run(rgb, 640)
        if a.mode == 'strip':
            v0, v1 = a.strip
            band = cv2.resize(rgb[v0:v1], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            preds += self.run(band, 2 * rgb.shape[1], 0, v0, 2.0)
        else:
            h, w = rgb.shape[:2]
            sw, sh = a.slice
            step_u, step_v = int(sw * (1 - a.overlap)), int(sh * (1 - a.overlap))
            for v0 in sorted({*range(0, max(1, h - sh + 1), step_v), max(0, h - sh)}):
                for u0 in sorted({*range(0, max(1, w - sw + 1), step_u), max(0, w - sw)}):
                    tile = cv2.resize(rgb[v0:v0 + sh, u0:u0 + sw], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                    preds += self.run(tile, 2 * max(sw, sh), u0, v0, 2.0)
        return nms(preds)


class Classical:
    """Depth-only far detector: perception.far_classical (the far_classical node's code), args from the CLI."""

    def __init__(self, a, cfg, cam):
        from perception import depth_geometry as dg
        from perception.far_classical import FarClassical, max_extent
        c = cfg['classical']
        objs = yaml.safe_load(open(REPO / 'sim' / 'common' / 'objects.yaml'))
        self.det = FarClassical(dg.intrinsics(cam['width'], cam['height'], cam['horizontal_fov_rad']),
                                cam['depth_min_m'], cam['depth_max_m'], a.min_height or c['min_height_m'],
                                c['ransac_iterations'], c['ransac_tol_m'], max_extent(objs), a.min_px, a.jump_m,
                                a.max_range, a.box3d)
        self.a, self.rng = a, self.det.rng

    def box3d(self, p, n, d, h, w):
        return self.det.cluster_box(p, n, d, h, w)[0]

    def __call__(self, rgb, depth):
        if self.a.depth_noise:
            depth = depth + self.rng.normal(0, self.a.depth_noise, depth.shape).astype(np.float32)
        return [{'box': c['box'], 'score': c['score'], 'phrase': 'candidate', 'range_m': c['range_m']}
                for c in self.det(depth)]


def main():
    cfg = yaml.safe_load(open(REPO / 'config' / 'perception.yaml'))['perception']
    cam = yaml.safe_load(open(REPO / 'config' / 'sensors.yaml'))['camera']
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--variant', choices=['yoloe', 'classical'], required=True)
    ap.add_argument('--size', default='s')
    ap.add_argument('--prompts', default='config+generic', help="'+'-joined: config, generic or a phrase")
    ap.add_argument('--conf', type=float, default=0.02)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--mode', choices=['full', 'strip', 'sahi'], default='full')
    ap.add_argument('--strip', type=int, nargs=2, default=[50, 250], help='rows of the band (1.3-6 m on flat sand)')
    ap.add_argument('--slice', type=int, nargs=2, default=[320, 240])
    ap.add_argument('--overlap', type=float, default=0.2)
    ap.add_argument('--min-height', type=float, default=0.0, help='classical: 0 = config')
    ap.add_argument('--min-px', type=int, default=6)
    ap.add_argument('--jump-m', type=float, default=0.15)
    ap.add_argument('--max-range', type=float, default=10.0)
    ap.add_argument('--box3d', action='store_true', help='classical: box of the fitted 3D box (down to the sand)')
    ap.add_argument('--depth-noise', type=float, default=0.0, help='classical: gaussian depth noise (m) added')
    ap.add_argument('--json', required=True)
    a = ap.parse_args()
    ds = Path(a.dataset).resolve()
    out_path = Path(a.json).resolve()
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    sys.path.insert(0, str(REPO / 'packages' / 'perception'))
    manifest = [m for m in json.loads((ds / 'manifest.json').read_text()) if m['kind'] == 'far']
    det = Yoloe(a, cfg['yoloe']) if a.variant == 'yoloe' else Classical(a, cfg, cam)
    import cv2
    preds, times = {}, []
    for m in manifest:
        rgb = cv2.cvtColor(cv2.imread(str(ds / m['image'])), cv2.COLOR_BGR2RGB)
        depth = np.load(ds / m['depth'])['depth']
        t0 = time.perf_counter()
        preds[m['image']] = det(rgb, depth)
        times.append(time.perf_counter() - t0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({'dataset': str(ds), 'args': {k: v for k, v in vars(a).items() if k != 'json'},
                                    'images': len(manifest), 'ms_per_image_p50': round(1000 * float(np.median(times)), 1),
                                    'preds': preds}))
    print(f'{len(manifest)} images, {sum(map(len, preds.values()))} candidates, '
          f'{1000 * np.median(times):.0f} ms/image -> {out_path}')


if __name__ == '__main__':
    main()
