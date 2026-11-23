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
classical: depth only, no model. RANSAC sand plane over the whole image, pixels more than min_height_m above
it, connected components (4-neighbour, split at depth jumps > --jump_m), size limits from objects.yaml.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import yaml
from scipy import ndimage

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
    """Depth-only far detector (module docstring)."""

    def __init__(self, a, cfg, cam):
        from perception import depth_geometry as dg
        self.dg, self.a = dg, a
        c = cfg['classical']
        self.min_h, self.iters, self.tol = a.min_height or c['min_height_m'], c['ransac_iterations'], c['ransac_tol_m']
        self.K = dg.intrinsics(cam['width'], cam['height'], cam['horizontal_fov_rad'])
        self.near, self.far = cam['depth_min_m'], cam['depth_max_m']
        objs = yaml.safe_load(open(REPO / 'sim' / 'common' / 'objects.yaml'))
        r = [s['footprint_radius'] for sec in ('trash', 'distractors') for s in objs[sec].values()]
        self.max_extent = 2 * max(r) + 0.1                # longest object (driftwood) + margin
        self.rng = np.random.default_rng(0)

    def __call__(self, rgb, depth):
        dg, h, w = self.dg, *depth.shape
        if self.a.depth_noise:
            depth = depth + self.rng.normal(0, self.a.depth_noise, depth.shape).astype(np.float32)
        ok = dg.valid(depth, self.near, min(self.far, self.a.max_range))
        vv, uu = np.nonzero(ok)
        if len(uu) < 100:
            return []
        pts = dg.back_project(uu, vv, depth[vv, uu], self.K)
        sample = pts[self.rng.choice(len(pts), min(4000, len(pts)), replace=False)]
        plane = dg.ransac_plane(sample, self.iters, self.tol)
        if plane is None:
            return []
        n, d = plane
        if n[1] > 0:                                     # optical frame: y down, the sand normal points up (-y)
            n, d = -n, -d
        hgt = pts @ n + d
        above = np.zeros((h, w), bool)
        above[vv, uu] = hgt > self.min_h
        hmap = np.zeros((h, w), np.float32)
        hmap[vv, uu] = hgt
        # split at depth jumps: an item in front of another is a separate cluster
        dz = np.zeros((h, w), bool)
        dz[:, 1:] |= np.abs(np.diff(depth, axis=1)) > self.a.jump_m
        dz[1:, :] |= np.abs(np.diff(depth, axis=0)) > self.a.jump_m
        labels, k = ndimage.label(above & ~dz)
        out = []
        for i, sl in enumerate(ndimage.find_objects(labels), 1):
            if sl is None:
                continue
            m = labels[sl] == i
            if m.sum() < self.a.min_px:
                continue
            ys, xs = np.nonzero(m)
            us, vs = xs + sl[1].start, ys + sl[0].start
            p = dg.back_project(us, vs, depth[vs, us], self.K)
            ext = float(np.max(np.ptp(p, axis=0)))
            top = float(hmap[vs, us].max())
            if ext > self.max_extent or top > 0.6:       # no trash or distractor is longer or taller
                continue
            out.append({'box': [float(us.min()), float(vs.min()), float(us.max() + 1), float(vs.max() + 1)],
                        'score': float(min(1.0, top / 0.1)), 'phrase': 'candidate',
                        'range_m': round(float(np.median(depth[vs, us])), 3)})
        return out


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
