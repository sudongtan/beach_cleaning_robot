#!/usr/bin/env python3
"""C3/C4 Phase 1 eye check of a rendered layout set (detection_dataset.py --layout-seeds): random far and close
images with their labels drawn (green trash, orange distractor, the close view's target thick), each beside its
depth image, tiled into check_sheet.png; and depth statistics (valid fraction, range percentiles, and the sand
plane's residual on far images) into check_depth.json.

  python3 sim/gazebo/tools/layout_set_check.py /data/xd/c3c4/tune [--n 5] [--seed 0]
"""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[3]
COL = {'trash': (40, 220, 60), 'distractor': (255, 150, 0)}


def depth_rgb(d, far=10.0):
    v = np.clip(np.nan_to_num(d, nan=far, posinf=far) / far, 0, 1)
    return Image.fromarray((255 * (1 - v)).astype(np.uint8)).convert('RGB')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('--n', type=int, default=5)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    ds = Path(a.dataset)
    man = json.loads((ds / 'manifest.json').read_text())
    rnd = random.Random(a.seed)
    picks = rnd.sample([m for m in man if m['kind'] == 'far'], a.n) + \
        rnd.sample([m for m in man if m['kind'] == 'close'], min(a.n, sum(m['kind'] == 'close' for m in man)))
    tiles = []
    for m in picks:
        img = Image.open(ds / m['image']).convert('RGB')
        dr = ImageDraw.Draw(img)
        for b in m['boxes']:
            thick = 3 if m.get('target') and b['object'] == m['target']['object'] else 1
            dr.rectangle(b['box'], outline=COL.get(b['group'], (255, 0, 255)), width=thick)
            dr.text((b['box'][0], max(0, b['box'][1] - 11)), f"{b['model']} {b['distance_m']}m"
                    + (f" b{b['bury']}" if b.get('bury') else ''), fill=(255, 255, 255))
        dr.text((4, 4), f"{m['image']} {m['kind']}", fill=(255, 255, 0))
        tile = Image.new('RGB', (img.width * 2, img.height))
        tile.paste(img, (0, 0))
        tile.paste(depth_rgb(np.load(ds / m['depth'])['depth']), (img.width, 0))
        tiles.append(tile)
    w, h = tiles[0].size
    sheet = Image.new('RGB', (w, h * len(tiles)))
    for k, t in enumerate(tiles):
        sheet.paste(t, (0, k * h))
    sheet.resize((w // 2, h * len(tiles) // 2)).save(ds / 'check_sheet.png')

    # depth: valid fraction and range; on far images the sand's height residual against the known plane
    cam = yaml.safe_load(open(REPO / 'config' / 'sensors.yaml'))['camera']
    f = cam['width'] / (2 * math.tan(cam['horizontal_fov_rad'] / 2))
    cy = (cam['height'] - 1) / 2
    pitch = math.radians(20)
    stats = {'valid': [], 'p5': [], 'p50': [], 'p95': [], 'sand_resid_mm': []}
    for m in rnd.sample(man, min(40, len(man))):
        d = np.load(ds / m['depth'])['depth']
        ok = np.isfinite(d) & (d > 0)
        stats['valid'].append(float(ok.mean()))
        if ok.any():
            p = np.percentile(d[ok], [5, 50, 95])
            for k, v in zip(('p5', 'p50', 'p95'), p):
                stats[k].append(float(v))
        if m['kind'] == 'far':
            vv, uu = np.nonzero(ok)
            ry = (vv - cy) / f
            down = (ry * math.cos(pitch) + math.sin(pitch)) * d[vv, uu]       # height below the camera
            boxes = np.zeros(d.shape, bool)
            for b in m['boxes']:
                u0, v0, u1, v1 = (int(round(x)) for x in b['box'])
                boxes[max(0, v0 - 3):v1 + 3, max(0, u0 - 3):u1 + 3] = True
            sand = ~boxes[vv, uu]
            stats['sand_resid_mm'].append(float(1000 * np.median(np.abs(down[sand] - 0.33))))
    out = {k: [round(float(x), 4) for x in np.percentile(v, [5, 50, 95])] if v else None for k, v in stats.items()}
    out['images'] = len(man)
    out['close'] = sum(m['kind'] == 'close' for m in man)
    out['close_without_target_box'] = sum(1 for m in man if m['kind'] == 'close' and not m['target']['box'])
    (ds / 'check_depth.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == '__main__':
    main()
