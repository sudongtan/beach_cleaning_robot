#!/usr/bin/env python3
"""C5 crop set from the replays' show-pose frames (C6-C5 Phase 5, decisions 2026-11-24 "C5 crop set").

replay_pick.py --crops saves the head camera frame after every successful pick, with the gz item origin, the
ground-truth base pose and the item size (rec['crop']). This projects the held item's box into each frame
(camera_joint on trunk = base_link: x 0.32715, z 0.04297, pitched 20 deg down; config/sensors.yaml FOV),
and writes per frame its item box in pixels, the scene's trash model, the material and the tune / judged half
(by mesh; pet, one mesh, by scene seed parity; the half used for tuning is fixed below, before any score).
    c5_crops.py --replays /data/xd/c6c5/base_attach [...] --frames /data/xd/c6c5/crops/base_attach [...] \
        --out /data/xd/c6c5/c5/attach
Writes <out>/manifest.json: [{file (path to the frame), item, model, material, seed, case, box [u0 v0 u1 v1] px,
item_frac (item box over the crop box of --margin), split: tune | judged}] and <out>/boxes.png (all item boxes).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'sim' / 'common'))
import export_terrain  # noqa: E402

CAM_XYZ = np.array([0.32715, 0.0, 0.04297])     # beach_robot.urdf.xacro camera_joint (parent trunk = base_link)
CAM_PITCH = math.radians(20.0)                   # nose down
# tune half per material (drawn once, 2026-11-24, before any crop was scored); the other meshes are judged
TUNE_MESHES = {'can_330', 'glass_bottle_330', 'poly_cup', 'cigarette_pack'}
PET_TUNE_SEEDS_PARITY = 0                        # pet_bottle_500: even scene seeds tune, odd seeds are judged


def quat_to_R(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def project_box(crop, cam):
    """The item's collision box (centre = origin + R (0, 0, h/2)) projected into the frame: [u0 v0 u1 v1]."""
    item, size = np.array(crop['item']), np.array(crop['size'])
    Ri = quat_to_R(*item[3:7])
    c = item[:3] + Ri @ [0.0, 0.0, size[2] / 2]
    corners = np.array([c + Ri @ (np.array([sx, sy, sz]) * size / 2)
                        for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    b = np.array(crop['base'])
    Rb = quat_to_R(*b[3:7])
    p = (corners - b[:3]) @ Rb - CAM_XYZ                      # base_link, relative to the camera origin
    cp, sp = math.cos(CAM_PITCH), math.sin(CAM_PITCH)
    x = cp * p[:, 0] - sp * p[:, 2]                           # camera_link (pitched): forward
    z = sp * p[:, 0] + cp * p[:, 2]                           # up
    y = p[:, 1]                                               # left
    f = cam['width'] / 2 / math.tan(cam['horizontal_fov_rad'] / 2)
    u = cam['width'] / 2 - f * y / x
    v = cam['height'] / 2 - f * z / x
    return [float(u.min()), float(v.min()), float(u.max()), float(v.max())]


def split_of(model, seed):
    if model == 'pet_bottle_500':
        return 'tune' if seed % 2 == PET_TUNE_SEEDS_PARITY else 'judged'
    return 'tune' if model in TUNE_MESHES else 'judged'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--replays', nargs='+', required=True, help='dirs with replay_s*.jsonl')
    ap.add_argument('--frames', nargs='+', required=True, help='the matching --crops dirs, same order')
    ap.add_argument('--out', required=True)
    ap.add_argument('--margin', type=float, default=1.4, help='crop box = item box x this (per side length)')
    a = ap.parse_args()
    cam = yaml.safe_load((REPO / 'config' / 'sensors.yaml').read_text())['camera']
    models = {}
    rows = []
    for rdir, fdir in zip(a.replays, a.frames):
        for f in sorted(Path(rdir).glob('replay_s*.jsonl')):
            for line in open(f):
                r = json.loads(line)
                c = r.get('crop')
                if not c or not c.get('item'):
                    continue
                seed = r['seed']
                if seed not in models:
                    scene = export_terrain.load_scene(seed, REPO / 'bench' / 'scenes.yaml')
                    models[seed] = {t['id']: (t['model'], t['material']) for t in scene['trash']}
                model, material = models[seed][r['scene_id']]
                u0, v0, u1, v1 = project_box(c, cam)
                w, h = u1 - u0, v1 - v0
                cw, ch = min(w * a.margin, cam['width']), min(h * a.margin, cam['height'])
                rows.append({'file': str(Path(fdir) / c['file']), 'item': f"s{seed}_{r['scene_id']}", 'model': model,
                             'material': material, 'seed': seed, 'case': r['case'],
                             'box': [round(v, 1) for v in (u0, v0, u1, v1)],
                             'inside': bool(u0 >= 0 and v0 >= 0 and u1 <= cam['width'] and v1 <= cam['height']),
                             'item_frac': round(w * h / (cw * ch), 3), 'split': split_of(model, seed)})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'manifest.json').write_text(json.dumps(rows, indent=1))
    if rows:
        b = np.array([r['box'] for r in rows])
        print(f'{len(rows)} frames; tune {sum(r["split"] == "tune" for r in rows)}, '
              f'judged {sum(r["split"] == "judged" for r in rows)}; boxes inside the frame '
              f'{sum(r["inside"] for r in rows)}; union u {b[:, 0].min():.0f}-{b[:, 2].max():.0f} '
              f'v {b[:, 1].min():.0f}-{b[:, 3].max():.0f} px')
        try:
            import cv2
            canvas = np.zeros((cam['height'], cam['width'], 3), np.uint8)
            for r in rows:
                u0, v0, u1, v1 = (int(round(v)) for v in r['box'])
                cv2.rectangle(canvas, (u0, v0), (u1, v1), (0, 200, 255) if r['split'] == 'tune' else (255, 120, 0), 1)
            cv2.imwrite(str(out / 'boxes.png'), canvas)
        except ImportError:
            pass


if __name__ == '__main__':
    main()
