#!/usr/bin/env python3
"""C4 close look on the shared layout set's close views (detection_dataset.py --layout-seeds --close): pose
estimate and verdict features per view, written to a JSON; --summary scores it against the pass rules
(notes/logs/C3-C4.md "Pass rules", "C4 pose limits").

  python3 packages/perception/tools/close_eval.py --dataset /data/xd/c3c4/tune --json results/c3c4/close/tune_own.json
  python3 packages/perception/tools/close_eval.py --summary results/c3c4/close/tune_own.json [--verdict ...]

The candidate: the target's true centre plus a seeded offset (uniform in a disk of --offset-m, rng [layout, view
index]): the rough world-model pose the task would hand over (ground-truth candidates; C3's far estimate is
coarser). Its search box: a cylinder of --search-m around it, sand to --top-m, projected into the image.
Pose (own, `depth_geometry.from_box_classical`): RANSAC sand plane on the box's border ring, the largest blob
more than min_height above it, PCA footprint; --centre mean|mid. World pose from the camera pose of the view.
Verdict features from the blob (image-sized mask): height, footprint, saturation, hue spread, rectangularity
(area / min-area rectangle), solidity; the verdict thresholds come from tune (--summary --fit).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'packages' / 'perception'))
sys.path.insert(0, str(REPO / 'sim' / 'gazebo' / 'tools'))
from perception import depth_geometry as dg  # noqa: E402

G = 0.15 - 0.02          # usable jaw gap: open 0.15 m (variant:=custom) - jaw_margin_m (config/robot_limits.yaml)


def limits(size):
    """(xy limit m, yaw limit rad or None) of an item: notes/logs/C3-C4.md "C4 pose limits"."""
    narrow, long = sorted(size[:2])
    xy = round(max(0.0, min(0.015, (G - narrow) / 2 - 0.005)), 6)
    if long / narrow < 1.3:
        return xy, None
    th = 0.0
    while th < math.radians(10) and long * math.sin(th) + narrow * math.cos(th) <= G:
        th += math.radians(0.01)
    return xy, min(th, math.radians(10))


def cam_rot(cam):
    """Rotation optical -> world and the camera's world position (detection_dataset.project's inverse)."""
    x, y, yaw, h, pitch = cam
    cp, sp, c, s = math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    # optical (x right, y down, z fwd) -> pitched body (fwd, left, up)
    o2p = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    # pitched -> body: fwd = cp*xf + sp*zf, up = -sp*xf + cp*zf
    p2b = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    b2w = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return b2w @ p2b @ o2p, np.array([x, y, h])


def search_box(centre, cam, K, w, h, r, top):
    import detection_dataset as dd
    pts = np.array([[centre[0] + r * math.cos(a), centre[1] + r * math.sin(a), z]
                    for a in np.linspace(0, 2 * math.pi, 16, endpoint=False) for z in (0.0, top)])
    b = dd.project(pts, cam[:3], K, w, h, near_clip=True)
    return None if b is None else [max(0.0, b[0]), max(0.0, b[1]), min(w, b[2]), min(h, b[3])]


def features(rgb, mask, size, height):
    import cv2
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    s, hue = hsv[..., 1][mask].astype(float), hsv[..., 0][mask].astype(float) * 2 * math.pi / 180
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    area = float(mask.sum())
    (_, _), (rw, rh), _ = cv2.minAreaRect(c)
    hull = cv2.contourArea(cv2.convexHull(c))
    return {'height_m': round(height, 4), 'long_m': round(max(size[:2]), 4), 'narrow_m': round(min(size[:2]), 4),
            'sat_mean': round(float(s.mean()), 2), 'sat_p90': round(float(np.percentile(s, 90)), 2),
            'hue_spread': round(float(1 - math.hypot(np.cos(hue).mean(), np.sin(hue).mean())), 4),
            'val_mean': round(float(hsv[..., 2][mask].mean()), 2),
            'rect': round(area / max(rw * rh, 1.0), 4), 'solidity': round(area / max(hull, 1.0), 4),
            'px': int(area)}


def run(a):
    import cv2
    cfg = yaml.safe_load(open(REPO / 'config' / 'perception.yaml'))['perception']['classical']
    camc = yaml.safe_load(open(REPO / 'config' / 'sensors.yaml'))['camera']
    K = dg.intrinsics(camc['width'], camc['height'], camc['horizontal_fov_rad'])
    ds = Path(a.dataset).resolve()
    man = [m for m in json.loads((ds / 'manifest.json').read_text()) if m['kind'] == 'close']
    out = []
    for k, m in enumerate(man):
        t = m['target']
        rng = np.random.default_rng([m['layout'], k])
        r, phi = a.offset_m * math.sqrt(rng.uniform()), rng.uniform(-math.pi, math.pi)
        rough = [t['centre'][0] + r * math.cos(phi), t['centre'][1] + r * math.sin(phi)]
        rec = {'image': m['image'], 'layout': m['layout'], 'object': t['object'], 'model': t['model'],
               'class': t['class'], 'bury': t['bury'], 'rough': [round(v, 4) for v in rough]}
        depth = np.load(ds / m['depth'])['depth'].astype(float)
        if a.depth_noise:
            depth = depth + np.random.default_rng([m['layout'], k, 1]).normal(0, a.depth_noise, depth.shape)
        h, w = depth.shape
        R, pc = cam_rot(m['camera'])
        box = search_box(rough, m['camera'], K, w, h, a.search_m, a.top_m)
        geo = None
        if box is not None:
            geo = dg.from_box_classical(box, depth, K, camc['depth_min_m'], camc['depth_max_m'], R.T @ [0, 0, 1],
                                        cfg['ring_px'], a.min_height or cfg['min_height_m'], 15,
                                        cfg['ransac_iterations'], cfg['ransac_tol_m'], return_mask=True,
                                        centre_mode=a.centre, top_quantile=a.top_q)
        rec['box'] = box
        if geo is None:
            rec['found'] = False
            out.append(rec)
            continue
        centre, size, yaw, mask, (n, d) = geo
        cw = R @ centre + pc
        # yaw: footprint()'s main axis (angle in its plane basis of n) -> world
        e1 = np.cross(n, [0.0, 0.0, 1.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        ax = R @ (math.cos(yaw) * e1 + math.sin(yaw) * e2)
        top = float(cw[2] + size[2] / 2)              # the top: the centre is put half the height down
        rec.update({'found': True, 'centre': [round(float(v), 4) for v in cw], 'size': [round(float(v), 4) for v in size],
                    'yaw': round(math.atan2(ax[1], ax[0]), 4), 'top_m': round(top, 4),
                    'height_m': round(float(size[2]), 4)})
        rgb = cv2.cvtColor(cv2.imread(str(ds / m['image'])), cv2.COLOR_BGR2RGB)
        rec['features'] = features(rgb, mask, size, float(size[2]))
        ex, ey = cw[0] - t['centre'][0], cw[1] - t['centre'][1]
        dyaw = (rec['yaw'] - t['yaw'] + math.pi / 2) % math.pi - math.pi / 2
        xy_lim, yaw_lim = limits(t['size'])
        rec['err'] = {'xy_m': round(math.hypot(ex, ey), 4), 'yaw_rad': round(abs(dyaw), 4),
                      'top_m': round(abs(top - t['visible_top_z']), 4)}
        rec['limits'] = {'xy_m': round(xy_lim, 4), 'yaw_rad': None if yaw_lim is None else round(yaw_lim, 4)}
        rec['pose_ok'] = bool(rec['err']['xy_m'] <= xy_lim and (yaw_lim is None or rec['err']['yaw_rad'] <= yaw_lim)
                              and rec['err']['top_m'] <= 0.01)
        out.append(rec)
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps({'dataset': str(ds), 'args': {k: v for k, v in vars(a).items() if k != 'json'},
                                        'views': out}))
    print(f"{len(out)} close views, {sum(r.get('found', False) for r in out)} found -> {a.json}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset')
    ap.add_argument('--json')
    ap.add_argument('--offset-m', type=float, default=0.10)
    ap.add_argument('--search-m', type=float, default=0.15)
    ap.add_argument('--top-m', type=float, default=0.25)
    ap.add_argument('--min-height', type=float, default=0.0, help='0 = config classical.min_height_m')
    ap.add_argument('--centre', choices=['mean', 'mid'], default='mean')
    ap.add_argument('--depth-noise', type=float, default=0.0)
    ap.add_argument('--top-q', type=float, default=1.0, help='quantile of the blob heights for the top (1 = max)')
    a = ap.parse_args()
    run(a)


if __name__ == '__main__':
    main()
