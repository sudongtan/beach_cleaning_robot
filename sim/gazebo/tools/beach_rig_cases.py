#!/usr/bin/env python3
"""Pick-rig cases on the beach scenes (C6 Phase 1, notes/briefs/C6-C5.md: "the rig on beach scenes, slopes and
buried items, 10 trials per item"), in R2's case format so replay_pick.py runs them through the grasping node
(and the safety supervisor) instead of the flat rig's direct /cmd_vel.

Per trash model, up to --per-model items from the bench scenes (seeds 0-9), half-buried ones first, then the
steepest; each item is a case at its own SDF pose with every other item at its SDF pose. The robot stands
--standoff m from the item's centre, facing it, on the first approach direction (from the robot's spawn,
then turning in 22.5 deg steps) that is inside the geofence and clear of other objects; z = terrain + the
standing height measured in R2's cases. The next action is put_back (the rig measures the pick; the store is
measured by step 0's replay). Writes <out>/cases_s<seed>.json and <out>/index.json (per case: model, slope,
half_buried, approach yaw).
    beach_rig_cases.py --out /data/xd/c6c5/rig_cases [--per-model 10]
"""
import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / 'sim' / 'common'))
import export_terrain  # noqa: E402
import terrain  # noqa: E402

STAND_Z_M = 0.2965          # base height over the terrain while standing (R2 cases, seed 9: 0.3485 - 0.0519)
REST_ARM = {'arm_elbow': 0.4302, 'arm_forearm_roll': -0.0025, 'arm_left_finger': 0.0149,
            'arm_right_finger': -0.0151, 'arm_shoulder': 0.8251, 'arm_waist': 0.0002,
            'arm_wrist_angle': 2.0846, 'arm_wrist_rotate': 0.0002}   # the arm at rest (R2 seed 9 case 0)
CLEAR_OBJ_M = 0.45          # robot centre to any other trash item or distractor
CLEAR_BIG_M = 1.5           # robot centre to a bin or landmark
FENCE_IN_M = 0.8            # robot centre inside the geofence by this much


def rpy_quat(r, p, y):
    cr, sr, cp, sp, cy, sy = (math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2),
                              math.cos(y / 2), math.sin(y / 2))
    return [sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy]


def slope_deg(t, x, y, d=0.05):
    gx = (terrain.height_at(t, x + d, y) - terrain.height_at(t, x - d, y)) / (2 * d)
    gy = (terrain.height_at(t, x, y + d) - terrain.height_at(t, x, y - d)) / (2 * d)
    return math.degrees(math.atan(math.hypot(float(gx), float(gy))))


def sdf_poses(path):
    """model name -> [x y z r p y] from the generated world."""
    text = path.read_text()
    return {m.group(1): [float(v) for v in m.group(2).split()] for m in re.finditer(
        r"<model name=['\"]([\w]+)['\"]>\s*(?:<static>\w+</static>\s*)?<pose>([^<]+)</pose>", text)}


def manifest_sizes(path):
    import yaml
    return {o['id']: o['size'] for o in yaml.safe_load(path.read_text())['objects']}


def robot_spot(scene, poses, item, spawn, standoff):
    fence = np.array(scene['geofence']['polygon'])
    xmin, ymin = fence.min(axis=0) + FENCE_IN_M
    xmax, ymax = fence.max(axis=0) - FENCE_IN_M
    big = [b['pose'][:2] for b in scene['bins']] + [lm['pose'][:2] for lm in scene['landmarks']]
    others = [p[:2] for sid, p in poses.items() if sid != item and sid.startswith(('trash_', 'distractor_'))]
    c = poses[item]
    base = math.atan2(c[1] - spawn[1], c[0] - spawn[0])     # facing the item, as from the spawn side
    for k in range(16):
        yaw = math.remainder(base + (k + 1) // 2 * (1 if k % 2 else -1) * math.pi / 8, 2 * math.pi)
        x, y = c[0] - standoff * math.cos(yaw), c[1] - standoff * math.sin(yaw)
        if not (xmin <= x <= xmax and ymin <= y <= ymax):
            continue
        if any(math.hypot(x - o[0], y - o[1]) < CLEAR_OBJ_M for o in others):
            continue
        if any(math.hypot(x - o[0], y - o[1]) < CLEAR_BIG_M for o in big):
            continue
        return x, y, yaw
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--per-model', type=int, default=10)
    ap.add_argument('--standoff', type=float, default=0.50, help='robot to item centre (R2 cases: 0.51 m)')
    ap.add_argument('--scenes', default=str(REPO / 'bench' / 'scenes.yaml'))
    a = ap.parse_args()
    gen = REPO / 'sim' / 'gazebo' / 'worlds' / 'generated'
    pool = defaultdict(list)
    for seed in range(10):
        scene = export_terrain.load_scene(seed, Path(a.scenes))
        poses = sdf_poses(gen / f'scene_{seed}.sdf')
        sizes = manifest_sizes(gen / f'scene_{seed}.manifest.yaml')
        spawn = scene['robot_start']['pose'][:2]
        for t in scene['trash']:
            p = poses[t['id']]
            spot = robot_spot(scene, poses, t['id'], spawn, a.standoff)
            pool[t['model']].append(dict(seed=seed, id=t['id'], material=t['material'], half_buried=t['half_buried'],
                                         slope_deg=round(slope_deg(scene['terrain'], p[0], p[1]), 2),
                                         size=sizes[t['id']], spot=spot, scene=scene, poses=poses))
    chosen = defaultdict(list)
    index = []
    for model, items in sorted(pool.items()):
        ok = [i for i in items if i['spot']]
        ok.sort(key=lambda i: (not i['half_buried'], -i['slope_deg'], i['seed'], i['id']))
        for i in ok[:a.per_model]:
            chosen[i['seed']].append((model, i))
        print(f'{model}: {len(items)} items, {len(ok)} with a robot spot, {min(len(ok), a.per_model)} chosen '
              f'({sum(i["half_buried"] for i in ok[:a.per_model])} half-buried)')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for seed, items in sorted(chosen.items()):
        cases = []
        for k, (model, i) in enumerate(items):
            x, y, yaw = i['spot']
            tz = float(terrain.height_at(i['scene']['terrain'], x, y))
            p = i['poses'][i['id']]
            q = rpy_quat(*p[3:6])
            scene = {sid: {'pose6': v, 'src': 'sdf'} for sid, v in i['poses'].items()
                     if sid.startswith(('trash_', 'distractor_'))}
            scene[i['id']] = {'pose': p[:3] + q, 'centre': [p[0], p[1], p[2] + i['size'][2] / 2] + q, 'src': 'target'}
            cases.append({'case': k, 'seed': seed, 'run_id': 'beach_rig', 't': 0.0, 'item': i['id'],
                          'scene_id': i['id'], 'size': i['size'], 'class': i['material'],
                          'robot': {'x': round(x, 4), 'y': round(y, 4), 'z': round(tz + STAND_Z_M, 4),
                                    'yaw': round(yaw, 4), 'quat': [0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]},
                          'arm': REST_ARM, 'basket': {}, 'missing_basket': [], 'person_phase': 0.0,
                          'person_period': 0.0,
                          'row': {'pick': {'success': True, 'message': 'ok', 'class': 'ok'},
                                  'next': {'action': 'put_back'}},
                          'scene': scene})
            index.append({'seed': seed, 'case': k, 'id': i['id'], 'model': model, 'material': i['material'],
                          'half_buried': i['half_buried'], 'slope_deg': i['slope_deg'], 'approach_yaw': round(yaw, 3)})
        (out / f'cases_s{seed}.json').write_text(json.dumps(cases, indent=1))
    (out / 'index.json').write_text(json.dumps(index, indent=1))
    print(f'{len(index)} cases over seeds {sorted(chosen)} -> {out}')


if __name__ == '__main__':
    main()
