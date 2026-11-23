#!/usr/bin/env python3
"""B6 check 1 data: Gazebo head-camera images of trash, distractors and bins with ground-truth 2D boxes.

  python3 sim/gazebo/tools/detection_dataset.py [--out results/b6/dataset] [--layouts 8] [--views 40]
  python3 sim/gazebo/tools/detection_dataset.py --closeup [--out results/b6/closeup] [--closeup-views 12]

Per layout (deterministic from its index): the trash models (twice each), distractors and, in every
other layout, the two bins, scattered on flat sand with random yaw, >= 0.5 m apart; --views static
head-height cameras (0.33 m: walking height 0.285 + camera 0.043, pitched 20 deg down, the Go2 head camera) at 1-6 m from a random
object, looking at it. Rendered headless (`gz sim -s --headless-rendering`, own GZ partition) with the
B5 visuals (load_scene.object_model). Ground truth: each object's 3D box (objects.yaml collision
extent) projected into the camera, clipped to the image; kept if >= 40 % of it is inside and it is
>= 4 px wide and high; dropped when >= 60 % of it is covered by the box of a nearer object (occluded,
e.g. a rock behind a bin). --relabel applies that filter to an existing dataset's manifest. Writes images/, labels/ (YOLO format: class cx cy w h, normalised),
data.yaml (class names = the prompt phrases of config/perception.yaml, in the model's order) and
manifest.json (per image: camera pose, per box: object, model, group, distance). --closeup: each trash model
alone in the air at the CLASSIFY show pose in front of the head camera, random yaw and a little position jitter
(the arm is not rendered); manifest adds `material`. Run it with no other simulation on the machine.

C3/C4 shared layout set (notes/briefs/C3-C4.md Phase 1; all three flags off = the sets above, unchanged):
  python3 sim/gazebo/tools/detection_dataset.py --layout-seeds 2000-2003 --depth --close --out /data/xd/c3c4/tune
--layout-seeds A-B: one layout per seed (seeded_layout: every trash model and distractor model twice, buriable
trash half-buried as the scene generator does, ~30 % of the objects placed 0.55 m or closer to another one, no
bins), each rendered far (--views cameras at 1-6 m, as before) and, with --close, from the INSPECT pose in front
of every object (--close-views per object: base_link at a distance drawn from the row's recorded Nav2 arrivals,
approach_poses.py, facing the object within +-CLOSE_BEARING; the camera 0.327 m ahead of base_link).
--depth: the robot's rgbd_camera block (config/sensors.yaml: clip, depth range, RGB noise) instead of a plain
camera, frames taken from gz-transport in this process; depth/<stem>.npz holds `depth` (float32 m, aligned
with the RGB). Labels: far images as before (YOLO + manifest boxes); close images: manifest `target` (the
object's true pose: world bbox centre of the collision box, yaw, size, bury fraction, visible top, class) and
`boxes` (every object in view), the camera and base_link poses.
"""
import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'sim' / 'gazebo'))
import load_scene as ls  # noqa: E402

CAM_H, PITCH = 0.33, math.radians(20)   # config/robot_limits.yaml walking height + camera_joint z
CAM_FWD = 0.32715                        # camera_joint x in base_link (beach_robot.urdf.xacro)
CLOSE_BEARING = 0.15                     # rad: INSPECT turns to face the candidate within this (brief's yaw jitter)
PARTITION = 'detection_dataset'
# Held item against the camera at the CLASSIFY show pose (config/grasping.yaml, forward kinematics of
# the custom variant): TCP in base_link minus the camera position; the attach holds it ~4.5 cm under the TCP.
SHOW_DX, SHOW_DY, SHOW_DZ_TOP = 0.291, 0.008, -0.156
# objects.yaml model -> prompt phrase (config/perception.yaml yoloe.prompts) = the dataset class
PHRASE = {'pet_bottle_500': 'plastic bottle', 'can_330': 'aluminum can', 'food_tin': 'tin can',
          'glass_bottle_330': 'glass bottle', 'glass_jar': 'glass jar', 'poly_cup': 'plastic cup',
          'cigarette_pack': 'cigarette pack', 'food_container': 'food container', 'shell': 'seashell',
          'rock_small': 'rock', 'rock_medium': 'rock', 'seaweed': 'seaweed', 'driftwood': 'driftwood',
          'bin_recyclable': 'blue trash bin', 'bin_residual': 'grey trash bin'}


def layout(index, objects):
    """[(name, model, section, x, y, yaw)] for one layout, deterministic."""
    rng = np.random.default_rng(1000 + index)
    models = [(m, 'trash') for m in objects['trash']] * 2 + [(m, 'distractors') for m in objects['distractors']]
    if index % 2 == 0:
        models += [('bin_recyclable', 'bins'), ('bin_residual', 'bins')]
    placed = []
    for k, (model, section) in enumerate(models):
        clear = 1.0 if section == 'bins' else 0.5
        for _ in range(500):
            x, y = rng.uniform(-3.5, 3.5, 2)
            if all(math.hypot(x - px, y - py) >= max(clear, c) for _, _, _, px, py, _, c in placed):
                break
        placed.append((f'{model}_{k}', model, section, float(x), float(y), float(rng.uniform(-math.pi, math.pi)), clear))
    return [p[:6] for p in placed]


def views(index, objs, n):
    """n camera poses (x, y, yaw) at 1-6 m from a random object, looking at it."""
    rng = np.random.default_rng(2000 + index)
    out = []
    for _ in range(n):
        _, _, _, ox, oy, _ = objs[rng.integers(len(objs))]
        d, a = rng.uniform(1.0, 6.0), rng.uniform(-math.pi, math.pi)
        # the camera looks down 20 deg: aim so the object sits near the image centre at distance d
        out.append((ox - d * math.cos(a), oy - d * math.sin(a), a))
    return out


def closeup_scene(batch, objects, views_per_item, per_batch):
    """objs, cams, heights for one world: items in a line 3 m apart (out of each other's view)."""
    rng = np.random.default_rng(3000)
    shots = [(m, v, float(rng.uniform(-math.pi, math.pi)), rng.uniform(-0.015, 0.015, 2), float(rng.uniform(-0.01, 0.01)))
             for m in objects['trash'] for v in range(views_per_item)]
    objs, cams, z0, info = [], [], {}, []
    for k, (model, v, yaw, (jx, jy), jz) in enumerate(shots[batch * per_batch:(batch + 1) * per_batch]):
        y = 3.0 * k - 1.5 * per_batch
        name = f'{model}_v{v:02d}'
        h = ls.bbox(objects['trash'][model])[2]
        objs.append((name, model, 'trash', SHOW_DX + jx, y + SHOW_DY + jy, yaw))
        z0[name] = CAM_H + SHOW_DZ_TOP - h + jz
        cams.append((0.0, y, 0.0))
        info.append(v)
    return objs, cams, z0, info, len(shots)


def seeded_layout(seed, objects, pair_p=0.3, pair_max_m=0.55, half=3.5):
    """[dict(name, model, section, x, y, yaw, bury)] for one C3/C4 layout, deterministic from its seed.
    Every trash and distractor model twice; buriable trash half-buried with the scene generator's
    probability and fraction (sim/common/scene_params.yaml); with probability pair_p an object goes
    pair_max_m or closer to one already placed (the dedup_radius_m weak spot, roadmap C4), else >= 0.5 m
    from all; footprints never overlap."""
    rng = np.random.default_rng(seed)
    pl = yaml.safe_load(open(REPO / 'sim' / 'common' / 'scene_params.yaml'))['placement']
    models = [(m, 'trash') for m in objects['trash']] * 2 + [(m, 'distractors') for m in objects['distractors']] * 2
    order = rng.permutation(len(models))
    placed = []
    for k in order:
        model, section = models[k]
        spec = objects[section][model]
        r = spec['footprint_radius']
        bury = 0.0
        if section == 'trash' and spec['buriable'] and rng.random() < pl['half_buried_probability']:
            bury = float(rng.uniform(*pl['bury_fraction']))
        near = placed and rng.random() < pair_p
        for _ in range(1000):
            if near:
                o = placed[rng.integers(len(placed))]
                lo = r + o['r'] + 0.02
                if lo >= pair_max_m:
                    near = False
                    continue
                d, a = rng.uniform(lo, pair_max_m), rng.uniform(-math.pi, math.pi)
                x, y = o['x'] + d * math.cos(a), o['y'] + d * math.sin(a)
                ok = abs(x) <= half and abs(y) <= half and all(
                    math.hypot(x - q['x'], y - q['y']) >= r + q['r'] + 0.02 for q in placed)
            else:
                x, y = rng.uniform(-half, half, 2)
                ok = all(math.hypot(x - q['x'], y - q['y']) >= max(0.5, r + q['r'] + 0.02) for q in placed)
            if ok:
                break
        placed.append({'name': f'{model}_{len(placed)}', 'model': model, 'section': section, 'x': float(x),
                       'y': float(y), 'yaw': float(rng.uniform(-math.pi, math.pi)), 'bury': round(bury, 3), 'r': r})
    return placed


def close_views(seed, objs, n, arrivals):
    """n INSPECT camera poses per object: [(object name, camera (x, y, yaw), base (x, y, yaw))]. The base
    stands at a distance drawn from the recorded Nav2 arrivals (0.6-1.1 m), on a random side, facing the
    object within +-CLOSE_BEARING."""
    rng = np.random.default_rng([seed, 2])
    dists = [a['distance_m'] for a in arrivals if 0.6 <= a['distance_m'] <= 1.1]
    out = []
    for o in objs:
        for _ in range(n):
            d, phi, b = rng.choice(dists), rng.uniform(-math.pi, math.pi), rng.uniform(-CLOSE_BEARING, CLOSE_BEARING)
            bx, by = o['x'] - d * math.cos(phi), o['y'] - d * math.sin(phi)
            yaw = phi - b
            out.append((o['name'], (bx + CAM_FWD * math.cos(yaw), by + CAM_FWD * math.sin(yaw), yaw), (bx, by, yaw)))
    return out


def object_boxes(objs, cam, objects, prompts, K, w, h, keep_all=False):
    """Projected, filtered boxes of every object in a camera's view (the far rule: >= 40 % inside, >= 4 px,
    not mostly covered by a nearer one). keep_all: every object with any part in the image, unfiltered
    (what a candidate may legitimately sit on: far_eval's bare-sand test)."""
    boxes = []
    for o in objs:
        spec = objects[o['section']][o['model']]
        sx, sy, sz = ls.bbox(spec)
        visible = (sx, sy, sz * (1 - o['bury']))       # a half-buried item's box: the part above the sand
        b = project(corners(o['model'], visible, o['x'], o['y'], o['yaw']), cam, K, w, h, near_clip=True)
        if b is None or (not keep_all and (b[4] < 0.4 or b[2] - b[0] < 4 or b[3] - b[1] < 4)):
            continue
        u0, v0, u1, v1, _ = b
        boxes.append({'object': o['name'], 'model': o['model'], 'phrase': PHRASE[o['model']],
                      'group': prompts[PHRASE[o['model']]], 'box': [round(u0, 1), round(v0, 1), round(u1, 1), round(v1, 1)],
                      'distance_m': round(math.hypot(o['x'] - cam[0], o['y'] - cam[1]), 2), 'bury': o['bury']})
    return boxes if keep_all else drop_occluded(boxes)


def target_label(o, objects, cam, base):
    """The close view's target: true pose (world; bbox centre of the collision box on flat sand), size,
    visible top (a half-buried item's visual is sunk, its collision stays on the surface, load_scene)."""
    spec = objects[o['section']][o['model']]
    size = ls.bbox(spec)
    c, s = math.cos(base[2]), math.sin(base[2])
    dx, dy = o['x'] - base[0], o['y'] - base[1]
    rel_yaw = math.atan2(math.sin(o['yaw'] - base[2]), math.cos(o['yaw'] - base[2]))
    return {'object': o['name'], 'model': o['model'], 'section': o['section'],
            'class': 'trash' if o['section'] == 'trash' else 'distractor',
            'centre': [round(o['x'], 4), round(o['y'], 4), round(size[2] / 2, 4)], 'yaw': round(o['yaw'], 4),
            'size': size, 'bury': o['bury'], 'visible_top_z': round(size[2] * (1 - o['bury']), 4),
            'in_base': [round(c * dx + s * dy, 4), round(-s * dx + c * dy, 4), round(rel_yaw, 4)]}


def add_rgbd_sensor(link, topic, cam_cfg):
    """The robot's head camera block (sim_bridge_gazebo beach_robot_gazebo.urdf.xacro), at 1 Hz."""
    s = ls.sub(link, 'sensor', name='rgbd', type='rgbd_camera')
    ls.sub(s, 'always_on', '1')
    ls.sub(s, 'update_rate', '1')
    ls.sub(s, 'topic', topic)
    cam = ls.sub(s, 'camera')
    ls.sub(cam, 'horizontal_fov', ls.fmt(cam_cfg['horizontal_fov_rad']))
    img = ls.sub(cam, 'image')
    ls.sub(img, 'width', str(cam_cfg['width']))
    ls.sub(img, 'height', str(cam_cfg['height']))
    ls.sub(img, 'format', 'R8G8B8')
    clip = ls.sub(cam, 'clip')
    ls.sub(clip, 'near', ls.fmt(cam_cfg['clip_near_m']))
    ls.sub(clip, 'far', ls.fmt(cam_cfg['clip_far_m']))
    dclip = ls.sub(ls.sub(cam, 'depth_camera'), 'clip')
    ls.sub(dclip, 'near', ls.fmt(cam_cfg['depth_min_m']))
    ls.sub(dclip, 'far', ls.fmt(cam_cfg['depth_max_m']))
    noise = ls.sub(cam, 'noise')
    ls.sub(noise, 'type', 'gaussian')
    ls.sub(noise, 'mean', '0.0')
    ls.sub(noise, 'stddev', ls.fmt(cam_cfg['rgb_noise_stddev']))


def render_capture(world, topics, timeout, log, min_sim_s=3.0):
    """Run the world headless and take one RGB and one depth frame per rgbd camera (stamped >= min_sim_s,
    so every mesh and texture has loaded) from gz-transport. {topic: (rgb uint8 HxWx3, depth float32 HxW)}."""
    os.environ.update(GZ_PARTITION=PARTITION, GZ_IP='127.0.0.1')
    from gz.msgs10.image_pb2 import Image
    from gz.transport13 import Node
    gz = subprocess.Popen(['gz', 'sim', '-s', '-r', '--headless-rendering', str(world)], env=dict(os.environ),
                          stdout=open(log, 'w'), stderr=subprocess.STDOUT, start_new_session=True)
    got = {}

    def cb(key):
        def f(msg):
            if key in got or msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9 < min_sim_s:
                return
            if msg.pixel_format_type == 13:          # R_FLOAT32
                got[key] = np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.width).copy()
            else:
                got[key] = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3).copy()
        return f
    node = Node()
    for t in topics:
        node.subscribe(Image, f'/{t}/image', cb((t, 'rgb')))
        node.subscribe(Image, f'/{t}/depth_image', cb((t, 'depth')))
    t0 = time.time()
    try:
        while len(got) < 2 * len(topics) and time.time() - t0 < timeout:
            time.sleep(1.0)
    finally:
        for sig in (signal.SIGINT, signal.SIGKILL):
            try:
                os.killpg(gz.pid, sig)
            except ProcessLookupError:
                pass
            time.sleep(2)
    print(f'  {world.name}: {len(got)}/{2 * len(topics)} frames in {time.time() - t0:.0f} s', flush=True)
    return {t: (got[(t, 'rgb')], got[(t, 'depth')]) for t in topics if (t, 'rgb') in got and (t, 'depth') in got}


def seeded_set(a, out, objects, cam_cfg, prompts, K, w, h):
    """The C3/C4 shared layout set (module docstring)."""
    import cv2
    lo, hi = (int(v) for v in a.layout_seeds.split('-'))
    arrivals = json.loads(Path(a.arrivals).read_text())['arrivals'] if a.close else []
    (out / 'depth').mkdir(exist_ok=True)
    manifest = []
    for seed in range(lo, hi + 1):
        objs = seeded_layout(seed, objects)
        rng = np.random.default_rng([seed, 1])
        far = []
        for _ in range(a.views):
            o = objs[rng.integers(len(objs))]
            d, ang = rng.uniform(1.0, 6.0), rng.uniform(-math.pi, math.pi)
            far.append((o['x'] - d * math.cos(ang), o['y'] - d * math.sin(ang), ang))
        close = close_views(seed, objs, a.close_views, arrivals) if a.close else []
        cams = far + [c for _, c, _ in close]
        world = out / 'worlds' / f'layout_{seed}.sdf'
        sdf_objs = [(o['name'], o['model'], o['section'], o['x'], o['y'], o['yaw']) for o in objs]
        z0, vdz = {}, {}
        for o in objs:
            hgt = ls.bbox(objects[o['section']][o['model']])[2]
            vdz[o['name']] = -o['bury'] * hgt
        topics = build_world(world, sdf_objs, cams, objects, cam_cfg, out / 'frames', z0, rgbd=True, visual_dz=vdz)
        frames = render_capture(world, topics, a.seconds, out / 'worlds' / f'layout_{seed}.log')
        for k, cam in enumerate(cams):
            t = topics[k]
            if t not in frames:
                continue
            kind = 'far' if k < len(far) else 'close'
            stem = f'l{seed}_{kind}_{k:03d}'
            rgb, depth = frames[t]
            cv2.imwrite(str(out / 'images' / f'{stem}.png'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            np.savez_compressed(out / 'depth' / f'{stem}.npz', depth=depth)
            entry = {'image': f'images/{stem}.png', 'depth': f'depth/{stem}.npz', 'kind': kind, 'layout': seed,
                     'camera': [round(v, 4) for v in cam] + [CAM_H, round(PITCH, 4)],
                     'boxes': object_boxes(objs, cam, objects, prompts, K, w, h),
                     'boxes_all': object_boxes(objs, cam, objects, prompts, K, w, h, keep_all=True)}
            if kind == 'close':
                name, _, base = close[k - len(far)]
                o = next(q for q in objs if q['name'] == name)
                entry['base'] = [round(v, 4) for v in base]
                entry['target'] = target_label(o, objects, cam, base)
                tb = [b for b in entry['boxes'] if b['object'] == name]
                entry['target']['box'] = tb[0]['box'] if tb else None
            manifest.append(entry)
        (out / 'layouts').mkdir(exist_ok=True)
        (out / 'layouts' / f'layout_{seed}.json').write_text(json.dumps(objs, indent=1))
    write_labels(out, [m for m in manifest if m['kind'] == 'far'], list(prompts), w, h)
    return manifest


def corners(model, spec_bbox, x, y, yaw, z0=0.0):
    sx, sy, sz = spec_bbox
    c, s = math.cos(yaw), math.sin(yaw)
    pts = []
    for dx in (-sx / 2, sx / 2):
        for dy in (-sy / 2, sy / 2):
            for z in (z0, z0 + sz):
                pts.append((x + c * dx - s * dy, y + s * dx + c * dy, z))
    return np.array(pts)


def box_edges(pts, n=12):
    """Points along the 12 edges of a box given by its 8 corners (corners() order)."""
    t = np.linspace(0.0, 1.0, n)[:, None]
    out = [pts]
    for i in range(8):
        for bit in (1, 2, 4):
            j = i ^ bit
            if j > i:
                out.append(pts[i] + t * (pts[j] - pts[i]))
    return np.concatenate(out)


def project(pts, cam, K, w, h, near_clip=False):
    """World points -> pixel box (u0, v0, u1, v1, inside fraction) for a camera (x, y, yaw) at CAM_H.
    near_clip: a box reaching behind the camera keeps its part in front (corners() points are densified
    along the edges first); off = such a box is dropped (the older sets)."""
    if near_clip:
        pts = box_edges(pts)
    cx, cy, cyaw = cam
    c, s = math.cos(cyaw), math.sin(cyaw)
    d = pts - np.array([cx, cy, CAM_H])
    fwd = np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]], axis=1)   # body: x fwd y left z up
    cp, sp = math.cos(PITCH), math.sin(PITCH)
    xf = cp * fwd[:, 0] - sp * fwd[:, 2]                                                      # pitched down
    zf = sp * fwd[:, 0] + cp * fwd[:, 2]
    if near_clip:
        front = xf >= 0.1
        if front.sum() < 2:
            return None
        fwd, xf, zf = fwd[front], xf[front], zf[front]
    elif (xf < 0.1).any():
        return None
    fx, fy, ppx, ppy = K
    u = ppx - fx * fwd[:, 1] / xf
    v = ppy - fy * zf / xf
    u0, u1, v0, v1 = u.min(), u.max(), v.min(), v.max()
    area = max(u1 - u0, 1e-6) * max(v1 - v0, 1e-6)
    cu0, cu1, cv0, cv1 = max(u0, 0), min(u1, w - 1), max(v0, 0), min(v1, h - 1)
    if cu1 <= cu0 or cv1 <= cv0:
        return None
    return cu0, cv0, cu1, cv1, (cu1 - cu0) * (cv1 - cv0) / area


def drop_occluded(boxes, cover=0.6):
    """Boxes (dicts with 'box', 'distance_m') minus those mostly covered by a nearer one."""
    keep = []
    for b in boxes:
        u0, v0, u1, v1 = b['box']
        area = max(u1 - u0, 1e-6) * max(v1 - v0, 1e-6)
        hidden = False
        for o in boxes:
            if o is b or o['distance_m'] >= b['distance_m']:
                continue
            ix = max(0.0, min(u1, o['box'][2]) - max(u0, o['box'][0]))
            iy = max(0.0, min(v1, o['box'][3]) - max(v0, o['box'][1]))
            if ix * iy / area >= cover:
                hidden = True
                break
        if not hidden:
            keep.append(b)
    return keep


def write_labels(out, manifest, names, w, h):
    for item in manifest:
        stem = Path(item['image']).stem
        rows = []
        for b in item['boxes']:
            u0, v0, u1, v1 = b['box']
            # the box as a 4-point polygon: Ultralytics `val` of a -seg model wants segments; only box metrics are used
            x0, y0, x1, y1 = u0 / w, v0 / h, u1 / w, v1 / h
            rows.append(f"{names.index(b['phrase'])} {x0:.6f} {y0:.6f} {x1:.6f} {y0:.6f} {x1:.6f} {y1:.6f} {x0:.6f} {y1:.6f}")
        (out / 'labels' / f'{stem}.txt').write_text('\n'.join(rows) + ('\n' if rows else ''))


def build_world(path, objs, cams, objects, cam_cfg, frames, z0=None, plane=120, rgbd=False, visual_dz=None):
    sdf = ET.Element('sdf', version='1.9')
    world = ls.sub(sdf, 'world', name='detection_dataset')
    ls.plugin(world, 'gz-sim-scene-broadcaster-system', 'gz::sim::systems::SceneBroadcaster')
    ls.plugin(world, 'gz-sim-sensors-system', 'gz::sim::systems::Sensors', [('render_engine', 'ogre2')])
    scn = ls.sub(world, 'scene')
    ls.sub(scn, 'ambient', '0.6 0.6 0.6 1')
    ls.sub(scn, 'background', '0.62 0.80 0.95 1')
    ls.sub(scn, 'shadows', 'true')
    sun = ls.sub(world, 'light', type='directional', name='sun')
    ls.sub(sun, 'cast_shadows', 'true')
    ls.sub(sun, 'pose', '0 0 10 0 0 0')
    ls.sub(sun, 'diffuse', '0.9 0.88 0.82 1')
    ls.sub(sun, 'specular', '0.2 0.2 0.2 1')
    ls.sub(sun, 'direction', '-0.4 0.3 -0.85')
    g = ls.sub(world, 'model', name='sand')
    ls.sub(g, 'static', 'true')
    v = ls.sub(ls.sub(g, 'link', name='link'), 'visual', name='visual')
    ls.sub(ls.sub(ls.sub(v, 'geometry'), 'plane'), 'size', f'{plane} {plane}')
    mat = ls.material(v, [1, 1, 1, 1])
    ls.sub(ls.sub(ls.sub(mat, 'pbr'), 'metal'), 'albedo_map', (ls.COMMON / 'textures' / 'sand_albedo.png').as_uri())
    for name, model, section, x, y, yaw in objs:
        ls.object_model(world, name, objects[section][model], (x, y, yaw), (z0 or {}).get(name, 0.0), 1, static=True,
                        visual_dz=(visual_dz or {}).get(name, 0.0))
    topics = []
    for k, (x, y, yaw) in enumerate(cams):
        m = ls.sub(world, 'model', name=f'cam_{k:03d}')
        ls.sub(m, 'static', 'true')
        ls.sub(m, 'pose', ls.fmt(x, y, CAM_H, 0.0, PITCH, yaw))
        topic = f'dataset/cam_{k:03d}'
        topics.append(topic)
        if rgbd:
            add_rgbd_sensor(ls.sub(m, 'link', name='link'), topic, cam_cfg)
            continue
        s = ls.sub(ls.sub(m, 'link', name='link'), 'sensor', name='rgb', type='camera')
        ls.sub(s, 'topic', topic)
        ls.sub(s, 'update_rate', '1')
        ls.sub(s, 'always_on', '1')
        cam = ls.sub(s, 'camera')
        ls.sub(cam, 'horizontal_fov', ls.fmt(cam_cfg['horizontal_fov_rad']))
        img = ls.sub(cam, 'image')
        ls.sub(img, 'width', str(cam_cfg['width']))
        ls.sub(img, 'height', str(cam_cfg['height']))
        clip = ls.sub(cam, 'clip')
        ls.sub(clip, 'near', '0.05')
        ls.sub(clip, 'far', '50')
        ls.sub(ls.sub(cam, 'save', enabled='true'), 'path', str(frames / f'cam_{k:03d}'))
    ET.indent(sdf)
    path.write_text(ET.tostring(sdf, encoding='unicode'))
    return topics


def render(world, topics, seconds, log):
    env = dict(os.environ, GZ_PARTITION='detection_dataset', GZ_IP='127.0.0.1')
    gz = subprocess.Popen(['gz', 'sim', '-s', '-r', '--headless-rendering', str(world)], env=env,
                          stdout=open(log, 'w'), stderr=subprocess.STDOUT, start_new_session=True)
    time.sleep(3)
    subs = [subprocess.Popen(['gz', 'topic', '-e', '-t', '/' + t], env=env, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True) for t in topics]
    try:
        time.sleep(seconds)
    finally:
        for sig in (signal.SIGINT, signal.SIGKILL):
            for p in subs + [gz]:
                try:
                    os.killpg(p.pid, sig)
                except ProcessLookupError:
                    pass
            time.sleep(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(REPO / 'results' / 'b6' / 'dataset'))
    ap.add_argument('--layouts', type=int, default=8)
    ap.add_argument('--views', type=int, default=40)
    ap.add_argument('--seconds', type=float, default=25.0, help='render time per layout (wall)')
    ap.add_argument('--relabel', action='store_true', help='only re-filter the labels of an existing dataset')
    ap.add_argument('--closeup', action='store_true', help='the CLASSIFY show-pose set (C3 close-up, C4 crops)')
    ap.add_argument('--closeup-views', type=int, default=12)
    ap.add_argument('--closeup-batch', type=int, default=48, help='cameras per rendered world')
    ap.add_argument('--layout-seeds', help='A-B: the C3/C4 shared layout set, one layout per seed')
    ap.add_argument('--depth', action='store_true', help='rgbd camera, aligned depth (needs --layout-seeds)')
    ap.add_argument('--close', action='store_true', help='INSPECT views of every object (needs --layout-seeds)')
    ap.add_argument('--close-views', type=int, default=2)
    ap.add_argument('--arrivals', default=str(REPO / 'sim' / 'gazebo' / 'tools' / 'data' / 'approach_poses_b6_moveit.json'))
    a = ap.parse_args()
    if (a.depth or a.close) and not a.layout_seeds:
        ap.error('--depth and --close need --layout-seeds')
    if a.layout_seeds and not a.depth:
        ap.error('--layout-seeds renders with --depth only')
    out = Path(a.out if not (a.closeup and a.out == ap.get_default('out')) else REPO / 'results' / 'b6' / 'closeup')
    if a.relabel:
        cam_cfg = yaml.safe_load(open(REPO / 'config' / 'sensors.yaml'))['camera']
        names = list(yaml.safe_load(open(REPO / 'config' / 'perception.yaml'))['perception']['yoloe']['prompts'])
        manifest = json.loads((out / 'manifest.json').read_text())
        before = sum(len(m['boxes']) for m in manifest)
        for m in manifest:
            m['boxes'] = drop_occluded(m['boxes'])
        write_labels(out, manifest, names, cam_cfg['width'], cam_cfg['height'])
        (out / 'manifest.json').write_text(json.dumps(manifest, indent=1))
        print(f'relabelled: {before} -> {sum(len(m["boxes"]) for m in manifest)} boxes')
        return
    shutil.rmtree(out, ignore_errors=True)
    for d in ('images', 'labels', 'frames', 'worlds'):
        (out / d).mkdir(parents=True)
    objects = yaml.safe_load(open(REPO / 'sim' / 'common' / 'objects.yaml'))
    cam_cfg = yaml.safe_load(open(REPO / 'config' / 'sensors.yaml'))['camera']
    prompts = yaml.safe_load(open(REPO / 'config' / 'perception.yaml'))['perception']['yoloe']['prompts']
    names = list(prompts)
    w, h = cam_cfg['width'], cam_cfg['height']
    f = w / (2 * math.tan(cam_cfg['horizontal_fov_rad'] / 2))
    K = (f, f, (w - 1) / 2, (h - 1) / 2)
    manifest = []
    if a.layout_seeds:
        manifest = seeded_set(a, out, objects, cam_cfg, prompts, K, w, h)
        (out / 'data.yaml').write_text(yaml.safe_dump({'path': str(out), 'train': 'images', 'val': 'images',
                                                       'names': dict(enumerate(names))}, sort_keys=False))
        (out / 'manifest.json').write_text(json.dumps(manifest, indent=1))
        print(f"{len(manifest)} images ({sum(m['kind'] == 'close' for m in manifest)} close) -> {out}")
        return
    if a.closeup:
        batch = total = 0
        while batch == 0 or batch * a.closeup_batch < total:
            objs, cams, z0, info, total = closeup_scene(batch, objects, a.closeup_views, a.closeup_batch)
            frames = out / 'frames' / f'batch_{batch}'
            world = out / 'worlds' / f'batch_{batch}.sdf'
            topics = build_world(world, objs, cams, objects, cam_cfg, frames, z0, plane=a.closeup_batch * 3 + 40)
            render(world, topics, a.seconds, out / 'worlds' / f'batch_{batch}.log')
            for k, ((name, model, section, x, y, yaw), cam, v) in enumerate(zip(objs, cams, info)):
                shots = sorted((frames / f'cam_{k:03d}').glob('*.png'))
                if not shots:
                    continue
                stem = name
                shutil.copy(shots[-1], out / 'images' / f'{stem}.png')
                b = project(corners(model, ls.bbox(objects[section][model]), x, y, yaw, z0[name]), cam, K, w, h)
                if b is None:
                    continue
                boxes = [{'object': name, 'model': model, 'phrase': PHRASE[model], 'group': 'trash',
                          'box': [round(c, 1) for c in b[:4]], 'distance_m': round(math.hypot(x, y - cam[1]), 2)}]
                manifest.append({'image': f'images/{stem}.png', 'model': model, 'view': v,
                                 'material': objects[section][model]['material'], 'boxes': boxes})
            shutil.rmtree(frames, ignore_errors=True)
            batch += 1
    for li in range(0 if a.closeup else a.layouts):
        objs = layout(li, objects)
        cams = views(li, objs, a.views)
        frames = out / 'frames' / f'layout_{li}'
        topics = build_world(out / 'worlds' / f'layout_{li}.sdf', objs, cams, objects, cam_cfg, frames)
        render(out / 'worlds' / f'layout_{li}.sdf', topics, a.seconds, out / 'worlds' / f'layout_{li}.log')
        for k, cam in enumerate(cams):
            shots = sorted((frames / f'cam_{k:03d}').glob('*.png'))
            if not shots:
                continue
            stem = f'l{li}_c{k:03d}'
            shutil.copy(shots[-1], out / 'images' / f'{stem}.png')
            boxes = []
            for name, model, section, x, y, yaw in objs:
                b = project(corners(model, ls.bbox(objects[section][model]), x, y, yaw), cam, K, w, h)
                if b is None or b[4] < 0.4 or b[2] - b[0] < 4 or b[3] - b[1] < 4:
                    continue
                u0, v0, u1, v1, _ = b
                boxes.append({'object': name, 'model': model, 'phrase': PHRASE[model], 'group': prompts[PHRASE[model]],
                              'box': [round(u0, 1), round(v0, 1), round(u1, 1), round(v1, 1)],
                              'distance_m': round(math.hypot(x - cam[0], y - cam[1]), 2)})
            manifest.append({'image': f'images/{stem}.png', 'layout': li, 'camera': [round(v, 3) for v in cam],
                             'boxes': drop_occluded(boxes)})
        shutil.rmtree(frames, ignore_errors=True)
    write_labels(out, manifest, names, w, h)
    (out / 'data.yaml').write_text(yaml.safe_dump({'path': str(out), 'train': 'images', 'val': 'images',
                                                   'names': dict(enumerate(names))}, sort_keys=False))
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    n_boxes = sum(len(m['boxes']) for m in manifest)
    print(f'{len(manifest)} images, {n_boxes} boxes -> {out}')


if __name__ == '__main__':
    main()
