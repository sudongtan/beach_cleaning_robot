#!/usr/bin/env python3
"""The D1 run stage: one seed's scene + the robot, ready for the bridge (pure pxr; Mac-tested).

    python sim/isaac/d1_stage.py --seed 3 --robot ROBOT.usd --manifest M.yaml --out OUT.usda [--mode chain|drive]

- scene: sim/isaac/load_scene.py for the seed (same poses as the Gazebo world of that seed, D0a)
- robot: the imported USD (import_robot.py) at the MANIFEST's spawn pose, as Gazebo spawns it (it lies
  down until the stand-up), physics variant selected, physics rate = bridge.yaml physics_hz (compose.py)
- drives (bridge_stage.chain_drives): zero gains on every joint isaac_pd_chain drives; mode `drive`
  (fallback, decisions 2026-11-23) keeps D0's position drives on the arm and fingers
- the person stand-in (bridge_stage.add_person) if the scene has one
Writes OUT.usda and OUT.usda.json (robot prim, articulation root, object prims, joints, mode) for isaac_app.py.
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import kit_pxr  # noqa: E402

kit_pxr.ensure_pxr()
from pxr import Usd, UsdPhysics  # noqa: E402

import bridge_stage  # noqa: E402
import compose  # noqa: E402
import load_scene  # noqa: E402
import robot_model  # noqa: E402

sys.path.insert(0, str(REPO / 'packages' / 'sim_bridge_isaac'))
from sim_bridge_isaac import controllers_config as cc  # noqa: E402

BRIDGE_YAML = REPO / 'packages' / 'sim_bridge_isaac' / 'config' / 'bridge.yaml'


def joint_model(urdf):
    """{joint: {effort, damping, friction}} from the URDF: Gazebo's joint model for the chain (D1-2)."""
    return {n: {k: j.get(k) for k in ('effort', 'damping', 'friction')} for n, j in urdf.joints.items()
            if j['type'] in ('revolute', 'prismatic', 'continuous')}


def controller_config(bridge, variant='custom', urdf=None):
    load = lambda p: yaml.safe_load(Path(p).read_text())  # noqa: E731
    model = None
    if bridge['controllers'].get('gazebo_joint_model'):
        if urdf is None:
            rc = robot_model.load_robot_cfg()
            urdf = robot_model.Urdf(robot_model.laptop_dir(rc) / rc['urdf_import']['urdf'])
        model = joint_model(urdf)
    return cc.build(load(REPO / 'packages' / 'sim_bridge_gazebo' / 'config' / 'gazebo_controllers.yaml'),
                    load(REPO / 'packages' / 'beach_description' / 'config' / 'arm_controllers.yaml'),
                    load(REPO / 'packages' / 'beach_description' / 'config' / 'arm_gains.yaml'),
                    bridge, variant=variant, joint_model=model)


def find_root(stage, robot_prim):
    for p in Usd.PrimRange(stage.GetPrimAtPath(robot_prim)):
        if p.HasAPI(UsdPhysics.ArticulationRootAPI):
            return str(p.GetPath())
    return None


def build(seed, robot_usd, manifest_path, out, bridge=None, mode=None, urdf=None, robot_cfg=None):
    bridge = bridge or yaml.safe_load(BRIDGE_YAML.read_text())
    mode = mode or bridge['controllers']['mode']
    bridge = dict(bridge, controllers=dict(bridge['controllers'], mode=mode))
    robot_cfg = robot_cfg or robot_model.load_robot_cfg()
    urdf = urdf or robot_model.Urdf(robot_model.laptop_dir(robot_cfg) / robot_cfg['urdf_import']['urdf'])
    manifest = yaml.safe_load(Path(manifest_path).read_text())
    if int(manifest['seed']) != int(seed):
        raise ValueError(f'manifest is for seed {manifest["seed"]}, not {seed}')
    out = Path(out)
    scene_usda = out.parent / f'scene_{seed}.usda'
    load_scene.write_scene(int(seed), scene_usda)
    sp = manifest['spawn']
    compose.compose(scene_usda, robot_usd, out, (sp['x'], sp['y'], sp['z'], sp['yaw']), bridge['physics_hz'])

    stage = Usd.Stage.Open(str(out))
    compose.set_physics_backend(stage, bridge.get('physics', {}).get('gpu_dynamics', True))
    ctrl = controller_config(bridge, manifest.get('variant', 'custom'), urdf)
    chained = ctrl[bridge['controllers']['chain_name']]['ros__parameters']['joints']
    drives = bridge_stage.chain_drives(stage, urdf, chained)
    arm_drives = []
    if mode == 'drive':
        import check_robot_usd
        import walk
        laptop = robot_model.laptop_dir(robot_cfg)
        with open(laptop / robot_cfg['policy']['config']) as f:
            pcfg = yaml.safe_load(f)
        gains = robot_model.drive_gains(robot_cfg, pcfg, robot_cfg['variant'])
        tg = check_robot_usd.stand_targets(robot_cfg, walk.load_controller()['stand_pos'])
        arm = [j for j in urdf.movable() if j not in chained]
        arm_gains = {j: gains[j] for j in arm}
        sub = type('U', (), {'movable': lambda self: arm, 'joints': urdf.joints})()
        arm_drives = check_robot_usd.apply_drives(stage, sub, arm_gains, tg, None, [])
    person = None
    if manifest.get('person'):
        p = bridge['person']
        bridge_stage.add_person(stage, p['prim'], p['radius_m'], p['height_m'])
        person = p['prim']
    stage.GetRootLayer().Save()

    meta = {'seed': int(seed), 'manifest': str(Path(manifest_path).resolve()), 'robot_usd': str(robot_usd),
            'scene_usda': str(scene_usda), 'robot_prim': compose.ROBOT_PRIM,
            'articulation_root': find_root(stage, compose.ROBOT_PRIM), 'mode': mode,
            'chained_joints': chained, 'drives': drives, 'arm_position_drives': arm_drives,
            'objects': bridge_stage.object_prims(stage), 'person_prim': person,
            'spawn': [sp['x'], sp['y'], sp['z'], sp['yaw']], 'physics_hz': bridge['physics_hz']}
    missing = sorted(set(o['id'] for o in manifest['objects']) - set(meta['objects']))
    if missing:
        raise ValueError(f'objects in the manifest but not in the stage: {missing}')
    Path(str(out) + '.json').write_text(json.dumps(meta, indent=2))
    return out, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--seed', required=True, type=int)
    ap.add_argument('--robot', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--mode', choices=['chain', 'drive'], default=None)
    a = ap.parse_args()
    out, meta = build(a.seed, a.robot, a.manifest, a.out, mode=a.mode)
    print(out, meta['articulation_root'], f"{len(meta['objects'])} objects, mode {meta['mode']}")
    kit_pxr.close(0)


if __name__ == '__main__':
    main()
