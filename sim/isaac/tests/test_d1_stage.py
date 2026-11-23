"""d1_stage.build: scene + robot at the manifest's spawn, zero-gain drives on every chained joint, the
person stand-in, metadata for the app. The robot is a stand-in asset with the URDF's joint names."""

import json
import math
import sys
from pathlib import Path

import pytest
import yaml
from pxr import Gf, Usd, UsdGeom, UsdPhysics

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import d1_stage  # noqa: E402
import robot_model  # noqa: E402

MANIFEST = REPO / 'sim' / 'gazebo' / 'worlds' / 'generated' / 'scene_3.manifest.yaml'


@pytest.fixture(scope='module')
def urdf():
    p = robot_model.laptop_dir() / robot_model.load_robot_cfg()['urdf_import']['urdf']
    if not p.is_file():
        pytest.skip('needs ~/d0_from_laptop')
    return robot_model.Urdf(p)


def standin_robot(path, urdf):
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, '/beach_robot')
    stage.SetDefaultPrim(root.GetPrim())
    base = UsdGeom.Xform.Define(stage, '/beach_robot/Geometry/base_link')
    UsdPhysics.RigidBodyAPI.Apply(base.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(base.GetPrim())
    for n in urdf.movable():
        kind = UsdPhysics.PrismaticJoint if urdf.joints[n]['type'] == 'prismatic' else UsdPhysics.RevoluteJoint
        kind.Define(stage, f'/beach_robot/Physics/{n}')
    stage.GetRootLayer().Save()
    return path


@pytest.mark.parametrize('mode', ['chain', 'drive'])
def test_build(tmp_path, urdf, mode):
    if not MANIFEST.is_file():
        pytest.skip('python sim/gazebo/load_scene.py --seed 3')
    if mode == 'drive' and not (robot_model.laptop_dir() / 'policy').is_dir():
        pytest.skip('needs the policy config')
    robot = standin_robot(tmp_path / 'robot.usda', urdf)
    out, meta = d1_stage.build(3, robot, MANIFEST, tmp_path / 'run' / 'd1_3.usda', mode=mode, urdf=urdf)
    m = yaml.safe_load(MANIFEST.read_text())
    stage = Usd.Stage.Open(str(out))
    # robot at the manifest spawn (Gazebo's), articulation root found
    xf = UsdGeom.Xformable(stage.GetPrimAtPath(meta['robot_prim'])).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    sp = m['spawn']
    assert tuple(xf.ExtractTranslation()) == pytest.approx((sp['x'], sp['y'], sp['z']))
    fwd = xf.TransformDir(Gf.Vec3d(1, 0, 0))
    assert math.atan2(fwd[1], fwd[0]) == pytest.approx(sp['yaw'], abs=1e-6)
    assert meta['articulation_root'] == '/World/Robot/Geometry/base_link'
    # physics rate = bridge.yaml
    ps = stage.GetPrimAtPath('/World/PhysicsScene')
    assert ps.GetAttribute('physxScene:timeStepsPerSecond').Get() == meta['physics_hz'] == 1000
    # D1-2: CPU dynamics + MBP (GPU dynamics cost ~12 ms per step on this small scene: physics_bench.py)
    assert ps.GetAttribute('physxScene:enableGPUDynamics').Get() is False
    assert ps.GetAttribute('physxScene:broadphaseType').Get() == 'MBP'
    # drives: zero gains on every chained joint; mode drive: arm + fingers keep position gains
    for n in meta['chained_joints']:
        p = stage.GetPrimAtPath(f'/World/Robot/Physics/{n}')
        d = UsdPhysics.DriveAPI(p, meta['drives'][n])
        assert (d.GetStiffnessAttr().Get(), d.GetDampingAttr().Get()) == (0.0, 0.0), n
    legs = robot_model.load_robot_cfg()['robot']['leg_joints']
    if mode == 'chain':
        assert sorted(meta['chained_joints']) == sorted(urdf.movable())
    else:
        assert sorted(meta['chained_joints']) == sorted(legs)
        assert sorted(meta['arm_position_drives']) == sorted(set(urdf.movable()) - set(legs))
        for n in meta['arm_position_drives']:
            d = UsdPhysics.DriveAPI(stage.GetPrimAtPath(f'/World/Robot/Physics/{n}'),
                                    'linear' if urdf.joints[n]['type'] == 'prismatic' else 'angular')
            assert d.GetStiffnessAttr().Get() > 0, n
    # objects and person
    assert sorted(meta['objects']) == sorted(o['id'] for o in m['objects'])
    assert (meta['person_prim'] is not None) == bool(m['person'])
    saved = json.loads(Path(str(out) + '.json').read_text())
    assert saved['mode'] == mode and saved['seed'] == 3


def test_wrong_seed(tmp_path, urdf):
    if not MANIFEST.is_file():
        pytest.skip('no manifest')
    with pytest.raises(ValueError):
        d1_stage.build(4, standin_robot(tmp_path / 'r.usda', urdf), MANIFEST, tmp_path / 'x.usda', urdf=urdf)


@pytest.mark.skipif(not (Path.home() / 'd0_from_laptop').exists(), reason='needs the laptop URDF')
def test_controller_config_has_urdf_joint_model():
    """d1_stage.controller_config fills the chain's joint model from the robot URDF (D1-2)."""
    bridge = yaml.safe_load(d1_stage.BRIDGE_YAML.read_text())
    p = d1_stage.controller_config(bridge)[bridge['controllers']['chain_name']]['ros__parameters']
    i = p['joints'].index('RR_calf_joint')
    assert (p['effort_limits'][i], p['damping'][i], p['friction'][i]) == (35.55, 0.1, 0.2)
