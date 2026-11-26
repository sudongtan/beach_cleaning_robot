"""bridge_stage: zero-gain drives (= Isaac's effort interface), the person stand-in, object prims."""

import sys
from pathlib import Path

import pytest
import yaml
from pxr import Usd, UsdGeom, UsdPhysics

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import bridge_stage as bs  # noqa: E402
import load_scene  # noqa: E402
import robot_model  # noqa: E402


@pytest.fixture(scope='module')
def urdf():
    p = robot_model.laptop_dir() / robot_model.load_robot_cfg()['urdf_import']['urdf']
    if not p.is_file():
        pytest.skip('needs ~/d0_from_laptop')
    return robot_model.Urdf(p)


def joint_stage(urdf):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, '/Robot')
    for n in urdf.movable():
        kind = UsdPhysics.PrismaticJoint if urdf.joints[n]['type'] == 'prismatic' else UsdPhysics.RevoluteJoint
        kind.Define(stage, f'/Robot/Physics/{n}')
    return stage


def test_chain_drives_effort_mode(urdf):
    stage = joint_stage(urdf)
    joints = list(urdf.movable())
    kinds = bs.chain_drives(stage, urdf, joints)
    assert set(kinds) == set(joints)
    for n in joints:
        p = stage.GetPrimAtPath(f'/Robot/Physics/{n}')
        kind = kinds[n]
        assert kind == ('linear' if urdf.joints[n]['type'] == 'prismatic' else 'angular')
        d = UsdPhysics.DriveAPI(p, kind)
        assert d.GetStiffnessAttr().Get() == 0.0 and d.GetDampingAttr().Get() == 0.0   # -> effort (Isaac 6.2)
        assert d.GetTypeAttr().Get() == 'force'
        assert d.GetMaxForceAttr().Get() == pytest.approx(urdf.joints[n]['effort'])


@pytest.mark.parametrize('mode', ['chain', 'drive'])
def test_chain_drives_cover_the_chain_controller(urdf, mode):
    """Every joint isaac_pd_chain claims <joint>/effort for has a drive (else Isaac exports no command). chain: all 20
    joints; drive (the default since the 2026-11-25 P3 probe): the 12 leg joints, the arm on USD position drives."""
    sys.path.insert(0, str(REPO / 'packages' / 'sim_bridge_isaac'))
    from sim_bridge_isaac import controllers_config as cc
    load = lambda p: yaml.safe_load(Path(p).read_text())  # noqa: E731
    bridge = load(REPO / 'packages' / 'sim_bridge_isaac' / 'config' / 'bridge.yaml')
    bridge['controllers']['mode'] = mode
    out = cc.build(load(REPO / 'packages' / 'sim_bridge_gazebo' / 'config' / 'gazebo_controllers.yaml'),
                   load(REPO / 'packages' / 'beach_description' / 'config' / 'arm_controllers.yaml'),
                   load(REPO / 'packages' / 'beach_description' / 'config' / 'arm_gains.yaml'), bridge)
    chained = out[bridge['controllers']['chain_name']]['ros__parameters']['joints']
    legs = [j for j in urdf.movable() if not j.startswith('arm_')]
    assert sorted(chained) == sorted(urdf.movable() if mode == 'chain' else legs)
    assert len(legs) == 12
    stage = joint_stage(urdf)
    bs.chain_drives(stage, urdf, chained)


def test_missing_joint_raises(urdf):
    stage = joint_stage(urdf)
    with pytest.raises(KeyError):
        bs.chain_drives(stage, urdf, ['no_such_joint'])


def test_person_visual_only():
    stage = Usd.Stage.CreateInMemory()
    bs.add_person(stage, '/World/People/person', 0.25, 1.75)
    assert not bs.has_collision(stage, '/World/People/person')
    assert not bs.rigid(stage, '/World/People/person')
    cap = UsdGeom.Capsule(stage.GetPrimAtPath('/World/People/person/body'))
    rng = cap.ComputeLocalBound(Usd.TimeCode.Default(), UsdGeom.Tokens.default_).ComputeAlignedRange()
    assert rng.GetMin()[2] == pytest.approx(0.0, abs=1e-6)      # base on the ground at the prim origin
    assert rng.GetMax()[2] == pytest.approx(1.75, abs=1e-6)
    ops = [o.GetOpName() for o in UsdGeom.Xformable(stage.GetPrimAtPath('/World/People/person')).GetOrderedXformOps()]
    assert ops == ['xformOp:translate', 'xformOp:orient']      # what render_sync.author_world_pose writes


def test_object_prims_match_manifest(tmp_path):
    seed = 3
    manifest = REPO / 'sim' / 'gazebo' / 'worlds' / 'generated' / f'scene_{seed}.manifest.yaml'
    if not manifest.is_file():
        pytest.skip('generate the manifest: python sim/gazebo/load_scene.py --seed 3')
    path, _ = load_scene.write_scene(seed, tmp_path / f'scene_{seed}.usda')
    stage = Usd.Stage.Open(str(path))
    prims = bs.object_prims(stage)
    m = yaml.safe_load(manifest.read_text())
    assert sorted(prims) == sorted(o['id'] for o in m['objects'])
    for oid in m['attach_items']:                               # every attachable item is a rigid body
        assert bs.rigid(stage, prims[oid]), oid
        assert bs.has_collision(stage, prims[oid]), oid
