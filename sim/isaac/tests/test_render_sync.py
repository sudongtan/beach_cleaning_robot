"""render_sync.author_world_pose: the USD pose the renderer reads equals the pose physics was given."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import load_scene  # noqa: E402
import render_sync  # noqa: E402


def stage_with_item(parent_pose=None):
    stage = Usd.Stage.CreateInMemory()
    parent = UsdGeom.Xform.Define(stage, '/World/Pick')
    if parent_pose:
        load_scene.set_pose(parent, parent_pose[0], load_scene.yaw_quat(parent_pose[1]))
    item = UsdGeom.Xform.Define(stage, '/World/Pick/pet_bottle')
    load_scene.set_pose(item, (1.0, 2.0, 0.05), load_scene.yaw_quat(0.3))
    return stage


def quat_close(a, b, tol=1e-6):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return min(np.abs(a - b).max(), np.abs(a + b).max()) < tol


@pytest.mark.parametrize('parent_pose', [None, ((0.5, -1.0, 0.2), 1.1)])
def test_world_pose_round_trip(parent_pose):
    stage = stage_with_item(parent_pose)
    xyz = (3.2, -0.7, 0.61)
    half = math.radians(40) / 2
    # a tilted quaternion (x and z rotation), as a held item has
    q = Gf.Quatd(math.cos(half), Gf.Vec3d(math.sin(half), 0, 0)) * Gf.Quatd(0.9, Gf.Vec3d(0, 0, 0.4359))
    q = q.GetNormalized()
    wxyz = (q.GetReal(), *q.GetImaginary())
    render_sync.author_world_pose(stage, '/World/Pick/pet_bottle', xyz, wxyz)
    got_xyz, got_wxyz = render_sync.world_pose(stage, '/World/Pick/pet_bottle')
    assert np.allclose(got_xyz, xyz, atol=1e-9)
    assert quat_close(got_wxyz, wxyz)


def test_keeps_op_order_and_count():
    stage = stage_with_item()
    path = '/World/Pick/pet_bottle'
    before = [op.GetOpName() for op in UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps()]
    render_sync.author_world_pose(stage, path, (0, 0, 1), (1, 0, 0, 0))
    after = [op.GetOpName() for op in UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps()]
    assert before == after == ['xformOp:translate', 'xformOp:orient']


def test_scale_op_kept():
    stage = Usd.Stage.CreateInMemory()
    item = UsdGeom.Xform.Define(stage, '/World/item')
    load_scene.set_pose(item, (0, 0, 0), load_scene.yaw_quat(0.0), scale=(2, 2, 2))
    render_sync.author_world_pose(stage, '/World/item', (1, 1, 1), (1, 0, 0, 0))
    xyz, _ = render_sync.world_pose(stage, '/World/item')
    assert np.allclose(xyz, (1, 1, 1))
    scale = [op for op in item.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeScale][0]
    assert tuple(scale.Get()) == (2, 2, 2)


def test_missing_ops_raise():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, '/World/bare')
    with pytest.raises(ValueError):
        render_sync.author_world_pose(stage, '/World/bare', (0, 0, 0), (1, 0, 0, 0))
    with pytest.raises(KeyError):
        render_sync.author_world_pose(stage, '/World/none', (0, 0, 0), (1, 0, 0, 0))


def test_modes_in_robot_yaml():
    import yaml
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / 'robot.yaml').read_text())
    assert cfg['capture']['render_sync'] in render_sync.MODES
