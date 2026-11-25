"""isaac_world.IsaacWorld with fake Isaac objects: odometry composition, item poses, attach / detach
(kinematic follow, colliders off and back on), the person stand-in, the IMU read."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from pxr import Usd, UsdGeom, UsdPhysics

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import bridge_stage  # noqa: E402
import isaac_world  # noqa: E402
import load_scene  # noqa: E402
import render_sync  # noqa: E402


class FakeRigid:
    def __init__(self, xyz=(0, 0, 0), wxyz=(1, 0, 0, 0)):
        self.p, self.q = np.asarray(xyz, float), np.asarray(wxyz, float)
        self.lin, self.ang = np.zeros(3), np.zeros(3)
        self.velocity_writes = 0

    def get_world_poses(self):
        return self.p[None, :], self.q[None, :]

    def get_velocities(self):
        return self.lin[None, :], self.ang[None, :]

    def set_world_poses(self, p, q):
        self.p, self.q = np.asarray(p, float)[0], np.asarray(q, float)[0]

    def set_velocities(self, lin, ang):
        self.velocity_writes += 1
        self.lin, self.ang = np.asarray(lin, float)[0], np.asarray(ang, float)[0]


class FakeImu:
    def get_data(self, read_gravity=True):
        return {'orientation': np.array([1.0, 0, 0, 0]), 'angular_velocity': np.array([0, 0, 0.1]),
                'linear_acceleration': np.array([0, 0, 9.81 if read_gravity else 0.0])}


def make_world(render_sync_on=False):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, '/World/Trash')
    item = UsdGeom.Xform.Define(stage, '/World/Trash/trash_00')
    load_scene.set_pose(item, (1.0, 0.0, 0.05), load_scene.yaw_quat(0.0))
    UsdPhysics.RigidBodyAPI.Apply(item.GetPrim())
    col = UsdGeom.Cube.Define(stage, '/World/Trash/trash_00/collision_0')
    UsdPhysics.CollisionAPI.Apply(col.GetPrim())
    UsdGeom.Xform.Define(stage, '/World/Distractors')
    rock = UsdGeom.Xform.Define(stage, '/World/Distractors/rock_0')
    load_scene.set_pose(rock, (3.0, 4.0, 0.0), load_scene.yaw_quat(0.5))
    bridge_stage.add_person(stage, '/World/People/person', 0.25, 1.75)
    rigids = {'/body': FakeRigid((0, 0, 0.3)), '/grip': FakeRigid((1.0, 0.0, 0.10)),
              '/World/Trash/trash_00': FakeRigid((1.0, 0.0, 0.05))}
    off = np.eye(4)
    off[2, 3] = -0.05                      # base_link 5 cm below the trunk
    w = isaac_world.IsaacWorld(
        stage, rigids.__getitem__, FakeImu(), '/body', '/grip', {'trash_00': '/World/Trash/trash_00'},
        {'rock_0': '/World/Distractors/rock_0'}, {'trash_00': [0.06, 0.06, 0.2]}, off, np.eye(4), np.eye(4),
        'arm_gripper_bar_link', person_prim='/World/People/person', render_sync=render_sync_on,
        logger=lambda *_: None)
    return w, stage, rigids


def test_base_odometry():
    w, _, r = make_world()
    r['/body'].lin = np.array([0.4, 0.0, 0.0])
    xyz, q, v, ang = w.base_odometry()
    assert xyz == pytest.approx((0, 0, 0.25))
    assert v == pytest.approx((0.4, 0, 0))


def test_item_poses_dynamic_and_static():
    w, _, _ = make_world()
    poses = w.item_poses()
    assert poses['trash_00'][0] == pytest.approx((1.0, 0.0, 0.05))
    xyz, q = poses['rock_0']
    assert xyz == pytest.approx((3.0, 4.0, 0.0))
    assert 2 * math.atan2(q[3], q[0]) == pytest.approx(0.5)


@pytest.mark.parametrize('sync', [False, True])
def test_attach_follow_detach(sync):
    w, stage, r = make_world(sync)
    prim = stage.GetPrimAtPath('/World/Trash/trash_00')
    col = stage.GetPrimAtPath('/World/Trash/trash_00/collision_0')
    w.attach('trash_00')
    assert UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get() is True
    assert UsdPhysics.CollisionAPI(col).GetCollisionEnabledAttr().Get() is False     # D0c: colliders off
    r['/grip'].p = r['/grip'].p + np.array([0.0, 0.2, 0.3])                          # the gripper moves
    w.follow()
    assert r['/World/Trash/trash_00'].p == pytest.approx((1.0, 0.2, 0.35))           # the item keeps its offset
    # held = kinematic: PhysX rejects velocity writes on it ("Body must be non-kinematic", 49 140 errors in the
    # 2026-11-25 attach check), so following the gripper sets the pose only
    assert r['/World/Trash/trash_00'].velocity_writes == 0
    usd_xyz, _ = render_sync.world_pose(stage, '/World/Trash/trash_00')
    if sync:
        assert usd_xyz == pytest.approx((1.0, 0.2, 0.35))                            # the renderer sees it
    else:
        assert usd_xyz == pytest.approx((1.0, 0.0, 0.05))
    w.detach('trash_00')
    assert UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get() is False
    assert UsdPhysics.CollisionAPI(col).GetCollisionEnabledAttr().Get() is True
    r['/grip'].p = r['/grip'].p + np.array([0.5, 0, 0])
    w.follow()
    assert r['/World/Trash/trash_00'].p == pytest.approx((1.0, 0.2, 0.35))           # released: stays


def test_person_and_imu():
    w, stage, _ = make_world()
    w.set_person(2.0, 3.0, 0.1, math.pi / 2)
    xyz, q = render_sync.world_pose(stage, '/World/People/person')
    assert xyz == pytest.approx((2.0, 3.0, 0.1))
    q, gyro, acc = w.imu()
    assert q == [1.0, 0, 0, 0] and gyro[2] == pytest.approx(0.1) and acc[2] == pytest.approx(9.81)
