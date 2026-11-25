"""The `world` BridgeLoop talks to (bridge_loop.py), on Isaac objects (D1).

The Isaac classes are passed in (`rigid(path)` -> an object with get_world_poses / get_velocities /
set_world_poses / set_velocities like isaacsim.core.experimental.prims.RigidPrim; `imu` with
get_data(read_gravity=True) like isaacsim.sensors.experimental.physics.IMUSensor), so the Mac tests run
this with fakes (tests/test_isaac_world.py) and only isaac_app.py imports Isaac.

- base_odometry: trunk pose + world velocities -> base_link pose, twist in base_link (Gazebo's
  OdometryPublisher), sim_bridge_isaac.kinematics.frame_odometry
- item_poses: dynamic items from PhysX (rigid bodies); static objects (distractors) from the stage, once
- imu: the IsaacImuSensor on imu_link (orientation world wxyz, body rates, specific force)
- attach / detach / follow: d0_runner.Attach per item (kinematic follow, colliders off: D0c), plus
  render_sync.author_world_pose when `render_sync` is set (frames / videos only)
- set_person: the stand-in's USD pose (visual only)
"""

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'packages', 'sim_bridge_isaac'))
import d0_runner  # noqa: E402
import render_sync as rsync  # noqa: E402  (not `render_sync`: that is also an argument)
from sim_bridge_isaac import kinematics as kin  # noqa: E402


def np_(a):
    return a.numpy() if hasattr(a, 'numpy') else np.asarray(a)


class AttachIO:
    """What d0_runner.Attach needs, on Isaac objects."""

    def __init__(self, world):
        self.w = world

    def link_pose(self, name):
        return self.w.pose_of(self.w.links[name])

    def item_pose(self, name):
        return self.w.pose_of(self.w.items[name])

    def hold_item(self, name, xyz, wxyz):
        r = self.w.items[name]
        # pose only: the held item is kinematic and PhysX rejects velocity writes on it (2026-11-25: 49 140
        # "PxRigidDynamic::setLinearVelocity: Body must be non-kinematic!" errors in one attach check)
        r.set_world_poses(np.asarray(xyz, np.float32)[None, :], np.asarray(wxyz, np.float32)[None, :])
        if self.w.render_sync:
            rsync.author_world_pose(self.w.stage, self.w.item_paths[name], xyz, wxyz)

    def set_item_kinematic(self, name, on):
        from pxr import UsdPhysics
        UsdPhysics.RigidBodyAPI(self.w.stage.GetPrimAtPath(self.w.item_paths[name])).CreateKinematicEnabledAttr().Set(bool(on))

    def set_item_collision(self, name, on):
        from pxr import Usd, UsdPhysics
        for p in Usd.PrimRange(self.w.stage.GetPrimAtPath(self.w.item_paths[name])):
            if p.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr().Set(bool(on))


class IsaacWorld:
    def __init__(self, stage, rigid, imu, body_path, gripper_path, item_paths, static_paths, sizes,
                 body_to_base, bar_to_tcp, bar_to_tips, gripper_link, person_prim=None,
                 held_collides=False, render_sync=False, logger=print):
        self.stage, self.imu_sensor, self.log = stage, imu, logger
        self.body = rigid(body_path)
        self.links = {gripper_link: rigid(gripper_path)}
        self.item_paths = dict(item_paths)
        self.items = {k: rigid(p) for k, p in item_paths.items()}
        self.static = {k: rsync.world_pose(stage, p) for k, p in static_paths.items()}
        self.sizes = sizes
        self.body_to_base = body_to_base
        self.person_prim = person_prim
        self.render_sync = render_sync
        io = AttachIO(self)
        self.attachers = {k: d0_runner.Attach(io, gripper_link, bar_to_tcp, bar_to_tips, held_collides)
                          for k in item_paths}
        self.held = set()

    @staticmethod
    def pose_of(r):
        p, q = r.get_world_poses()
        return np_(p)[0].astype(float), np_(q)[0].astype(float)

    # --- BridgeLoop's world interface ------------------------------------------------------
    def base_odometry(self):
        p, q = self.pose_of(self.body)
        lin, ang = self.body.get_velocities()
        xyz, wxyz, v, w = kin.frame_odometry(p, q, np_(lin)[0], np_(ang)[0], self.body_to_base)
        return xyz, wxyz, v, w

    def item_poses(self):
        out = dict(self.static)
        for k, r in self.items.items():
            out[k] = self.pose_of(r)
        return out

    def imu(self):
        d = self.imu_sensor.get_data(read_gravity=True)
        return ([float(v) for v in np_(d['orientation']).reshape(-1)[:4]],
                [float(v) for v in np_(d['angular_velocity']).reshape(-1)[:3]],
                [float(v) for v in np_(d['linear_acceleration']).reshape(-1)[:3]])

    def set_person(self, x, y, ground_z, yaw):
        if self.person_prim:
            rsync.author_world_pose(self.stage, self.person_prim, (x, y, ground_z),
                                          (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)))

    def attach(self, item):
        d = self.attachers[item].attach(item, float(self.sizes[item][2]))
        self.held.add(item)
        self.log(f'attach {item}: jaw tips {d:.3f} m from the item top')

    def detach(self, item):
        self.attachers[item].detach()
        self.held.discard(item)

    def follow(self):
        for item in self.held:
            self.attachers[item].follow()
