"""probe_stage.gravity_off: every rigid body under the robot, nothing else (P1 holds the body at rest)."""

import sys

from pxr import Usd, UsdGeom, UsdPhysics

from conftest import ISAAC

sys.path.insert(0, str(ISAAC))
import probe_stage  # noqa: E402


def _api_schemas(prim):
    op = prim.GetMetadata('apiSchemas')
    return list(op.GetAddedOrExplicitItems()) if op else []


def test_gravity_off_robot_bodies_only():
    st = Usd.Stage.CreateInMemory()
    for p in ('/World/Robot/base', '/World/Robot/base/trunk', '/World/Robot/base/trunk/imu_link', '/World/Trash/t0'):
        UsdGeom.Xform.Define(st, p)
    for p in ('/World/Robot/base', '/World/Robot/base/trunk', '/World/Robot/base/trunk/imu_link', '/World/Trash/t0'):
        UsdPhysics.RigidBodyAPI.Apply(st.GetPrimAtPath(p))
    UsdGeom.Xform.Define(st, '/World/Robot/base/trunk/visual')                # no rigid body: untouched
    assert probe_stage.gravity_off(st, '/World/Robot') == 3
    for p in ('/World/Robot/base', '/World/Robot/base/trunk/imu_link'):
        prim = st.GetPrimAtPath(p)
        assert 'PhysxRigidBodyAPI' in _api_schemas(prim)              # authored (usd-core lists only known schemas)
        assert prim.GetAttribute('physxRigidBody:disableGravity').Get() is True
    assert not st.GetPrimAtPath('/World/Trash/t0').GetAttribute('physxRigidBody:disableGravity')
    assert not st.GetPrimAtPath('/World/Robot/base/trunk/visual').GetAttribute('physxRigidBody:disableGravity')
    assert probe_stage.gravity_off(st, '/World/Robot') == 3                   # idempotent
    assert _api_schemas(st.GetPrimAtPath('/World/Robot/base')).count('PhysxRigidBodyAPI') == 1
