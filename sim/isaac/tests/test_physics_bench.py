"""physics_bench.apply_variant authors the settings it names (D1-2 step-cost hunt)."""

import pytest
from pxr import Sdf, Usd, UsdGeom, UsdPhysics

import physics_bench as pb


@pytest.fixture
def stage():
    st = Usd.Stage.CreateInMemory()
    UsdPhysics.Scene.Define(st, '/World/PhysicsScene')
    art = UsdGeom.Xform.Define(st, '/World/Robot/base').GetPrim()
    UsdPhysics.ArticulationRootAPI.Apply(art)
    m = UsdGeom.Mesh.Define(st, pb.TERRAIN).GetPrim()
    UsdPhysics.CollisionAPI.Apply(m)
    return st


def test_as_is_changes_nothing(stage):
    before = stage.GetRootLayer().ExportToString()
    pb.apply_variant(stage, 'as_is', '/World/Robot/base')
    assert stage.GetRootLayer().ExportToString() == before


def test_cpu_iters_terrain_hz(stage):
    pb.apply_variant(stage, 'cpu_iters4', '/World/Robot/base')
    s = stage.GetPrimAtPath('/World/PhysicsScene')
    assert s.GetAttribute('physxScene:enableGPUDynamics').Get() is False
    assert s.GetAttribute('physxScene:broadphaseType').Get() == 'MBP'
    a = stage.GetPrimAtPath('/World/Robot/base')
    assert a.GetAttribute('physxArticulation:solverPositionIterationCount').Get() == 4
    assert a.GetAttribute('physxArticulation:solverVelocityIterationCount').Get() == 0
    pb.apply_variant(stage, 'no_terrain', '/World/Robot/base')
    assert stage.GetPrimAtPath(pb.TERRAIN).GetAttribute('physics:collisionEnabled').Get() is False
    pb.apply_variant(stage, 'hz200', '/World/Robot/base')
    assert s.GetAttribute('physxScene:timeStepsPerSecond').Get() == 200


def test_session_layer_edit_target_keeps_root_clean(stage):
    stage.SetEditTarget(Usd.EditTarget(stage.GetSessionLayer()))
    before = stage.GetRootLayer().ExportToString()
    pb.apply_variant(stage, 'cpu', '/World/Robot/base')
    assert stage.GetRootLayer().ExportToString() == before
    assert stage.GetPrimAtPath('/World/PhysicsScene').GetAttribute('physxScene:enableGPUDynamics').Get() is False
