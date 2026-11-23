"""Make a teleported kinematic item visible to the renderer (D0 "Open: re-record the pick video").

In D0c the carried item was teleported every physics step through the tensor API
(`RigidPrim.set_world_poses`) while physics was stepped by hand with `update_fabric=False`. Physics
moved it (the end state proved the store), but the renderer never drew it in the jaws: poses written
to a kinematic body through the tensor API don't reach the renderer in that setup.

Two remedies, chosen by `robot.yaml` `capture.render_sync` (only frames runs use them; a judged run
never captures frames):
- `usd`: also author the item's pose on its USD xform ops (the `translate` / `orient` ops that
  `load_scene.set_pose` wrote), so the stage the renderer reads has the pose.
- `fabric`: step with `SimulationManager.step(update_fabric=True)` (signature at tag v6.2.0).
- `both`, or `none` (D0's behaviour).

`author_world_pose` is plain pxr, tested on the Mac with usd-core (tests/test_render_sync.py).
"""

from pxr import Gf, Usd, UsdGeom

MODES = ('none', 'usd', 'fabric', 'both')


def author_world_pose(stage, path, xyz, wxyz):
    """Set the prim's translate / orient ops so its world pose is (xyz, quaternion w x y z).

    The parent's world transform is taken into account (an item may sit under a moved Xform).
    Any scale op on the prim is kept. Raises if the prim has no translate or orient op (it was not
    written by load_scene.set_pose)."""
    prim = stage.GetPrimAtPath(path)
    if not prim.IsValid():
        raise KeyError(f'no prim at {path}')
    xf = UsdGeom.Xformable(prim)
    ops = {op.GetOpType(): op for op in xf.GetOrderedXformOps()}
    t_op = ops.get(UsdGeom.XformOp.TypeTranslate)
    o_op = ops.get(UsdGeom.XformOp.TypeOrient)
    if t_op is None or o_op is None:
        raise ValueError(f'{path}: needs translate and orient ops (load_scene.set_pose)')
    w, x, y, z = (float(v) for v in wxyz)
    world = Gf.Matrix4d().SetRotate(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
    world.SetTranslateOnly(Gf.Vec3d(*(float(v) for v in xyz)))
    parent = UsdGeom.XformCache(Usd.TimeCode.Default()).GetParentToWorldTransform(prim)
    local = world * parent.GetInverse()          # Gf row vectors: world = local * parent
    local.Orthonormalize()
    q = local.ExtractRotationQuat()
    t = local.ExtractTranslation()
    t_op.Set(Gf.Vec3d(t) if t_op.GetPrecision() == UsdGeom.XformOp.PrecisionDouble else Gf.Vec3f(t))
    if o_op.GetPrecision() == UsdGeom.XformOp.PrecisionDouble:
        o_op.Set(Gf.Quatd(q.GetReal(), q.GetImaginary()))
    else:
        o_op.Set(Gf.Quatf(q.GetReal(), Gf.Vec3f(q.GetImaginary())))


def world_pose(stage, path):
    """(xyz, wxyz) of a prim from USD (for tests and the frame check)."""
    m = UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    m = Gf.Matrix4d(m)
    m.Orthonormalize()
    q = m.ExtractRotationQuat()
    t = m.ExtractTranslation()
    return (t[0], t[1], t[2]), (q.GetReal(), *q.GetImaginary())
