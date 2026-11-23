"""Stage preparation for the D1 bridge (pure pxr: Mac-tested, tests/test_bridge_stage.py).

- `chain_drives`: the joints that isaac_pd_chain drives get a UsdPhysics.DriveAPI with stiffness 0 and
  damping 0. Isaac 6.2's ros2_control: no drive = state only, a drive with both gains zero = an `effort`
  command interface (isaacsim.ros2.control urdf_synth._detect_command_kind, v6.2.0). maxForce = the URDF
  effort limit, which Gazebo's physics enforces on the same commands (whether PhysX clamps actuation
  forces with it: checked on the GPU, D1-2).
- `add_person`: the walking person's stand-in, a visual capsule with no collision API (Gazebo's actor
  has no collisions either), moved by the app from the manifest timeline.
- `object_prims`: object id -> prim path, from the `beach:id` custom data load_scene.object_prim writes.
"""

from pxr import Gf, Usd, UsdGeom, UsdPhysics

GROUP_ROOTS = ('/World/Trash', '/World/Distractors')


def joint_prims(stage):
    out = {}
    for p in stage.Traverse():
        if p.IsA(UsdPhysics.Joint):
            out.setdefault(p.GetName(), p)
    return out


def chain_drives(stage, urdf, joints):
    """Zero-gain force drives on `joints` (names); returns {joint: drive kind}."""
    prims = joint_prims(stage)
    done = {}
    for name in joints:
        p = prims.get(name)
        if p is None:
            raise KeyError(f'joint {name} not in the stage')
        jt = urdf.joints[name]['type']
        kind = 'angular' if jt in ('revolute', 'continuous') else 'linear'
        if kind == 'linear' and jt != 'prismatic':
            raise ValueError(f'{name}: {jt} joint cannot be driven')
        drive = UsdPhysics.DriveAPI.Apply(p, kind)
        drive.CreateTypeAttr('force')
        drive.CreateStiffnessAttr(0.0)
        drive.CreateDampingAttr(0.0)
        effort = urdf.joints[name].get('effort')
        if effort:
            drive.CreateMaxForceAttr(float(effort))
        done[name] = kind
    return done


def add_person(stage, path, radius, height):
    """A visual capsule (axis z), its base at the prim origin; translate + orient ops for the app."""
    xf = UsdGeom.Xform.Define(stage, path)
    xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(0.0, 0.0, -100.0))   # parked until moved
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1.0))
    cap = UsdGeom.Capsule.Define(stage, f'{path}/body')
    cap.CreateAxisAttr(UsdGeom.Tokens.z)
    cap.CreateRadiusAttr(float(radius))
    cap.CreateHeightAttr(float(height) - 2.0 * float(radius))     # cylinder part; caps add 2 r
    cap.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, float(height) / 2.0))
    cap.CreateDisplayColorAttr([Gf.Vec3f(0.85, 0.45, 0.25)])
    return xf


def object_prims(stage, roots=GROUP_ROOTS):
    out = {}
    for root in roots:
        r = stage.GetPrimAtPath(root)
        if not r:
            continue
        for p in r.GetChildren():
            oid = p.GetCustomDataByKey('beach:id')
            if oid is not None:
                out[str(oid)] = str(p.GetPath())
    return out


def rigid(stage, path):
    return stage.GetPrimAtPath(path).HasAPI(UsdPhysics.RigidBodyAPI)


def has_collision(stage, path):
    return any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(stage.GetPrimAtPath(path)))
