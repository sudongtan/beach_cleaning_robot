"""Stage edits for the D1 probes (pxr only: Mac-tested with usd-core).

- gravity_off(stage, root): every rigid body under `root` gets PhysxRigidBodyAPI with disableGravity, so a held
  body is truly at rest (P1: a correct IMU then reads +g along body up; teleporting a body that gravity
  accelerates each step would read ~0). Authored as the schema's attribute name, so no PhysxSchema import.
"""

from pxr import Sdf, Usd, UsdPhysics


def gravity_off(stage, root):
    n = 0
    for p in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            op = p.GetMetadata('apiSchemas')
            if not op or 'PhysxRigidBodyAPI' not in op.GetAddedOrExplicitItems():
                p.AddAppliedSchema('PhysxRigidBodyAPI')
            p.CreateAttribute('physxRigidBody:disableGravity', Sdf.ValueTypeNames.Bool).Set(True)
            n += 1
    return n
