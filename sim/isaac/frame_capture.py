"""Frames from a camera prim with Replicator (D0's video code, shared by run_d0.py and isaac_app.py).

`Replicator` is run_d0.py's former `IsaacIO._frames_setup` / `capture` (D0c and D1-1's pick videos): a render
product on the camera, Replicator's BasicWriter (rgb PNGs) on a DiskBackend, one `orchestrator.step(delta_time=0,
rt_subframes=8)` per frame, capture-on-play off. Replicator is imported only when frames are asked for.

`define_camera` / `set_camera_pose` are plain pxr (Mac-tested with usd-core, tests/test_chase_frames.py): the
D1 demo's chase camera (chase_frames.py), its pose authored on its USD xform ops every frame like a held item's
(render_sync.author_world_pose: the renderer reads USD).
"""

import traceback

import chase_frames
import render_sync


class Replicator:
    def __init__(self, frames_dir, camera, resolution=(640, 480)):
        self.rep = None
        self.error = None
        self.errors = 0
        try:
            import omni.replicator.core as rep
            rep.orchestrator.set_capture_on_play(False)
            self.rp = rep.create.render_product(camera, tuple(int(v) for v in resolution), name='view')
            backend = rep.backends.get('DiskBackend')
            backend.initialize(output_dir=str(frames_dir))
            self.writer = rep.writers.get('BasicWriter')
            self.writer.initialize(backend=backend, rgb=True)
            self.writer.attach(self.rp)
            self.rep = rep
        except Exception:
            self.error = traceback.format_exc()

    @property
    def ok(self):
        return self.rep is not None

    def capture(self):
        """One frame (True if written); after more than 3 failures capturing stops (D0)."""
        if self.rep is None:
            return False
        try:
            self.rep.orchestrator.step(delta_time=0.0, rt_subframes=8)
            return True
        except Exception:
            self.errors += 1
            if self.errors > 3:
                self.rep = None
            return False

    def finish(self):
        try:
            if self.rep is not None:
                self.rep.orchestrator.wait_until_complete()
        except Exception:
            pass


def define_camera(stage, path, cfg):
    """A USD camera at `path` with the chase settings' horizontal FOV and image aspect, and translate + orient
    ops (set_camera_pose writes them). Returns the path."""
    from pxr import Gf, UsdGeom
    s = chase_frames.settings(cfg)
    cam = UsdGeom.Camera.Define(stage, path)
    ap = 20.955                                          # USD's default horizontal aperture, mm
    cam.CreateHorizontalApertureAttr(ap)
    cam.CreateVerticalApertureAttr(ap * float(s['height_px']) / float(s['width']))
    cam.CreateFocalLengthAttr(chase_frames.focal_length_mm(float(s['hfov_rad']), ap))
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.1, 80.0))     # record_video.py: near 0.1, far 80
    xf = UsdGeom.Xformable(cam.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(0.0, 0.0, 2.0))
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1.0, 0.0, 0.0, 0.0))
    return path


def set_camera_pose(stage, path, xyz, wxyz):
    render_sync.author_world_pose(stage, path, xyz, wxyz)
