"""D1 demo video frames (notes/briefs/D1_demo.md §3.4): the chase camera (chase_frames.py), the camera prim
(frame_capture.py, pxr), bridge.yaml's `frames` (off by default), and isaac_app.setup_frames on the app with stub
Isaac modules and a stub Replicator: frames at the right sim times, the camera behind the robot."""

import importlib
import json
import math
import sys
import types

import numpy as np
import pytest
from pxr import Usd, UsdGeom

from conftest import ISAAC, REPO

import chase_frames as cf  # noqa: E402
import frame_capture  # noqa: E402
import render_sync  # noqa: E402

sys.path.insert(0, str(REPO / 'packages' / 'sim_bridge_isaac'))
from sim_bridge_isaac import controllers_config as cc  # noqa: E402

BRIDGE = REPO / 'packages' / 'sim_bridge_isaac' / 'config' / 'bridge.yaml'


def quat_rotate(wxyz, v):
    w, x, y, z = wxyz
    q = np.array([x, y, z])
    v = np.asarray(v, float)
    return v + 2 * w * np.cross(q, v) + 2 * np.cross(q, np.cross(q, v))


def yaw_quat(yaw):
    return (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))


# --- camera geometry ---------------------------------------------------------------------------------------

@pytest.mark.parametrize('yaw', [0.0, 0.7, -2.5, math.pi])
@pytest.mark.parametrize('pitch', [0.0, 0.45, 1.2])
def test_usd_camera_looks_along_minus_z_with_up_up(yaw, pitch):
    q = cf.usd_camera_quat(pitch, yaw)
    fwd = quat_rotate(q, (0, 0, -1))
    up = quat_rotate(q, (0, 1, 0))
    assert np.allclose(fwd, [math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), -math.sin(pitch)], atol=1e-9)
    assert up[2] > 0 or pitch > 1.5                                   # no roll: the image's up is the world's up
    assert abs(quat_rotate(q, (1, 0, 0))[2]) < 1e-9                   # the image's x axis stays level


def test_chase_pose_matches_gazebo_record_video():
    """Same formula as sim/gazebo/tools/record_video.chase_pose (imports gz there, so copied: keep in step)."""
    src = (REPO / 'sim' / 'gazebo' / 'tools' / 'record_video.py').read_text()
    assert 'return (x - dist * math.cos(yaw), y - dist * math.sin(yaw), z + height,\n            math.atan2(height - 0.3, dist), yaw)' in src
    assert '--distance\', type=float, default=2.6' in src and '--height\', type=float, default=1.5' in src
    assert '<horizontal_fov>1.2</horizontal_fov><image><width>1280</width><height>720</height>' in src
    s = cf.settings({})
    assert (s['distance'], s['height'], s['width'], s['height_px'], s['hfov_rad']) == (2.6, 1.5, 1280, 720, 1.2)
    x, y, z, pitch, yaw = cf.chase_pose(1.0, 2.0, 0.3, 0.5, 2.6, 1.5)
    assert math.hypot(x - 1.0, y - 2.0) == pytest.approx(2.6) and z == pytest.approx(1.8)
    # the camera looks at the point 0.3 m above the base
    q = cf.usd_camera_quat(pitch, yaw)
    to_target = np.array([1.0 - x, 2.0 - y, 0.6 - z])
    assert np.allclose(quat_rotate(q, (0, 0, -1)), to_target / np.linalg.norm(to_target), atol=1e-9)


def test_camera_prim_fov_and_pose():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, '/World')
    path = frame_capture.define_camera(stage, '/World/Cameras/demo_chase', {})
    cam = UsdGeom.Camera(stage.GetPrimAtPath(path)).GetCamera()
    assert 2 * math.atan(cam.horizontalAperture / (2 * cam.focalLength)) == pytest.approx(1.2, abs=1e-4)
    assert cam.horizontalAperture / cam.verticalAperture == pytest.approx(1280 / 720, rel=1e-4)
    q = cf.usd_camera_quat(0.4, 1.0)
    frame_capture.set_camera_pose(stage, path, (3.0, -1.0, 2.0), q)
    xyz, wxyz = render_sync.world_pose(stage, path)
    assert np.allclose(xyz, (3.0, -1.0, 2.0), atol=1e-6)
    assert abs(abs(np.dot(wxyz, q)) - 1.0) < 1e-6


# --- when frames are taken ---------------------------------------------------------------------------------

def run_chase(cfg, dt, t_end, yaw_of_t=lambda t: 0.0, fail_at=()):
    poses, caps = [], []
    n = [0]

    def capture():
        n[0] += 1
        return n[0] not in fail_at
    ch = cf.ChaseFrames(cfg, set_camera=lambda xyz, q: poses.append((xyz, q)), capture=capture)
    reads = [0]

    def pose_at(t):
        def f():
            reads[0] += 1
            return (t, 0.0, 0.3), yaw_quat(yaw_of_t(t))
        return f
    steps = int(round(t_end / dt))
    for k in range(1, steps + 1):
        t = k * dt
        if ch.due(t):
            ch.step(t, pose_at(t))
    return ch, poses, reads[0]


def test_frames_every_0_1_sim_s_at_1khz():
    """The app's first step is t = dt (physics 1 kHz): a frame there, then every 0.1 s on the grid."""
    ch, poses, reads = run_chase({}, 0.001, 2.0)
    assert ch.frames == pytest.approx([0.001] + [0.1 * k for k in range(1, 21)], abs=1e-6)
    assert len(poses) == 21 and reads == 21                           # the pose is read only for a frame


def test_frames_with_an_uneven_step_and_a_start_time():
    ch, _, _ = run_chase({'every_s': 0.25, 'start_s': 1.0}, 0.003, 3.0)
    assert len(ch.frames) == 9                                        # 1.0, 1.25, ..., 3.0 (within one step)
    assert ch.frames[0] >= 1.0 and ch.frames[0] < 1.0 + 0.003 + 1e-9
    gaps = np.diff(ch.frames)
    assert np.all(gaps > 0.25 - 0.003 - 1e-9) and np.all(gaps < 0.25 + 0.003 + 1e-9)


def test_no_burst_after_a_long_step():
    ch = cf.ChaseFrames({}, set_camera=lambda *a: None, capture=lambda: True)
    ch.step(0.0, lambda: ((0, 0, 0), yaw_quat(0)))
    ch.step(1.0, lambda: ((0, 0, 0), yaw_quat(0)))                    # 10 intervals late: one frame, not ten
    assert not ch.due(1.05) and ch.due(1.1)
    assert ch.frames == [0.0, 1.0]


def test_failed_capture_is_counted_not_kept():
    ch, _, _ = run_chase({}, 0.001, 0.5, fail_at=(2,))
    assert ch.errors == 1 and len(ch.frames) == 5                      # 6 due (0.001, 0.1 .. 0.5), 1 failed


def test_yaw_smoothing_in_sim_time():
    """The robot turns 1.5 rad in place at t = 0: the camera yaw follows with tau 0.45 sim s (Gazebo's
    1.5 wall s at RTF ~0.29), not in one jump."""
    ch, poses, _ = run_chase({}, 0.001, 3.0, yaw_of_t=lambda t: 0.0 if t < 0.1 + 1e-9 else 1.5)
    yaws = [math.atan2(*reversed(quat_rotate(q, (0, 0, -1))[:2])) for _, q in poses]
    assert yaws[0] == pytest.approx(0.0, abs=1e-9)
    t1 = 0.5                                                          # frames: 0.001, 0.1, 0.2, ... (index = t / 0.1)
    i = int(round(t1 / 0.1))
    assert yaws[i] == pytest.approx(1.5 * (1 - math.exp(-(t1 - 0.1) / 0.45)), abs=0.02)
    assert yaws[-1] == pytest.approx(1.5, abs=0.01)


# --- bridge.yaml and the app -------------------------------------------------------------------------------

def test_frames_off_by_default_and_on_by_override(monkeypatch):
    monkeypatch.delenv('BEACH_BRIDGE_OVERRIDES', raising=False)
    b = cc.load_bridge(str(BRIDGE))
    assert b['frames']['enabled'] is False
    assert cf.settings(b['frames'])['every_s'] == 0.1
    monkeypatch.setenv('BEACH_BRIDGE_OVERRIDES', json.dumps({'frames': {'enabled': True, 'dir': '/tmp/f'}}))
    b = cc.load_bridge(str(BRIDGE))
    assert b['frames']['enabled'] is True and b['frames']['dir'] == '/tmp/f' and b['frames']['distance'] == 2.6


def _stub_isaac(monkeypatch, rep_calls):
    def mod(name, **kw):
        m = types.ModuleType(name)
        m.__dict__.update(kw)
        monkeypatch.setitem(sys.modules, name, m)
        return m

    class App:
        def __init__(self, cfg):
            pass
    mod('isaacsim', SimulationApp=App)
    for n in ('isaacsim.core', 'isaacsim.core.experimental', 'isaacsim.core.experimental.utils'):
        mod(n)
    sys.modules['isaacsim.core.experimental.utils'].app = mod('isaacsim.core.experimental.utils.app')
    sys.modules['isaacsim.core.experimental.utils'].stage = mod('isaacsim.core.experimental.utils.stage')
    mod('isaacsim.core.simulation_manager', SimulationManager=object)

    class Orch:
        def set_capture_on_play(self, v):
            rep_calls.append(('capture_on_play', v))

        def step(self, delta_time, rt_subframes):
            rep_calls.append(('step', delta_time, rt_subframes))

        def wait_until_complete(self):
            rep_calls.append(('wait',))

    class Backend:
        def initialize(self, output_dir):
            rep_calls.append(('backend', output_dir))

    class Writer:
        def initialize(self, backend, rgb):
            rep_calls.append(('writer', rgb))

        def attach(self, rp):
            rep_calls.append(('attach', rp))

    rep = types.SimpleNamespace(
        orchestrator=Orch(),
        create=types.SimpleNamespace(render_product=lambda cam, res, name: rep_calls.append(('rp', cam, res)) or 'rp'),
        backends=types.SimpleNamespace(get=lambda n: Backend()),
        writers=types.SimpleNamespace(get=lambda n: Writer()))
    mod('omni')
    mod('omni.replicator')
    sys.modules['omni.replicator.core'] = rep
    monkeypatch.setitem(sys.modules, 'omni.replicator.core', rep)
    sys.modules.pop('isaac_app', None)
    return importlib.import_module('isaac_app')


def test_app_setup_frames_with_stub_replicator(monkeypatch, tmp_path):
    rep_calls = []
    app = _stub_isaac(monkeypatch, rep_calls)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, '/World')
    cfg = dict(cc.load_bridge(str(BRIDGE))['frames'], enabled=True, dir=str(tmp_path / 'frames'))

    class World:                                                      # the robot walks along +y at 0.2 m/s
        t = 0.0

        def base_odometry(self):
            return (0.0, 0.2 * self.t, 0.3), yaw_quat(math.pi / 2), None, None
    world = World()
    res = {}
    chase, cap = app.setup_frames(stage, cfg, tmp_path / 'app', world, res)
    assert res['frames_dir'] == str(tmp_path / 'frames') and (tmp_path / 'frames').is_dir()
    assert ('rp', '/World/Cameras/demo_chase', (1280, 720)) in rep_calls
    assert ('capture_on_play', False) in rep_calls and ('writer', True) in rep_calls
    dt = 0.001                                                        # the app's loop: physics_hz 1000
    for k in range(1, 1001):
        world.t = k * dt
        if chase.due(world.t):                                        # as isaac_app's loop
            chase.step(world.t, lambda: world.base_odometry()[:2])
    steps = [c for c in rep_calls if c[0] == 'step']
    assert len(steps) == 11 and all(c[1:] == (0.0, 8) for c in steps)
    assert chase.frames == pytest.approx([0.001] + [0.1 * k for k in range(1, 11)], abs=1e-6)
    xyz, _ = render_sync.world_pose(stage, '/World/Cameras/demo_chase')
    assert np.allclose(xyz, (0.0, 0.2 * 1.0 - 2.6, 1.8), atol=1e-6)  # 2.6 m behind (yaw +90 deg), 1.5 m up
    cap.finish()
    assert rep_calls[-1] == ('wait',)


def test_app_loop_wires_frames():
    """isaac_app.py: frames only when bridge.yaml frames.enabled, the held item rendered (usd sync), the summary
    in result.json."""
    src = (ISAAC / 'isaac_app.py').read_text()
    assert "frames_on = bool(fr_cfg.get('enabled'))" in src
    assert 'render_sync=a.render_sync or frames_on' in src
    assert 'if chase is not None and chase.due(t_sim):' in src
    assert "res['frames'] = dict(chase.summary()" in src
    assert "frame_times.json').write_text(json.dumps(chase.frames))" in src
