#!/usr/bin/env python3
"""Run sim/isaac/isaac_app.py with stub Isaac modules (D1 brief §7; like D0's test_run_d0_stub.py).

Not physics: it runs the app's glue on real rclpy + messages (this Jazzy container) and a real stage:
prim lookup, controller config + overlay files, the Ros2ControlManager.setup call, the attach handshake,
stepping, BridgeLoop publishing, result.json. The stubs follow the 6.2 APIs the app uses (tag v6.2.0):
SimulationApp, utils.app.enable_extension / play, utils.stage.open_stage / is_stage_loading,
SimulationManager.set_physics_dt / step(steps=), Ros2ControlManager.setup(prim, config, urdf_path=...,
publish_robot_description=, use_sim_time=), bindings is_ready(), IMU.create / IMUSensor.get_data,
RigidPrim get/set_world_poses / get/set_velocities, omni.timeline pause.

    python3 app_stub_runner.py <isaac_app.py args>       (calls go to <--out>/stub_calls.json)
"""
import json
import os
import runpy
import sys
import time
import types
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom

CALLS = []
STATE = {'stage': None, 'steps': 0}


def mod(name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m


class Arr:
    def __init__(self, a):
        self.a = np.asarray(a, dtype=np.float32)

    def numpy(self):
        return self.a


class SimulationApp:
    def __init__(self, cfg):
        CALLS.append(['SimulationApp', cfg])

    def update(self):
        pass

    def close(self):
        CALLS.append(['close'])
        raise SystemExit(0)


def open_stage(path):
    STATE['stage'] = Usd.Stage.Open(path)
    CALLS.append(['open_stage', path])
    return True, STATE['stage']


class SimulationManager:
    @staticmethod
    def set_physics_dt(dt):
        CALLS.append(['set_physics_dt', dt])

    @staticmethod
    def step(steps=1, update_fabric=False):
        STATE['steps'] += steps
        rtf = float(os.environ.get('STUB_RTF', '0'))      # > 0: pace sim time to this real-time factor
        if rtf > 0:
            if 'w0' not in STATE:
                STATE['w0'] = time.monotonic()
            ahead = STATE['steps'] * 1e-3 / rtf - (time.monotonic() - STATE['w0'])
            if ahead > 0.002:
                time.sleep(ahead)


class Ros2ControlManager:
    @staticmethod
    def setup(prim_path, controller_config, urdf_path=None, namespace='', publish_robot_description=True,
              *, use_sim_time=True):
        CALLS.append(['Ros2ControlManager.setup', prim_path, controller_config, urdf_path,
                      publish_robot_description, use_sim_time])
        return 0


class RigidPrim:
    def __init__(self, path):
        m = UsdGeom.Xformable(STATE['stage'].GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        m = Gf.Matrix4d(m)
        m.Orthonormalize()
        q = m.ExtractRotationQuat()
        self.p = np.array(m.ExtractTranslation(), float)
        self.q = np.array([q.GetReal(), *q.GetImaginary()], float)
        self.lin, self.ang = np.zeros(3), np.zeros(3)

    def get_world_poses(self):
        return Arr(self.p[None]), Arr(self.q[None])

    def set_world_poses(self, p, q):
        self.p, self.q = np.asarray(p, float)[0], np.asarray(q, float)[0]

    def get_velocities(self):
        return Arr(self.lin[None]), Arr(self.ang[None])

    def set_velocities(self, lin, ang):
        self.lin, self.ang = np.asarray(lin, float)[0], np.asarray(ang, float)[0]


class Articulation:                    # the probe hold (P3): set_world_poses / set_velocities, recorded
    def __init__(self, path):
        CALLS.append(['Articulation', path])

    def set_world_poses(self, p, q):
        CALLS.append(['Articulation.set_world_poses', np.asarray(p, float)[0].tolist(), STATE['steps']])

    def set_velocities(self, lin, ang):
        CALLS.append(['Articulation.set_velocities', STATE['steps']])


class IMU:
    @staticmethod
    def create(path, translations=None):
        UsdGeom.Xform.Define(STATE['stage'], path)          # the real one makes an IsaacImuSensor prim
        CALLS.append(['IMU.create', path])
        return path


class IMUSensor:
    def __init__(self, imu):
        self.imu = imu

    def get_data(self, read_gravity=True):
        return {'orientation': Arr([1, 0, 0, 0]), 'angular_velocity': Arr([0, 0, 0]),
                'linear_acceleration': Arr([0, 0, 9.81 if read_gravity else 0.0])}


class Timeline:
    def pause(self):
        CALLS.append(['timeline.pause'])


class _Settings:                       # carb.settings: records what the app sets (isaac_settings, D1-2)
    def set(self, key, value):
        CALLS.append(['carb.set', key, value])

    def get(self, key):
        return None


def install():
    mod('isaacsim', SimulationApp=SimulationApp)
    mod('carb', settings=mod('carb.settings', get_settings=lambda s=_Settings(): s))
    mod('isaacsim.core')
    mod('isaacsim.core.experimental')
    mod('isaacsim.core.experimental.utils')
    mod('isaacsim.core.experimental.utils.app', enable_extension=lambda e: CALLS.append(['enable', e]) or True,
        play=lambda: CALLS.append(['play']))
    mod('isaacsim.core.experimental.utils.stage', open_stage=open_stage, is_stage_loading=lambda: False)
    mod('isaacsim.core.experimental.prims', RigidPrim=RigidPrim, Articulation=Articulation)
    mod('isaacsim.core.simulation_manager', SimulationManager=SimulationManager)
    mod('isaacsim.ros2')
    mod('isaacsim.ros2.control', Ros2ControlManager=Ros2ControlManager)
    sys.modules['isaacsim.ros2.control'].urdf_synth = mod(   # 6.2's module that isaac_app patches (urdf_prune, D1-1)
        'isaacsim.ros2.control.urdf_synth', _prune_to_control_tree=lambda root, names: None)
    mod('isaacsim.ros2.control.bindings')
    mod('isaacsim.ros2.control.bindings._isaacsim_ros2_control', is_ready=lambda: True)
    mod('isaacsim.sensors')
    mod('isaacsim.sensors.experimental')
    mod('isaacsim.sensors.experimental.physics', IMU=IMU, IMUSensor=IMUSensor)
    tl = Timeline()
    mod('omni')
    sys.modules['omni'].timeline = mod('omni.timeline', get_timeline_interface=lambda: tl)
    install_replicator()


def install_replicator():
    """omni.replicator.core as frame_capture.Replicator uses it (D1 demo frames): each orchestrator.step writes a
    tiny rgb_NNNN.png into the DiskBackend's output_dir, as BasicWriter does."""
    out = {'dir': None, 'n': 0}

    class Orchestrator:
        def set_capture_on_play(self, v):
            CALLS.append(['replicator.capture_on_play', v])

        def step(self, delta_time=None, rt_subframes=None):
            from PIL import Image
            Image.new('RGB', (16, 9), (out['n'] % 256, 80, 160)).save(Path(out['dir']) / f"rgb_{out['n']:04d}.png")
            out['n'] += 1

        def wait_until_complete(self):
            CALLS.append(['replicator.wait', out['n']])

    class Backend:
        def initialize(self, output_dir):
            out['dir'] = output_dir
            CALLS.append(['replicator.backend', output_dir])

    class Writer:
        def initialize(self, backend, rgb):
            pass

        def attach(self, rp):
            CALLS.append(['replicator.attach', rp])

    def render_product(camera, resolution, name=None):
        CALLS.append(['replicator.render_product', camera, list(resolution)])
        return f'rp:{camera}'
    rep = mod('omni.replicator.core', orchestrator=Orchestrator(),
              create=types.SimpleNamespace(render_product=render_product),
              backends=types.SimpleNamespace(get=lambda n: Backend()),
              writers=types.SimpleNamespace(get=lambda n: Writer()))
    sys.modules['omni'].replicator = mod('omni.replicator', core=rep)


def main():
    app = Path(__file__).resolve().parents[2] / 'isaac_app.py'
    out = Path(sys.argv[sys.argv.index('--out') + 1])
    install()
    sys.argv = [str(app)] + sys.argv[1:]
    try:
        runpy.run_path(str(app), run_name='__main__')
    except SystemExit:
        pass
    except BaseException as e:            # what ended the app, in a file (stdout may be a closed pipe)
        import traceback
        out.mkdir(parents=True, exist_ok=True)
        (out / 'stub_ended_by.txt').write_text(traceback.format_exc())
        raise
    finally:
        out.mkdir(parents=True, exist_ok=True)
        (out / 'stub_calls.json').write_text(json.dumps({'calls': CALLS, 'steps': STATE['steps']}, default=str))


if __name__ == '__main__':
    main()
