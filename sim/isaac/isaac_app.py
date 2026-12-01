# REQUIRES_GPU
"""The Isaac side of sim_bridge_isaac (D1): physics, the in-process controller manager, the bridge loop.

    /isaac-sim/python.sh sim/isaac/isaac_app.py --stage RUN/d1_<seed>.usda --out RUN/app [--max-sim-s S]

The stage comes from d1_stage.py (scene + robot at the manifest spawn + zero-gain drives + person).
Startup, in the order of the 6.2 example standalone_examples/api/isaacsim.ros2.control/
ros2_control_smoke_test.py (tag v6.2.0): enable isaacsim.ros2.core / .bridge / .control, update, import
rclpy (Isaac's bundled build) and Ros2ControlManager; physics dt (SimulationManager.set_physics_dt, before
play, as D0); play; wait for the backend; pause; Ros2ControlManager.setup(robot, controllers YAML, IMU
overlay URDF, publish_robot_description=False: robot_state_publisher publishes ours); play.
Then, like Gazebo's paused world, no physics step until the attach server has asked for the item states
(BridgeLoop.ready); after that one physics step per loop (SimulationManager.step(steps=1): the controller
manager runs from the physics-step event, decisions 2026-11-23) and BridgeLoop.step(t), which publishes
/clock (rclpy: the OmniGraph clock only ticks on app updates) and the rest (bridge.yaml).

Writes OUT/controllers.yaml, OUT/imu_overlay.urdf, OUT/status.json (every status_every_s wall) and
OUT/result.json at the end (SIGTERM / SIGINT from stop_sim.sh, or --max-sim-s); judged from the files:
SimulationApp.close() exits 0 itself (D0).
"""

import argparse
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path

T0 = time.time()
from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({'headless': True})

import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from pxr import Usd, UsdPhysics  # noqa: E402

try:
    from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
except ImportError:
    from isaacsim.core.simulation_manager.impl.simulation_manager import SimulationManager  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / 'packages' / 'sim_bridge_isaac'))
import bridge_loop  # noqa: E402
import d1_stage  # noqa: E402
import isaac_world  # noqa: E402
import probe_logic  # noqa: E402
import robot_model  # noqa: E402
from sim_bridge_isaac import controllers_config as cc  # noqa: E402

STOP = {'signal': None}


def on_signal(sig, _frame):
    STOP['signal'] = sig


def log(*a):
    """Never fails the app: when launch shuts down it stops reading our stdout (BrokenPipeError)."""
    try:
        print('isaac_app:', *a, flush=True)
    except (OSError, ValueError):
        pass


def find(stage, root, name=None, api=None):
    for p in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if (name is None or p.GetName() == name) and (api is None or p.HasAPI(api)):
            return str(p.GetPath())
    return None


def loaded_ros_libs():
    """{library file name: path} of the ROS 2 / ros2_control / torch libraries this process has mapped
    (/proc/self/maps): which build (Isaac's bundled one or /opt/ros/jazzy) each came from (D1-1)."""
    keys = ('librclcpp', 'librcl.', 'libcontroller_manager', 'libcontroller_interface', 'libhardware_interface',
            'librmw_', 'libisaac_pd_chain', 'librl_quadruped_controller', 'libcontroller_common', 'libtorch',
            'libjoint_trajectory_controller')
    out = {}
    try:
        for line in open('/proc/self/maps'):
            path = line.split()[-1] if line.strip() else ''
            name = os.path.basename(path)
            if path.startswith('/') and any(name.startswith(k) for k in keys):
                out[name] = os.path.dirname(path)
    except OSError as e:
        out['error'] = str(e)
    return out


def update(n=1):
    for _ in range(n):
        simulation_app.update()


def setup_frames(stage, cfg, out, world, res):
    """D1 demo video (bridge.yaml frames): the chase camera, Replicator on it, ChaseFrames deciding when."""
    import chase_frames
    import frame_capture
    s = chase_frames.settings(cfg)
    d = Path(cfg.get('dir') or (out / 'frames'))
    d.mkdir(parents=True, exist_ok=True)
    path = frame_capture.define_camera(stage, cfg.get('camera_prim') or '/World/Cameras/demo_chase', cfg)
    cap = frame_capture.Replicator(d, path, (s['width'], s['height_px']))
    if not cap.ok:
        raise RuntimeError(f'frames: Replicator setup failed\n{cap.error}')
    chase = chase_frames.ChaseFrames(
        cfg, set_camera=lambda xyz, wxyz: frame_capture.set_camera_pose(stage, path, xyz, wxyz), capture=cap.capture)
    res['frames_dir'] = str(d)
    log(f'frames: {path} every {s["every_s"]} sim s from {s["start_s"]} s into {d} ({s["width"]} x {s["height_px"]})')
    return chase, cap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-sim-s', type=float, default=None, help='stop after this much sim time (tests)')
    ap.add_argument('--render-sync', action='store_true', help='author held-item poses in USD (videos)')
    ap.add_argument('--status-every-s', type=float, default=10.0)
    a, _ = ap.parse_known_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    res = {'stage': a.stage, 'app_start_s': round(time.time() - T0, 2), 'ok': False}
    loop = None
    chase = capturer = None                 # D1 demo frames (bridge.yaml frames.enabled)
    t_sim = 0.0
    w0 = time.time()
    try:
        meta = json.loads(Path(a.stage + '.json').read_text())
        bridge = d1_stage.cc.load_bridge(d1_stage.BRIDGE_YAML)
        res['bridge_overrides'] = bridge.get('overrides')
        bridge['controllers']['mode'] = meta['mode']
        manifest = yaml.safe_load(Path(meta['manifest']).read_text())
        sensors = yaml.safe_load((REPO / 'config' / 'sensors.yaml').read_text())
        if bridge['camera']['enabled']:
            raise NotImplementedError('camera:=on is not built yet (D1-3); bridge.yaml camera.enabled: false')
        fr_cfg = bridge.get('frames') or {}
        frames_on = bool(fr_cfg.get('enabled'))
        robot_cfg = robot_model.load_robot_cfg()
        r = robot_cfg['robot']
        urdf = robot_model.Urdf(robot_model.laptop_dir(robot_cfg) / robot_cfg['urdf_import']['urdf'])

        # controller config generated from Gazebo's files (controllers_config.py) + the IMU overlay
        ctrl = d1_stage.controller_config(bridge, manifest.get('variant', 'custom'))
        ctrl_path = out / 'controllers.yaml'
        ctrl_path.write_text(yaml.safe_dump(ctrl, sort_keys=False))
        imu_name = bridge['imu']['prim_name']
        overlay = out / 'imu_overlay.urdf'
        overlay.write_text(cc.imu_overlay_urdf('beach_robot', imu_name))

        res['extensions'] = {}
        for ext in ('isaacsim.ros2.core', 'isaacsim.ros2.bridge', 'isaacsim.ros2.control'):
            res['extensions'][ext] = str(app_utils.enable_extension(ext))
        update()
        import rclpy  # Isaac's bundled rclpy (enable the bridge first: the 6.2 examples)
        from isaacsim.ros2.control import Ros2ControlManager
        from isaacsim.ros2.control.bindings import _isaacsim_ros2_control as backend

        t = time.time()
        ok, stage = stage_utils.open_stage(str(Path(a.stage).resolve()))
        if not ok:
            raise RuntimeError(f'open_stage failed: {a.stage}')
        while stage_utils.is_stage_loading():
            update()
        res['stage_open_s'] = round(time.time() - t, 2)
        robot = meta['robot_prim']
        body = find(stage, robot, name=r['body_link'], api=UsdPhysics.RigidBodyAPI)
        grip = find(stage, robot, name=r['gripper_link'], api=UsdPhysics.RigidBodyAPI)
        imu_link = find(stage, robot, name='imu_link')
        res['paths'] = {'body': body, 'gripper': grip, 'imu_link': imu_link,
                        'articulation_root': find(stage, robot, api=UsdPhysics.ArticulationRootAPI)}
        if not all(res['paths'].values()):
            raise RuntimeError(f'robot prims not found: {res["paths"]}')

        from isaacsim.sensors.experimental.physics import IMU, IMUSensor
        imu = IMUSensor(IMU.create(f'{imu_link}/{imu_name}', translations=np.array([[0.0, 0.0, 0.0]])))

        dt = 1.0 / float(bridge['physics_hz'])
        SimulationManager.set_physics_dt(dt)            # before play (6.2 raises while playing; D0)
        import isaac_settings                           # D1-2: no PhysX -> USD write-back (bridge.yaml physics)
        res['carb_physics'] = isaac_settings.apply(bridge.get('physics', {}))
        if not rclpy.ok():
            try:   # rclpy's own SIGINT handler would shut the context down before result.json is written
                from rclpy.signals import SignalHandlerOptions
                rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
            except (ImportError, TypeError):
                rclpy.init()
        signal.signal(signal.SIGTERM, on_signal)        # ours, after rclpy's (stop_sim.sh: TERM; launch: INT)
        signal.signal(signal.SIGINT, on_signal)
        node = rclpy.create_node('isaac_app')
        app_utils.play()
        update(5)
        n = 0
        while not backend.is_ready() and n < 600:
            update()
            n += 1
        res['backend_ready_updates'] = n
        if not backend.is_ready():
            raise RuntimeError('isaacsim.ros2.control backend not ready after 600 updates')
        import omni.timeline                            # as render_check.py (D0a)
        omni.timeline.get_timeline_interface().pause()
        update(2)
        # Isaac 6.2's URDF pruning cuts our fixed arm / finger mounts (D1-1): ours instead (urdf_prune.py)
        import urdf_prune
        from isaacsim.ros2.control import urdf_synth
        urdf_prune.install(urdf_synth)
        res['urdf_prune'] = 'sim/isaac/urdf_prune.py'
        rc = Ros2ControlManager.setup(robot, str(ctrl_path), urdf_path=str(overlay),
                                      publish_robot_description=False, use_sim_time=True)
        res['ros2_control_setup'] = rc
        log(f'controller manager set up on {robot} (rc {rc}); config {ctrl_path}')
        app_utils.play()

        from isaacsim.core.experimental.prims import RigidPrim
        objects = meta['objects']
        dynamic = {k: p for k, p in objects.items() if stage.GetPrimAtPath(p).HasAPI(UsdPhysics.RigidBodyAPI)}
        static = {k: p for k, p in objects.items() if k not in dynamic}
        sizes = {o['id']: o['size'] for o in manifest['objects']}
        world = isaac_world.IsaacWorld(
            stage, RigidPrim, imu, body, grip, dynamic, static, sizes,
            urdf.fixed_transform(r['body_link'], r['root_link']),
            urdf.fixed_transform(r['gripper_link'], r['tcp_link']),
            urdf.fixed_transform(r['gripper_link'], r['tips_link']), r['gripper_link'],
            person_prim=meta.get('person_prim'), held_collides=bool(bridge['attach']['held_collides']),
            render_sync=a.render_sync or frames_on, logger=log)   # frames: the held item must render (D1-1: usd)
        loop = bridge_loop.BridgeLoop(node, world, bridge, manifest, sensors, clock_backend='rclpy')
        chase, capturer = setup_frames(stage, fr_cfg, out, world, res) if frames_on else (None, None)
        res['dynamic_items'], res['static_objects'] = len(dynamic), len(static)
        holder = None
        hold_m = (bridge.get('probe') or {}).get('hold_base_m')
        if hold_m is not None:                  # D1 probe P3: the root held in the air, the legs hang
            from isaacsim.core.experimental.prims import Articulation
            art = Articulation(meta['articulation_root'])
            hp, hq = probe_logic.hold_pose(meta['spawn'], hold_m)
            hp, hq = np.asarray(hp, np.float32)[None, :], np.asarray(hq, np.float32)[None, :]
            z3 = np.zeros((1, 3), np.float32)

            def holder():
                art.set_world_poses(hp, hq)
                art.set_velocities(z3, z3)
            res['hold_base'] = {'root': meta['articulation_root'], 'xyz': hp[0].tolist(), 'wxyz': hq[0].tolist()}
            log(f'probe: holding the root at {res["hold_base"]["xyz"]} (probe.hold_base_m {hold_m})')
        log(f'ready: {len(dynamic)} items, {len(static)} static objects, mode {meta["mode"]}; '
            f'waiting for the attach server before stepping')
        while not loop.ready and STOP['signal'] is None:
            rclpy.spin_once(node, timeout_sec=0.05)
        res['wait_for_attach_server_s'] = round(time.time() - T0, 2)
        log('stepping')

        w0 = time.time()
        last_status, steps = w0, 0
        spent = {'spin': 0.0, 'physics': 0.0, 'bridge': 0.0}   # wall s per part of the loop (D1-1: RTF 0.051)
        pc = time.perf_counter
        while STOP['signal'] is None and (a.max_sim_s is None or t_sim < a.max_sim_s):
            t0 = pc()
            rclpy.spin_once(node, timeout_sec=0.0)
            t1 = pc()
            if holder is not None:
                holder()
            SimulationManager.step(steps=1)        # physics + the in-process controller manager
            t2 = pc()
            steps += 1
            t_sim = steps * dt
            loop.step(t_sim)
            if chase is not None and chase.due(t_sim):   # D1 demo video: never in a measured run
                chase.step(t_sim, lambda: world.base_odometry()[:2])
            t3 = pc()
            spent['spin'] += t1 - t0
            spent['physics'] += t2 - t1
            spent['bridge'] += t3 - t2
            res['loop_ms'] = {k: round(1000.0 * v / steps, 3) for k, v in spent.items()}
            now = time.time()
            if now - last_status >= a.status_every_s:
                rtf = t_sim / max(now - w0, 1e-9)
                st = {'sim_t': round(t_sim, 3), 'wall_s': round(now - w0, 1), 'rtf': round(rtf, 4),
                      'loop_ms': res['loop_ms'], 'counts': loop.counts, 'held': sorted(world.held)}
                (out / 'status.json').write_text(json.dumps(st))
                log(f"sim {t_sim:.1f} s, RTF {rtf:.3f}, held {st['held']}")
                last_status = now
        res['ok'] = True
        res['stopped_by'] = f'signal {STOP["signal"]}' if STOP['signal'] else 'max_sim_s'
        res['stepping_wall_s'] = round(time.time() - w0, 2)
        res['rtf'] = round(t_sim / max(time.time() - w0, 1e-9), 4)
    except KeyboardInterrupt:             # SIGINT through Python's default handler (launch shutdown): a stop
        res['ok'] = loop is not None and loop.ready
        res['stopped_by'] = 'KeyboardInterrupt'
        res['rtf'] = round(t_sim / max(time.time() - w0, 1e-9), 4)
    except Exception:
        res['exception'] = traceback.format_exc()
        log(res['exception'])
    res['sim_s'] = round(t_sim, 3)
    res['ros_env'] = {k: os.environ.get(k) for k in ('ROS_DISTRO', 'RMW_IMPLEMENTATION', 'LD_LIBRARY_PATH',
                                                     'AMENT_PREFIX_PATH', 'PYTHONPATH')}
    res['loaded_libs'] = loaded_ros_libs()
    if loop is not None:
        res['counts'] = loop.counts
    if chase is not None:
        capturer.finish()
        res['frames'] = dict(chase.summary(), replicator_errors=capturer.errors,
                             stopped=not capturer.ok)
        try:                                     # rgb_NNNN.png -> sim time, for demo_video.py
            (Path(res['frames_dir']) / 'frame_times.json').write_text(json.dumps(chase.frames))
        except (OSError, KeyError) as e:
            res['frames']['times_error'] = str(e)
    res['total_s'] = round(time.time() - T0, 2)
    (out / 'result.json').write_text(json.dumps(res, indent=2, default=str))
    log(json.dumps({k: res.get(k) for k in ('ok', 'sim_s', 'rtf', 'stopped_by', 'total_s')}))
    simulation_app.close()
    os._exit(0)


if __name__ == '__main__':
    main()
