#!/usr/bin/env python3
"""isaac_app.py end to end on stub Isaac (app_stub_runner.py): builds a run stage for seed 3 with a
stand-in robot (the URDF's joint names, trunk / gripper / imu_link prims), runs the app for 2 s of sim
time, plays the attach server's part ("states", one attach), and checks what the app published and wrote.

    python3 check_app_stub.py --laptop /laptop        (needs ~/d0_from_laptop mounted, scene_3 manifest)
Exit 0 = pass.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import rclpy
import yaml
from nav_msgs.msg import Odometry
from rclpy.qos import DurabilityPolicy, QoSProfile
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage

HERE = Path(__file__).resolve().parent
ISAAC = HERE.parents[1]
REPO = ISAAC.parents[1]
sys.path.insert(0, str(ISAAC))


def standin_robot(path, urdf):
    from pxr import UsdGeom, UsdPhysics
    stage = __import__('pxr').Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, '/beach_robot')
    stage.SetDefaultPrim(root.GetPrim())
    for link, rigid in (('base_link', True), ('trunk', True), ('arm_gripper_bar_link', True), ('imu_link', False)):
        x = UsdGeom.Xform.Define(stage, f'/beach_robot/Geometry/{link}')
        if rigid:
            UsdPhysics.RigidBodyAPI.Apply(x.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath('/beach_robot/Geometry/base_link'))
    for n in urdf.movable():
        kind = UsdPhysics.PrismaticJoint if urdf.joints[n]['type'] == 'prismatic' else UsdPhysics.RevoluteJoint
        kind.Define(stage, f'/beach_robot/Physics/{n}')
    stage.GetRootLayer().Save()


def order_of(calls, name):
    return [c[0] for c in calls['calls']].index(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--laptop', required=True)
    ap.add_argument('--work', default='/tmp/app_stub')
    a = ap.parse_args()
    os.environ['BEACH_D0_LAPTOP_DIR'] = a.laptop
    import d1_stage
    import robot_model
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    cfg = robot_model.load_robot_cfg()
    urdf = robot_model.Urdf(robot_model.laptop_dir(cfg) / cfg['urdf_import']['urdf'])
    standin_robot(work / 'robot.usda', urdf)
    manifest = REPO / 'sim' / 'gazebo' / 'worlds' / 'generated' / 'scene_3.manifest.yaml'
    stage, meta = d1_stage.build(3, work / 'robot.usda', manifest, work / 'run' / 'd1_3.usda', urdf=urdf)
    out = work / 'app'
    # the run holds the root (D1 probe P3, probe.hold_base_m): the hold must not change anything else checked here
    env = dict(os.environ, BEACH_BRIDGE_OVERRIDES=json.dumps({'probe': {'hold_base_m': 0.25}}))
    app = subprocess.Popen([sys.executable, str(HERE / 'app_stub_runner.py'), '--stage', str(stage), '--out', str(out),
                            '--max-sim-s', '2.0', '--status-every-s', '0.05'],
                           stdout=open(work / 'app.log', 'w'), stderr=subprocess.STDOUT, env=env)
    rclpy.init()
    n = rclpy.create_node('check_app')
    got = {k: [] for k in ('/clock', '/sim/clock_throttled', '/sim/ground_truth/pose', '/sim/isaac/item_poses', '/imu')}
    states = []
    for topic, cls in (('/clock', Clock), ('/sim/clock_throttled', Clock), ('/sim/ground_truth/pose', Odometry),
                       ('/sim/isaac/item_poses', TFMessage), ('/imu', Imu)):
        n.create_subscription(cls, topic, lambda m, t=topic: got[t].append(m), 100)
    n.create_subscription(String, '/sim/isaac/attach_state', lambda m: states.append(m.data),
                          QoSProfile(depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    cmd = n.create_publisher(String, '/sim/isaac/attach_cmd', 10)
    m = yaml.safe_load(manifest.read_text())
    item = m['attach_items'][0]
    sent_attach = False
    t0 = time.time()
    while app.poll() is None and time.time() - t0 < 180:
        if not got['/clock']:
            cmd.publish(String(data='states'))           # the attach server's startup request
        elif not sent_attach:
            cmd.publish(String(data=f'attach {item}'))
            sent_attach = True
        rclpy.spin_once(n, timeout_sec=0.1)
    for _ in range(20):
        rclpy.spin_once(n, timeout_sec=0.05)
    fails = []

    def check(name, ok, detail=''):
        print(('PASS ' if ok else 'FAIL ') + name + (f': {detail}' if detail else ''), flush=True)
        if not ok:
            fails.append(name)

    check('app exited', app.poll() is not None, f'rc {app.poll()}')
    res = json.loads((out / 'result.json').read_text()) if (out / 'result.json').is_file() else {}
    check('result ok', res.get('ok') is True, res.get('exception', '')[-400:] if res else 'no result.json')
    check('our URDF pruning installed (D1-1)', res.get('urdf_prune') == 'sim/isaac/urdf_prune.py', str(res.get('urdf_prune')))
    check('loop timing per part', set(res.get('loop_ms') or {}) == {'spin', 'physics', 'bridge'}, str(res.get('loop_ms')))
    check('sim time 2 s', abs(res.get('sim_s', 0) - 2.0) < 1e-6, str(res.get('sim_s')))
    calls = json.loads((out / 'stub_calls.json').read_text())
    sets = {c[1]: c[2] for c in calls['calls'] if c[0] == 'carb.set'}
    # bridge.yaml usd_writeback: true since 2026-11-25 (with it off the IMU's orientation stayed identity): Kit's
    # defaults, so the app sets no write-back flag; a run with usd_writeback false sets them before play
    check('PhysX -> USD write-back left on (IMU, 2026-11-25)', '/physics/updateToUsd' not in sets, str(sets))
    if sets:
        check('carb set before play', order_of(calls, 'carb.set') < order_of(calls, 'play'))
    setup = [c for c in calls['calls'] if c[0] == 'Ros2ControlManager.setup']
    check('controller manager set up once', len(setup) == 1, str(setup))
    if setup:
        _, prim, ctrl, overlay, pub_desc, sim_time = setup[0]
        check('setup on the robot prim', prim == meta['robot_prim'], prim)
        check('publish_robot_description off, use_sim_time on', pub_desc is False and sim_time is True)
        c = yaml.safe_load(Path(ctrl).read_text())
        check('controllers yaml has the chain', 'isaac_pd_chain' in c and c['rl_robot_lab_controller']
              ['ros__parameters']['command_prefix'] == 'isaac_pd_chain')
        check('overlay has imu_sensor', 'sensor name="imu_sensor"' in Path(overlay).read_text())
    order = [c[0] for c in calls['calls']]
    check('dt set before play', order.index('set_physics_dt') < order.index('play'))
    check('pause before setup', order.index('timeline.pause') < order.index('Ros2ControlManager.setup'))
    check('imu under imu_link', any(c[0] == 'IMU.create' and c[1].endswith('/imu_link/imu_sensor') for c in calls['calls']))
    check('physics steps = 2 s', calls['steps'] == 2000, str(calls['steps']))
    holds = [c for c in calls['calls'] if c[0] == 'Articulation.set_world_poses']
    check('probe hold: root set before every physics step', len(holds) == calls['steps'] and holds[0][2] == 0,
          f'{len(holds)} holds')
    if holds:
        check('probe hold: spawn + 0.25 m', abs(holds[0][1][2] - (meta['spawn'][2] + 0.25)) < 1e-4, str(holds[0][1]))
    check('probe hold in result.json', bool(res.get('hold_base')), str(res.get('hold_base')))
    clocks = [c.clock.sec + c.clock.nanosec * 1e-9 for c in got['/clock']]
    check('/clock every step from ~0', len(clocks) > 1500 and clocks[0] < 0.01 and clocks[-1] > 1.99,
          f'{len(clocks)} msgs, {clocks[:1]} .. {clocks[-1:]}')
    for t in ('/sim/clock_throttled', '/sim/ground_truth/pose', '/sim/isaac/item_poses', '/imu'):
        check(f'{t} published', len(got[t]) > 0, str(len(got[t])))
    if got['/sim/isaac/item_poses']:
        ids = sorted(tr.child_frame_id for tr in got['/sim/isaac/item_poses'][-1].transforms)
        check('item poses = manifest objects', ids == sorted(o['id'] for o in m['objects']), f'{len(ids)}')
    check('attach state replies', f'{item} attached' in states and f'{item} detached' in states, str(states[:3]))
    log = (work / 'app.log').read_text()
    check('status line', 'isaac_app: sim ' in log)
    check('no traceback', 'Traceback' not in log)
    print('APP STUB TEST: ' + ('PASS' if not fails else 'FAIL ' + ', '.join(fails)), flush=True)
    if fails:
        print(log[-3000:])
    n.destroy_node()
    rclpy.shutdown()
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
