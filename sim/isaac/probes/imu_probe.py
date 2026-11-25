# REQUIRES_GPU
"""P1 (notes/briefs/D1_probes.md): does Isaac's IMU report the body's tilt? No ROS, no controllers.

    /isaac-sim/python.sh sim/isaac/probes/imu_probe.py --stage RUN/d1_101.usda --out DIR [--writeback on|off]

Opens the run stage d1_stage.py built (the IMU sits where it sits in a real run: IMU.create under imu_link,
as isaac_app.py), turns gravity off on the robot's bodies (probe_stage.gravity_off), applies bridge.yaml's
physics settings with usd_writeback from --writeback, plays, and holds the articulation root 0.6 m above the
spawn at the angles of probe_logic.IMU_ANGLES (probe_logic.run_imu_probe). Writes DIR/result.json with the
rows and the verdict (probe_logic.judge_imu). Prediction (decisions 2026-11-25 "IMU"): on passes, off fails.
APIs as isaac_app.py / run_d0.py (tag v6.2.0): Articulation.set_world_poses / set_velocities /
set_dof_velocities, RigidPrim.get_world_poses (wxyz), IMUSensor.get_data / get_sensor_reading().is_valid.
"""

import argparse
import json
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
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from pxr import Usd, UsdPhysics  # noqa: E402

HERE = Path(__file__).resolve().parent
ISAAC = HERE.parent
sys.path.insert(0, str(ISAAC))
sys.path.insert(0, str(ISAAC.parents[1] / 'packages' / 'sim_bridge_isaac'))
import isaac_settings  # noqa: E402
import probe_logic  # noqa: E402
import probe_stage  # noqa: E402
from sim_bridge_isaac import controllers_config as cc  # noqa: E402

BRIDGE_YAML = ISAAC.parents[1] / 'packages' / 'sim_bridge_isaac' / 'config' / 'bridge.yaml'


def np_(a):
    return a.numpy() if hasattr(a, 'numpy') else np.asarray(a)


def find(stage, root, name=None, api=None):
    for p in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if (name is None or p.GetName() == name) and (api is None or p.HasAPI(api)):
            return str(p.GetPath())
    return None


class IsaacImuIO:
    def __init__(self, root, body, imu):
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        self.art, self.body, self.imu_sensor = Articulation(root), RigidPrim(body), imu
        self.n_dof = len(self.art.dof_names)

    def hold_root(self, xyz, wxyz):
        self.art.set_world_poses(np.asarray(xyz, np.float32)[None, :], np.asarray(wxyz, np.float32)[None, :])
        self.art.set_velocities(np.zeros((1, 3), np.float32), np.zeros((1, 3), np.float32))
        self.art.set_dof_velocities(np.zeros((1, self.n_dof), np.float32))

    def step(self):
        SimulationManager.step(steps=1)

    def body_wxyz(self):
        _, q = self.body.get_world_poses()
        return np_(q)[0].astype(float)

    def imu(self):
        d = self.imu_sensor.get_data(read_gravity=True)
        valid = bool(getattr(self.imu_sensor.get_sensor_reading(read_gravity=True), 'is_valid', False))
        return (np_(d['orientation']).reshape(-1)[:4].astype(float), np_(d['linear_acceleration']).reshape(-1)[:3].astype(float),
                valid)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--stage', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--writeback', choices=['on', 'off'], default='on')
    ap.add_argument('--hold-steps', type=int, default=500)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {'stage': a.stage, 'writeback': a.writeback, 'ok': False}
    try:
        meta = json.loads(Path(a.stage + '.json').read_text())
        bridge = cc.load_bridge(BRIDGE_YAML)
        ok, stage = stage_utils.open_stage(str(Path(a.stage).resolve()))
        robot = meta['robot_prim']
        res['gravity_off_bodies'] = probe_stage.gravity_off(stage, robot)
        body = find(stage, robot, name=bridge.get('probe_body', 'trunk'), api=UsdPhysics.RigidBodyAPI)
        imu_link = find(stage, robot, name='imu_link')
        res['paths'] = {'body': body, 'imu_link': imu_link, 'root': meta['articulation_root']}
        from isaacsim.sensors.experimental.physics import IMU, IMUSensor
        imu = IMUSensor(IMU.create(f"{imu_link}/{bridge['imu']['prim_name']}", translations=np.array([[0.0, 0.0, 0.0]])))
        SimulationManager.set_physics_dt(1.0 / float(bridge['physics_hz']))
        res['carb_physics'] = isaac_settings.apply(dict(bridge.get('physics', {}), usd_writeback=a.writeback == 'on'))
        app_utils.play()
        simulation_app.update()
        io = IsaacImuIO(meta['articulation_root'], body, imu)
        x, y, z, yaw = meta['spawn']
        import math
        yaw_q = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        rows = probe_logic.run_imu_probe(io, (x, y, z + 0.6), yaw_q, hold_steps=a.hold_steps)
        res['rows'] = rows
        res['pass'], res['judge'] = probe_logic.judge_imu(rows)
        res['ok'] = True
    except Exception:
        res['exception'] = traceback.format_exc()
    res['total_s'] = round(time.time() - T0, 1)
    (out / 'result.json').write_text(json.dumps(res, indent=1))
    print(f"P1 IMU (writeback {a.writeback}): {'PASS' if res.get('pass') else 'FAIL'} "
          f"{json.dumps(res.get('judge', res.get('exception', ''))[-3000:] if not res.get('pass') else '')}")
    simulation_app.close()


if __name__ == '__main__':
    main()
