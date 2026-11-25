"""D1 probe pass rules (notes/briefs/D1_probes.md §2): each judge passes the healthy case and fails the
defect seen on 2026-11-25 (frozen IMU, oscillating arm, leaning robot)."""

import math
import sys

import numpy as np
import pytest

from conftest import ISAAC

sys.path.insert(0, str(ISAAC))
import probe_logic as pl  # noqa: E402


def _rows(frozen):
    rows = []
    for axis, deg in (('roll', 0), ('roll', 30), ('roll', 90), ('pitch', 30)):
        body = pl.quat_axis_deg(axis, deg)
        r = math.radians(deg)
        up = (0.0, 9.81 * math.sin(r), 9.81 * math.cos(r)) if axis == 'roll' else (-9.81 * math.sin(r), 0.0, 9.81 * math.cos(r))
        rows.append({'axis': axis, 'deg': deg, 'body_wxyz': body, 'valid': True,
                     'imu_wxyz': [1, 0, 0, 0] if frozen else body, 'accel': (0, 0, 9.81) if frozen else up})
    return rows


def test_imu_live_passes_frozen_fails():
    ok, d = pl.judge_imu(_rows(False))
    assert ok and all(r['err_orientation'] < 0.1 for r in d['rows'])
    ok, d = pl.judge_imu(_rows(True))
    assert not ok and d['rows'][0]['ok'] and not d['rows'][2]['ok']      # 0 deg looks fine, 90 deg doesn't
    assert pl.judge_imu([dict(_rows(False)[1], valid=False)])[0] is False
    assert pl.judge_imu([])[0] is False


def test_quat_and_tilts():
    assert pl.tilt_wxyz(pl.quat_axis_deg('pitch', 45)) == pytest.approx(45)
    assert pl.tilt_accel((0, 9.81, 0)) == pytest.approx(90)


def test_timing():
    t = np.arange(0, 10, 0.001)
    ok, d = pl.judge_timing(t, leg_period=0.005, leg_expected_s=0.005)
    assert ok and d['median_ms'] == pytest.approx(1.0)
    skips = np.delete(t, np.arange(0, len(t), 3))                       # every third cycle missing
    assert not pl.judge_timing(skips)[0]
    assert not pl.judge_timing(t, leg_period=0.001, leg_expected_s=0.005)[0]   # policy at 1 kHz, not 200 Hz
    ok, d = pl.judge_timing(t, leg_expected_s=0.005)
    assert ok and d['leg_period_ms'] is None                            # not in the statistics: reported only
    assert not pl.judge_timing([0.0, 0.001])[0]


def _step(osc):
    t = np.arange(0, 3, 0.001)
    q = np.where(t < 1.0, 0.2 * t, 0.2)
    if osc:
        q = q + 0.1 * np.sin(2 * np.pi * 8 * t) * (t > 1.0)
    dq = np.gradient(q, t)
    return t, q, dq


def test_arm_step():
    t, q, dq = _step(False)
    ok, d = pl.judge_arm_step(t, q, dq, goal=0.2, t_end=1.0, success=True)
    assert ok and d['err_rad'] < 1e-6
    t, q, dq = _step(True)
    assert not pl.judge_arm_step(t, q, dq, goal=0.2, t_end=1.0, success=True)[0]
    t, q, dq = _step(False)
    assert not pl.judge_arm_step(t, q, dq, goal=0.2, t_end=1.0, success=False)[0]   # JTC aborted
    assert not pl.judge_arm_step(t[:1200], q[:1200], dq[:1200], goal=0.2, t_end=1.0, success=True)[0]


def test_standing_and_gait():
    assert pl.judge_standing(0.9, 0.293, 0.292)[0]
    assert not pl.judge_standing(9.3, 0.293, 0.292)[0]                   # 2026-11-25 Isaac stand
    assert not pl.judge_standing(None, 0.293, 0.292)[0]
    assert pl.judge_gait(4.2)[0] and not pl.judge_gait(5.7)[0] and not pl.judge_gait(None)[0]


class FakeImuIO:
    """A held body; the IMU either follows it (healthy) or keeps its first reading (the 2026-11-25 defect)."""

    def __init__(self, frozen):
        self.frozen, self.q, self.steps, self.first = frozen, [1, 0, 0, 0], 0, None

    def hold_root(self, xyz, wxyz):
        self.q = list(wxyz)

    def step(self):
        self.steps += 1

    def body_wxyz(self):
        return self.q

    def imu(self):
        w, x, y, z = self.q
        up = (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y))   # world z in the body frame
        reading = (list(self.q), tuple(9.81 * v for v in up), True)
        if self.frozen:
            self.first = self.first or ([1, 0, 0, 0], (0.0, 0.0, 9.81), True)
            return self.first
        return reading


def test_imu_probe_sequence():
    io = FakeImuIO(frozen=False)
    rows = pl.run_imu_probe(io, (0, 0, 1), hold_steps=3)
    assert len(rows) == len(pl.IMU_ANGLES) and io.steps == 3 * len(pl.IMU_ANGLES)
    assert pl.judge_imu(rows)[0]
    yaw = pl.quat_axis_deg('roll', 0)
    rows = pl.run_imu_probe(FakeImuIO(frozen=False), (0, 0, 1), yaw_wxyz=[math.cos(0.3), 0, 0, math.sin(0.3)], hold_steps=1)
    assert pl.judge_imu(rows)[0]                                          # tilt is yaw-independent
    assert not pl.judge_imu(pl.run_imu_probe(FakeImuIO(frozen=True), (0, 0, 1), hold_steps=1))[0]
    assert yaw == [1.0, 0.0, 0.0, 0.0]


def test_hold_pose():
    xyz, q = pl.hold_pose((1.0, 2.0, 0.3, math.pi / 2), 0.25)
    assert xyz == pytest.approx((1.0, 2.0, 0.55)) and pl.tilt_wxyz(q) == pytest.approx(0.0, abs=1e-9)
    assert q == pytest.approx((math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)))


def test_bridge_probe_hold_off_by_default():
    import yaml
    b = yaml.safe_load((ISAAC.parents[1] / 'packages' / 'sim_bridge_isaac' / 'config' / 'bridge.yaml').read_text())
    assert b['probe']['hold_base_m'] is None


def test_arm_probe_step_direction():
    """P3 steps each joint toward ground_front (the A0 collision-checked move from rest); + where equal."""
    sys.path.insert(0, str(ISAAC / 'probes'))
    import arm_probe
    rest = [0.0, -1.38, 1.49, 0.0, 0.81, 0.0]
    ground = dict(zip(arm_probe.ARM, [0.0, 1.535, -0.395, 0.0, 0.43, 0.0]))
    t = arm_probe.step_targets(dict(zip(arm_probe.ARM, rest)), ground, 0.2)
    assert t == pytest.approx({'arm_waist': 0.2, 'arm_shoulder': -1.18, 'arm_elbow': 1.29, 'arm_forearm_roll': 0.2,
                               'arm_wrist_angle': 0.61, 'arm_wrist_rotate': 0.2})


def test_timing_probe_leg_period_from_statistics():
    """Names and units measured on a real 1 kHz manager (run_probe_test.sh): Hz. The ratio to the hardware's read
    cycle makes the result independent of the clock ros2_control measures with."""
    sys.path.insert(0, str(ISAAC / 'probes'))
    import timing_probe as tp
    sim = {'mock.stats/read_cycle/periodicity/average': 1000.0, 'rl_robot_lab_controller.stats/periodicity/average': 200.0}
    wall = {'mock.stats/read_cycle/periodicity/average': 200.0, 'rl_robot_lab_controller.stats/periodicity/average': 40.0}
    assert tp.leg_period_s(sim, 'rl_robot_lab_controller', 1000.0) == pytest.approx(0.005)
    assert tp.leg_period_s(wall, 'rl_robot_lab_controller', 1000.0) == pytest.approx(0.005)   # RTF 0.2, wall clock
    assert tp.leg_period_s({}, 'rl_robot_lab_controller', 1000.0) is None
    assert tp.stat(sim, 'rl_robot') is None                                          # whole entity name only


def _sway(n=200, amp_deg=0.6):
    return [pl.quat_axis_deg('roll', amp_deg * math.sin(k / 10.0)) for k in range(n)]


def test_health():
    js = np.arange(0, 20, 0.001)
    gt = _sway()
    ok, d = pl.judge_health(gt, gt, js, 0)
    assert ok and not d['imu_frozen']
    ok, d = pl.judge_health(gt, [[1.0, 0, 0, 0]] * 200, js, 0)          # 2026-11-25: frozen, upright
    assert not ok and d['imu_frozen'] and d['tilt_err_max_deg'] < 3    # the tilt alone would have passed
    lean = [pl.quat_axis_deg('roll', 9.0)] * 200                        # leaning 9 deg, IMU says level
    assert not pl.judge_health(lean, _sway(amp_deg=0.0001), js, 0)[0]
    assert not pl.judge_health(gt, gt, js, 49140)[0]                    # the kinematic-velocity error flood
    assert not pl.judge_health(gt, gt, np.delete(js, np.arange(0, len(js), 3)), 0)[0]
    assert not pl.judge_health(gt[:3], gt, js, 0)[0]
