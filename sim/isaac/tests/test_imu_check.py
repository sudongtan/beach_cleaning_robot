"""imu_check.py: a frozen IMU (identity orientation, specific force fixed on +z: the 2026-11-25 GPU session)
fails once the robot tilts; an IMU that turns with the body passes."""

import math
import sys

from conftest import ISAAC

sys.path.insert(0, str(ISAAC / 'tools'))
import imu_check as ic  # noqa: E402


def _roll(deg):
    h = math.radians(deg) / 2
    return (math.sin(h), 0.0, 0.0, math.cos(h))          # x, y, z, w about body x


def _walk(frozen):
    gt, imu = [], []
    for k in range(200):
        t = k * 0.05
        roll = 0.0 if t < 5 else min(90.0, (t - 5) * 40)  # stands, then falls onto its side
        gt.append((t, roll))
        if frozen:
            imu.append((t, (0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 9.81)))
        else:
            r = math.radians(roll)
            imu.append((t, _roll(roll), (0.0, 9.81 * math.sin(r), 9.81 * math.cos(r))))
    return gt, imu


def test_frozen_imu_fails():
    gt, imu = _walk(frozen=True)
    res = ic.compare(gt, imu)
    assert not res['ok'] and res['orientation_err_max_deg'] >= 89 and res['accel_err_p90_deg'] >= 30


def test_live_imu_passes():
    gt, imu = _walk(frozen=False)
    res = ic.compare(gt, imu)
    assert res['ok'] and res['orientation_err_max_deg'] < 0.5


def test_tilts():
    assert ic.tilt_from_quat(*_roll(30)) == __import__('pytest').approx(30)
    assert ic.tilt_from_accel(0, 9.81 * math.sin(math.radians(30)), 9.81 * math.cos(math.radians(30))) == \
        __import__('pytest').approx(30)


def test_no_samples():
    assert not ic.compare([], [])['ok']
