"""probe_session.py on the real 2026-11-25 GPU files: P0 passes (step A: six controllers, 20 joints), P4-P6 fail
for the defects found that day (leaning stand + frozen IMU, fast walk, arm never placing the item)."""

import json
import shutil
import sys
from pathlib import Path

import pytest

from conftest import ISAAC

sys.path.insert(0, str(ISAAC / 'tools'))
import probe_session as ps  # noqa: E402

REPO = ISAAC.parents[1]
FINAL = REPO / 'results' / 'd1' / 'd1_rest_final'
RAW = REPO / 'results' / 'd1' / 'd1_rest' / 'd1_2'
GZ = Path.home() / 'd0_from_laptop' / 'c7' / 'seed3' / 'summary.yaml'


def test_p0_on_step_a():
    ok, d = ps.p0('unused', d1=FINAL / 'stepA')
    assert ok and d['controllers_active'] == 6 and d['joints_claimed'] == 20     # chain mode (2026-11-25):
    assert d['hardware_claims'] == {'effort': 20, 'position': 0}                 # every joint on effort


@pytest.mark.skipif(not RAW.is_dir() or not GZ.is_file(), reason='raw 2026-11-25 downloads / laptop files')
def test_p4_p5_fail_on_the_2026_11_25_walk(tmp_path):
    d = tmp_path / 'p45' / 'walk_seed3_c7_rate'
    d.mkdir(parents=True)
    for f in ('test.log', 'summary.yaml'):
        shutil.copy(RAW / 'walk_seed3_default' / f, d / f)
    (d / 'imu_check.log').write_text('FAIL IMU /imu: ...\nIMU FAIL\n')                 # what imu_check said that day
    (d / 'health.json').write_text(json.dumps({'pass': False, 'imu_frozen': True}))
    (d / 'gait.json').write_text(json.dumps({'thigh_mean': {'freq_hz': 4.49}}))        # bag_gait on that bag
    ok, det = ps.p4(tmp_path, gz_summary=GZ)
    assert not ok and det['tilt_deg'] > 3 and det['imu_check'] is False
    ok, det = ps.p5(tmp_path, gz_summary=GZ)
    assert not ok and det['walk_compare'][-1] == 'FAIL'                               # +42 % speed


def test_p6_fails_on_the_2026_11_25_attach(tmp_path):
    d = tmp_path / 'p6' / 'attach_seed3_chain'
    d.mkdir(parents=True)
    shutil.copy(FINAL / 'stepB' / 'attach_seed3' / 'attach.log', d / 'attach.log')
    ok, det = ps.p6(tmp_path)
    assert not ok and det['attach_pass'] is False and det['base_moved_m'] is None     # base not logged then


def test_p6_passes_a_good_attach(tmp_path):
    d = tmp_path / 'p6' / 'attach_seed3_chain'
    d.mkdir(parents=True)
    (d / 'attach.log').write_text('base after the arm part:  x 1 y 2 z 0.3 yaw 0.1; moved 0.012 m (dz +0.001, dyaw +0.002 rad)\nPASS\n')
    assert ps.p6(tmp_path)[0]


def test_p1_p2_p3(tmp_path):
    (tmp_path / 'p1' / 'on').mkdir(parents=True)
    (tmp_path / 'p1' / 'on' / 'result.json').write_text(json.dumps({'pass': True, 'judge': {}}))
    assert ps.p1(tmp_path)[0]
    t = tmp_path / 'p2' / 'timing'
    t.mkdir(parents=True)
    (t / 'timing_probe.json').write_text(json.dumps({'pass': True, 'judge': {}}))
    (t / 'health.json').write_text(json.dumps({'pass': False}))
    assert not ps.p2(tmp_path)[0]                                                      # timing ok, health not
    a = tmp_path / 'p3' / 'arm_chain'
    a.mkdir(parents=True)
    (a / 'arm_probe.json').write_text(json.dumps({'arm_waist': {'ok': True}, 'arm_shoulder': {'ok': False}}))
    ok, d = ps.p3(tmp_path, mode='chain')
    assert not ok and d['drive'] is None
    ok, d = ps.p3(tmp_path, mode='drive')
    assert not ok                                                        # no drive run: not judged as passed
    d2 = tmp_path / 'p3' / 'arm_drive'
    d2.mkdir()
    (d2 / 'arm_probe.json').write_text(json.dumps({'arm_waist': {'ok': True}, 'arm_shoulder': {'ok': True}}))
    assert ps.p3(tmp_path, mode='drive')[0] and not ps.p3(tmp_path, mode='chain')[0]
    assert ps.bridge_mode() == 'drive'                                   # 2026-11-25 P3: the default judged run


def test_p0_drive_mode(tmp_path):
    """2026-12-01 (instance 63530092): drive mode claims the arm and gripper on position, the legs on effort; the
    old rule (20 effort claims) failed it with all 20 joints claimed."""
    c = tmp_path / 'controllers_bundled'
    c.mkdir()
    (c / 'controllers.txt').write_text('\n'.join(f'c{i}  type  active' for i in range(6)) + '\n')
    legs = [f'{l}_{p}_joint' for l in ('FL', 'FR', 'RL', 'RR') for p in ('hip', 'thigh', 'calf')]
    arm = ['arm_waist', 'arm_shoulder', 'arm_elbow', 'arm_forearm_roll', 'arm_wrist_angle', 'arm_wrist_rotate',
           'arm_left_finger', 'arm_right_finger']
    lines = ['command interfaces'] + [f'\t{j}/effort [available] [claimed]' for j in legs] + \
            [f'\t{j}/position [available] [claimed]' for j in arm] + \
            [f'\tisaac_pd_chain/{j}/effort [available] [claimed]' for j in legs] + \
            [f'\t{j}/effort [available] [unclaimed]' for j in arm]
    (c / 'interfaces.txt').write_text('\n'.join(lines) + '\n')
    ok, d = ps.p0('unused', d1=tmp_path)
    assert ok, d
    assert d['hardware_claims'] == {'effort': 12, 'position': 8}
    missing = [x for x in lines if not ('_finger/position' in x and '[claimed]' in x)]
    (c / 'interfaces.txt').write_text('\n'.join(missing) + '\n')
    ok, d = ps.p0('unused', d1=tmp_path)                                  # the gripper's position claims missing
    assert not ok and d['joints_claimed'] == 18
