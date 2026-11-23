"""walk_compare.py on the real D1-2 GPU summary vs Gazebo's c7/seed3 (D1-2: walk 0.2 was +93 %)."""

from pathlib import Path

import pytest
import yaml

from conftest import ISAAC
import walk_compare as wc

RULES = yaml.safe_load((ISAAC / 'robot.yaml').read_text())['walk']['pass']
GZ = Path.home() / 'd0_from_laptop' / 'c7' / 'seed3' / 'summary.yaml'
ISAAC_D1_2 = ISAAC.parents[1] / 'results' / 'd1' / 'd1_2' / 'd1_2' / 'walk_seed3' / 'summary.yaml'


def _s(h, v, w):
    return {'standing': {'trunk_above_ground_m': {'mean': h}}, 'walk_0.2': {'speed_mps': v},
            'turn_0.3': {'yaw_rate_radps': w}}


def test_rules():
    g = _s(0.30, 0.21, 0.30)
    rows, ok = wc.compare(_s(0.31, 0.25, 0.33), g, RULES, fell=False)
    assert ok and len(rows) == 4
    rows, ok = wc.compare(_s(0.30, 0.405, 0.31), g, RULES)
    assert not ok and [r[0] for r in rows if not r[3]] == ['walk 0.2 speed m/s']
    assert not wc.compare(_s(0.33, 0.21, 0.30), g, RULES)[1]           # height 3 cm off
    assert not wc.compare(_s(0.30, 0.21, 0.30), g, RULES, fell=True)[1]


def test_fell_from_log():
    assert wc.fell_from_log('x\nRESULT fell=False max_tilt=2.9\n') is False
    assert wc.fell_from_log('RESULT fell=True max_tilt=80') is True
    assert wc.fell_from_log('nothing') is None


@pytest.mark.skipif(not (GZ.is_file() and ISAAC_D1_2.is_file()), reason='needs the D1-2 download and the laptop files')
def test_d1_2_gpu_walk_fails_on_speed_only():
    rows, ok = wc.compare(yaml.safe_load(ISAAC_D1_2.read_text()), yaml.safe_load(GZ.read_text()), RULES)
    assert not ok and [r[0] for r in rows if not r[3]] == ['walk 0.2 speed m/s']
