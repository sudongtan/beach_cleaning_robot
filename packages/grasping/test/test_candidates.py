"""Grasp candidates for physics picks (C6 step 1, grasping.candidates); plain numpy."""

import math

import numpy as np
import pytest

from grasping.candidates import candidates, envelope_margin, extent_along, finger_clearance

CFG = {'reach_x_m': [0.42, 0.56], 'reach_y_max_m': 0.10}
SC = {'yaw_steps_deg': [20], 'offsets': [0.2], 'min_clearance_m': 0.01, 'edge_band_m': 0.03, 'edge_weight': 0.5,
      'clearance_band_m': 0.03, 'clearance_weight': 0.5, 'jaw_margin_m': 0.02}
OPEN = 0.15                                          # custom jaws: 2 x finger_open


def yawed(deg):
    t = math.radians(deg)
    return np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])


def angle(a, b):
    """Angle (deg, 0-90) between two lines."""
    return math.degrees(math.acos(min(1.0, abs(a[0] * b[0] + a[1] * b[1]))))


@pytest.mark.parametrize('yaw', [0, 30, 45, 90, 135])
def test_own_opens_the_jaws_across_the_narrow_side_first(yaw):
    R = yawed(yaw)
    c = candidates('own', (0.48, 0.0, -0.25), R, (0.23, 0.06, 0.06), CFG, OPEN, sc=SC)
    assert angle(c[0]['axis'], R[:2, 1]) < 1e-6          # across the bottle (its y side)
    assert c[0]['delta'] == pytest.approx([0, 0])
    assert c[1]['cost'] >= c[0]['cost']


def test_own_rejects_a_side_too_wide_for_the_jaws():
    R = yawed(0)
    c = candidates('own', (0.48, 0.0, -0.25), R, (0.18, 0.12, 0.05), CFG, OPEN, sc=SC)
    assert c and all(extent_along(R, (0.18, 0.12, 0.05), k['axis']) <= OPEN - 0.02 + 1e-9 for k in c)
    assert all(angle(k['axis'], (1, 0)) > 45 for k in c)          # never across the 18 cm side


def test_own_offsets_stay_inside_the_envelope_and_rank_the_edge_lower():
    R = yawed(90)                                        # long side along base y, item 5 mm inside the y edge
    c = candidates('own', (0.48, 0.095, -0.25), R, (0.23, 0.06, 0.06), CFG, OPEN, sc=SC)
    for k in c:
        assert envelope_margin(0.48 + k['delta'][0], 0.08 + k['delta'][1], CFG) >= 0
    assert c[0]['delta'][1] < 0                          # the point away from the edge wins over the centre


def test_own_keeps_the_open_fingers_off_a_neighbour():
    R = yawed(0)                                         # jaws across: along base y, fingers at y +- 0.075
    nb = [(np.array([0.48, 0.09, -0.25]), 0.03)]         # 1.5 cm past a finger, footprint radius 3 cm
    assert finger_clearance((0.48, 0.0), (0, 1), OPEN, nb) == pytest.approx(-0.015)
    c = candidates('own', (0.48, 0.0, -0.25), R, (0.23, 0.06, 0.06), CFG, OPEN, nb, SC)
    assert all(angle(k['axis'], (0, 1)) > 1 or abs(k['delta'][0]) > 0 for k in c)
    assert all(k['clearance'] is None or k['clearance'] >= 0.01 for k in c)


def test_simple_grasping_takes_box_y_then_box_x_if_they_fit():
    R = yawed(30)
    c = candidates('simple_grasping', (0.48, 0.0, -0.25), R, (0.115, 0.066, 0.066), CFG, OPEN)
    assert [angle(k['axis'], R[:2, j]) < 1e-9 for k, j in zip(c, (1, 0))] == [True, True]
    c = candidates('simple_grasping', (0.48, 0.0, -0.25), R, (0.23, 0.06, 0.06), CFG, OPEN)
    assert len(c) == 1                                   # 0.23 >= 0.9 x 0.15: only across y
