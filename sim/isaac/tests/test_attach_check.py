"""attach_check.py (D1-2): stand point, item choice, RESULT parsing, pass rules from robot.yaml."""

import math
import sys

import pytest
import yaml

from conftest import ISAAC

sys.path.insert(0, str(ISAAC / 'tools'))
import attach_check as ac  # noqa: E402

RULES = yaml.safe_load((ISAAC / 'robot.yaml').read_text())['attach_check']
LINE = ('RESULT (custom) lifted +0.209 m, moved 0.99 m while attached; final item position in base_link: '
        'x -0.127 y +0.109 z +0.138 m (recyclable compartment = +y half of the basket)')


def test_stand_pose_faces_the_item_at_reach():
    x, y, yaw = ac.stand_pose((0.0, 0.0), (3.0, 4.0), 0.48)
    assert yaw == pytest.approx(math.atan2(4, 3))
    assert math.dist((x, y), (3.0, 4.0)) == pytest.approx(0.48)
    assert math.dist((x, y), (0.0, 0.0)) == pytest.approx(5.0 - 0.48)


def test_nearest_trash_ignores_other_objects():
    items = {'bin_recyclable': (0.1, 0.0), 'trash_04': (2.0, 0.0), 'trash_01': (1.0, 1.0), 'rock_1': (0.2, 0.0)}
    assert ac.nearest_trash((0.0, 0.0), items) == 'trash_01'
    with pytest.raises(ValueError):
        ac.nearest_trash((0, 0), {'rock': (1, 1)})


def test_parse_and_judge_d0c_end_state_passes():
    res = ac.parse_result('noise\n' + LINE + '\n')
    assert res == {'variant': 'custom', 'lifted': 0.209, 'moved': 0.99, 'x': -0.127, 'y': 0.109, 'z': 0.138}
    assert ac.judge(res, RULES) == []


def test_judge_fails():
    assert ac.judge(None, RULES) == ['no RESULT line from attach_test.py']
    res = ac.parse_result(LINE.replace('lifted +0.209', 'lifted +0.010').replace('y +0.109', 'y -0.100'))
    f = ac.judge(res, RULES)
    assert any('lifted' in x for x in f) and any('final y' in x for x in f) and len(f) == 2


def test_attach_test_waits_in_sim_time():
    """At RTF ~0.15 a 2 s wall sleep is 0.3 s of sim: the item hadn't landed when measured (D1-2)."""
    t = (ISAAC.parents[1] / 'sim' / 'gazebo' / 'tools' / 'attach_test.py').read_text()
    assert 'time.sleep(2.0)' not in t and 'sleep_sim(' in t and "Parameter('use_sim_time'" in t


def test_base_shift():
    """The check logs how far the base moved during the arm part (2026-11-25: item 0.6-1.7 m off, base unknown)."""
    dx, dy, dz, dyaw, d = ac.base_shift((8.0, 16.5, 0.45, 3.1), (6.5, 16.5, 0.30, -3.1))
    assert (dx, dy, d) == pytest.approx((-1.5, 0.0, 1.5)) and dz == pytest.approx(-0.15)
    assert dyaw == pytest.approx(2 * math.pi - 6.2)              # wrapped across +-pi
