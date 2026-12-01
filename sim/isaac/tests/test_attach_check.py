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


def test_stand_error_short_and_lateral():
    """P6 (2026-11-25): goto stopped 0.151 m short of the stand point; the check didn't log it."""
    d, short, lat, dyaw = ac.stand_error((5.0, 2.0, 0.0), (4.849, 2.0, 0.45, 0.1))
    assert (d, short, lat, dyaw) == pytest.approx((0.151, 0.151, 0.0, 0.1))
    d, short, lat, _ = ac.stand_error((0.0, 0.0, math.pi / 2), (0.05, -0.10, 0.45, math.pi / 2))
    assert (short, lat) == pytest.approx((0.10, -0.05)) and d == pytest.approx(math.hypot(0.05, 0.10))


def test_tips_line_parsed_into_distances():
    out = ('gripper down (ground_front)  trash_00 at (...)\n'
           'ATTACH_TIPS tips (1.000, 2.000, 0.100) item_top (1.120, 2.090, 0.050) map\n' + LINE)
    tips, top = ac.parse_tips(out)
    assert tips == (1.0, 2.0, 0.1) and top == (1.12, 2.09, 0.05)
    d3, dxy = ac.tips_distance(tips, top)
    assert dxy == pytest.approx(0.15) and d3 == pytest.approx(math.hypot(0.15, 0.05))
    assert ac.parse_tips(LINE) is None


def test_final_approach_pass_to_final_tol():
    """2026-12-01: one goto pass stops 0.10-0.15 m short and the fixed ground_front pose misses the item by that
    much (Isaac P6 FAIL); the check walks a second, short pass to final_tol_m from where the first one stopped."""
    passes = ac.goto_passes(8.062, 16.519, 0.565, RULES)
    assert RULES['final_tol_m'] <= 0.05 and len(passes) == 2
    walk, final = passes
    assert '--tol' not in walk and walk[:3] == ['8.062,16.519', '--yaw', '0.565']
    assert final[final.index('--tol') + 1] == str(RULES['final_tol_m']) and final[:3] == walk[:3]
    assert final[final.index('--timeout') + 1] == str(RULES['final_timeout_s'])
    one = ac.goto_passes(1.0, 2.0, 0.0, {**RULES, 'final_tol_m': None})
    assert len(one) == 1 and '--tol' not in one[0]                        # null = today's single pass


def test_waist_aim_points_ground_front_at_the_item():
    """Gazebo s5 (2026-12-01): robot_lab ran on 0.135 rad after the align turn and the fixed ground_front came down
    0.125 m beside the item; the check turns the waist by the item's bearing from the waist axis instead."""
    axis = (0.10, 0.0)
    a, raw, r = ac.waist_aim((0.0, 0.0, 0.3, 0.0), axis, (0.58, 0.0), 0.5)          # dead ahead
    assert a == pytest.approx(0.0) and r == pytest.approx(0.48)
    yaw = -0.252                                                                     # s5: stopped 0.135 rad off
    item = (0.48 * math.cos(yaw + 0.135) + 0.10 * math.cos(yaw), 0.48 * math.sin(yaw + 0.135) + 0.10 * math.sin(yaw))
    a, raw, r = ac.waist_aim((0.0, 0.0, 0.3, yaw), axis, item, RULES['aim_max_rad'])
    assert a == pytest.approx(0.135) and r == pytest.approx(0.48)                   # + = turn left
    a, raw, _ = ac.waist_aim((0.0, 0.0, 0.3, 0.0), axis, (0.10, 1.0), 0.5)           # 90 deg left: clamped
    assert raw == pytest.approx(math.pi / 2) and a == 0.5


def test_attach_test_gets_the_waist_aim():
    assert ac.attach_test_args('trash_00', 'custom') == ['trash_00', '--variant', 'custom']
    assert ac.attach_test_args('trash_00', 'custom', 0.135)[-2:] == ['--waist', '0.1350']
    assert RULES['aim_waist'] is True and RULES['waist_link'] == 'arm_shoulder_link'
    t = (ISAAC.parents[1] / 'sim' / 'gazebo' / 'tools' / 'attach_test.py').read_text()
    assert "poses['ground_front']['arm'][0] += a.waist" in t                       # ground_front only


def test_jaws_far_from_the_item_is_not_a_fair_test():
    # Gazebo 2026-12-01: round-2 s101 FAILED with the jaws 0.174 m away; s101 round 1 PASSED at 0.007 m
    rules = yaml.safe_load(open(ISAAC / 'robot.yaml'))['attach_check']
    assert rules['fair_max_m'] == 0.05
    line, code = ac.verdict(['final z -0.235 outside [0.05, 0.3]'], 0.174, rules['fair_max_m'])
    assert code == 2 and line.startswith('NOT_FAIR') and 'would have said FAIL' in line
    assert ac.verdict([], 0.122, 0.05)[1] == 2                 # a lucky PASS from 0.12 m isn't fair either
    assert ac.verdict([], 0.007, 0.05) == ('PASS', 0)
    assert ac.verdict(['x'], 0.03, 0.05) == ('FAIL: x', 1)     # jaws on the item: the rules decide
    assert ac.verdict(['x'], 0.174, None) == ('FAIL: x', 1)    # null = off
    assert ac.verdict([], None, 0.05) == ('PASS', 0)           # no tips line: judged as before
