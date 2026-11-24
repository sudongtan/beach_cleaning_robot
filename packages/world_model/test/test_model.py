"""World model: de-duplication with noisy positions, status transitions, capacity, coverage."""

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from perception.logic import Fov
from world_model.model import COLLECTED, PLACED, SEEN, SKIPPED, Coverage, DetectionQueue, StartupHold, WorldModel

REPO = Path(__file__).resolve().parents[3]
CFG = yaml.safe_load(open(REPO / 'config' / 'world_model.yaml'))['world_model']
LIMITS = yaml.safe_load(open(REPO / 'config' / 'robot_limits.yaml'))['robot_limits']
CAMERA = yaml.safe_load(open(REPO / 'config' / 'sensors.yaml'))['camera']


def wm(masses=None):
    return WorldModel(CFG['dedup_radius_m'], CFG['max_items_per_compartment'], LIMITS['basket_load_max_kg'],
                      CFG['default_item_mass_kg'], masses or {})


def test_noisy_detections_of_one_item_merge():
    m = wm()
    rng = np.random.default_rng(0)
    ids = {m.add_detection(k * 0.1, 'trash', 5 + rng.normal(0, 0.05), 3 + rng.normal(0, 0.05), 0.0, 1.0)
           for k in range(50)}
    assert len(ids) == 1
    it = m.items[ids.pop()]
    assert it.times_seen == 50
    assert math.hypot(it.x - 5, it.y - 3) < 0.03            # averaged


def test_items_apart_stay_separate():
    m = wm()
    a = m.add_detection(0, 'trash', 5.0, 3.0, 0, 1.0)
    b = m.add_detection(0, 'trash', 5.0 + CFG['dedup_radius_m'] + 0.05, 3.0, 0, 1.0)
    assert a != b and len(m.items) == 2


def test_different_class_is_a_different_item():
    m = wm()
    assert m.add_detection(0, 'trash', 5, 3, 0, 1) != m.add_detection(0, 'distractor', 5.05, 3, 0, 1)


def test_detection_merges_into_the_nearest_item():
    m = wm()
    a = m.add_detection(0, 'trash', 5.0, 3.0, 0, 1)
    x = 5.0 + CFG['dedup_radius_m'] + 0.05
    b = m.add_detection(0, 'trash', x, 3.0, 0, 1)
    assert m.add_detection(1, 'trash', x - 0.1, 3.0, 0, 1) == b and m.items[a].times_seen == 1


def test_collected_item_no_longer_matches():
    m = wm()
    a = m.add_detection(0, 'trash', 5, 3, 0, 1)
    assert m.update(a, COLLECTED, 'pet', 'recyclable') == (True, 'ok')
    assert m.add_detection(1, 'trash', 5, 3, 0, 1) != a      # something new lies there


def test_skipped_item_still_matches():
    m = wm()
    a = m.add_detection(0, 'distractor', 5, 3, 0, 1)
    m.update(a, SKIPPED, skip_reason='distractor')
    assert m.add_detection(1, 'distractor', 5.1, 3, 0, 1) == a and len(m.items) == 1


def test_status_transitions():
    m = wm()
    a = m.add_detection(0, 'trash', 5, 3, 0, 1)
    assert not m.update(a, PLACED, bin_id='recyclable')[0]   # can't skip the basket
    assert m.update(a, COLLECTED, 'glass', 'recyclable')[0]
    assert m.compartments['recyclable'] == [a]
    assert m.update(a, PLACED, bin_id='recyclable')[0]
    assert m.compartments['recyclable'] == [] and m.items[a].bin_id == 'recyclable'
    assert not m.update(a, SEEN)[0]                          # placed is final
    assert not m.update('wm_999', SEEN)[0]


def test_dropped_item_goes_back_to_seen():
    m = wm()
    a = m.add_detection(0, 'trash', 5, 3, 0, 1)
    m.update(a, COLLECTED, 'pet', 'residual')
    assert m.update(a, SEEN)[0]
    assert m.compartments['residual'] == [] and m.items[a].bin_id == '' and m.remaining()[0].id == a


def test_compartment_count_limit():
    m = wm()
    n = CFG['max_items_per_compartment']
    ids = [m.add_detection(0, 'trash', k * 1.0, 0, 0, 1, scene_id=f's{k}') for k in range(n + 1)]
    for k in range(n):
        m.items[ids[k]].mass_kg = 0.01
        assert m.update(ids[k], COLLECTED, 'pet', 'recyclable')[0]
    m.items[ids[n]].mass_kg = 0.01
    assert not m.update(ids[n], COLLECTED, 'pet', 'recyclable')[0]
    assert m.update(ids[n], COLLECTED, 'residual', 'residual')[0]   # the other compartment has room
    assert m.basket_full() == (n == 1)                              # B5b: one item each fills both


def test_load_limit_with_ground_truth_masses():
    heavy = {f's{k}': 0.2 for k in range(20)}
    m = wm(heavy)
    stored = 0
    for k in range(20):
        a = m.add_detection(0, 'trash', k * 1.0, 0, 0, 1, scene_id=f's{k}')
        if m.update(a, COLLECTED, 'glass', 'recyclable' if k % 2 else 'residual')[0]:
            stored += 1
    assert m.load_kg() <= LIMITS['basket_load_max_kg'] + 1e-9
    assert stored == min(2 * CFG['max_items_per_compartment'], int(LIMITS['basket_load_max_kg'] / 0.2 + 1e-9))
    assert m.basket_full()


def test_unknown_compartment_rejected():
    m = wm()
    a = m.add_detection(0, 'trash', 5, 3, 0, 1)
    assert not m.update(a, COLLECTED, 'pet', 'blue_bin')[0]


def test_coverage_marks_the_ground_in_view():
    fov = Fov(CAMERA)
    w, h, res = 20.0, 10.0, CFG['coverage_resolution_m']
    ny, nx = int(h / res), int(w / res)
    inside = np.ones((ny, nx), dtype=bool)
    inside[:, :4] = False                                     # a strip outside the geofence
    cov = Coverage(w, h, res, inside, np.zeros((ny, nx)))
    # camera 0.34 m above flat ground at (5, 5) looking along +x, pitched 20 deg down
    p = math.radians(20)
    R = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    cov.mark(R, (5.0, 5.0, 0.34), fov)

    def cell(x, y):
        return cov.grid[int(y / res), int(x / res)]
    assert cell(7.0, 5.0) == 100                              # 2 m ahead
    assert cell(4.0, 5.0) == 0                                # behind
    assert cell(5.1, 5.0) == 0                                # under the camera, below the view
    assert cell(7.0, 9.5) == 0                                # outside the horizontal FOV
    assert cell(1.0, 5.0) == -1
    assert 0 < cov.fraction() < 0.5


def test_coverage_never_marks_outside_the_geofence():
    fov = Fov(CAMERA)
    inside = np.zeros((20, 40), dtype=bool)
    cov = Coverage(20.0, 10.0, 0.5, inside, np.zeros((20, 40)))
    cov.mark(np.eye(3), (5.0, 5.0, 0.34), fov)
    assert (cov.grid == -1).all() and cov.fraction() == 0.0


def test_position_averaged_yaw_and_size_from_latest():
    m = wm()
    a = m.add_detection(0, 'trash', 5.0, 3.0, 0.03, 1.0, yaw=0.2, size=(0.11, 0.066, 0.066))
    assert m.add_detection(1, 'trash', 5.1, 3.0, 0.03, 1.0, yaw=0.4, size=(0.12, 0.07, 0.06)) == a
    it = m.items[a]
    assert it.x == pytest.approx(5.05) and it.yaw == 0.4 and it.size == (0.12, 0.07, 0.06)


def test_size_unknown_by_default():
    m = wm()
    assert m.items[m.add_detection(0, 'trash', 5, 3, 0, 1)].size == (0.0, 0.0, 0.0)


def queue_with(*stamps):
    q = DetectionQueue(0.3)
    for s in stamps:
        q.add(s, f'm{s}')
    return q


def test_queue_uses_a_ready_message_at_once():
    q, used = queue_with(1.0), []
    q.process(1.0, lambda m: used.append(m) or True)
    assert used == ['m1.0'] and (q.first_try, q.after_wait, q.dropped) == (1, 0, 0) and not q.pending


def test_queue_waits_for_a_late_transform():
    q = queue_with(1.0)
    q.process(1.0, lambda m: False)
    assert q.pending and q.dropped == 0
    q.process(1.1, lambda m: True)
    assert (q.first_try, q.after_wait, q.dropped) == (0, 1, 0) and not q.pending


def test_queue_drops_after_the_wait():
    q = queue_with(1.0)
    q.process(1.2, lambda m: False)
    q.process(1.31, lambda m: False)
    assert (q.first_try, q.after_wait, q.dropped) == (0, 0, 1) and not q.pending


def test_queue_keeps_the_order():
    q, used = queue_with(1.0, 1.05), []
    q.process(1.1, lambda m: used.append(m) or True)
    assert used == ['m1.0', 'm1.05']


def test_candidate_merges_with_a_known_class_and_never_replaces_it():
    m = wm()
    a = m.add_detection(0.0, 'candidate', 1.0, 1.0, 0.0, 0.3)
    assert m.add_detection(0.1, 'trash', 1.1, 1.0, 0.0, 1.0) == a and m.items[a].object_class == 'trash'
    assert m.add_detection(0.2, 'candidate', 1.0, 1.1, 0.0, 0.3) == a and m.items[a].object_class == 'trash'
    b = m.add_detection(0.3, 'distractor', 3.0, 3.0, 0.0, 1.0)
    assert m.add_detection(0.4, 'candidate', 3.1, 3.0, 0.0, 0.3) == b and m.items[b].object_class == 'distractor'
    t = m.add_detection(0.5, 'trash', 3.0, 3.1, 0.0, 1.0)
    assert t != b                                                       # known classes still don't merge
    assert {it.id for it in m.remaining()} == {a, t}


def test_candidates_are_remaining_and_the_close_look_sets_the_class():
    m = wm()
    c = m.add_detection(0.0, 'candidate', 1.0, 1.0, 0.0, 0.3)
    assert [it.id for it in m.remaining()] == [c]
    assert m.update(c, SKIPPED, skip_reason='distractor', object_class='distractor') == (True, 'ok')
    assert m.items[c].object_class == 'distractor' and m.remaining() == []
    d = m.add_detection(1.0, 'candidate', 5.0, 5.0, 0.0, 0.3)
    assert m.update(d, SEEN, object_class='trash')[0] and m.items[d].object_class == 'trash'
    assert m.update(d, SEEN)[0] and m.items[d].object_class == 'trash'          # empty = unchanged


# C1 H18: the EKF's map position error (x, y, m) every 0.5 s from 0.5 s after spawn, robot standing
# (stand test ~/wt/logs/c1/stand_ekf_s4, H17 on); the GNSS correction lands at ~3.5 s
STAND_ERROR = [(0.407, -0.216), (0.595, -0.337), (0.637, -0.364), (0.641, -0.367), (0.641, -0.367),
               (0.643, -0.368), (0.124, -0.094), (0.409, 0.264), (0.372, 0.039), (0.306, -0.235),
               (0.202, -0.086), (0.08, -0.189), (0.067, -0.063), (0.135, 0.077), (0.061, 0.104),
               (0.089, 0.09), (0.094, -0.032), (0.037, 0.095), (0.04, 0.043), (0.019, -0.052),
               (0.032, -0.058), (0.027, -0.055), (0.012, -0.057), (0.089, -0.078), (0.087, -0.105),
               (0.061, -0.201), (0.029, -0.19), (0.073, -0.258), (0.032, -0.225), (0.026, -0.192)]


def items_seen_at_startup(hold_s):
    """One item at the map origin, seen every 0.5 s through the startup map error; /odom/global from 0 s."""
    w, hold = wm(), StartupHold(hold_s)
    hold.localized(0.0)
    for k, (ex, ey) in enumerate(STAND_ERROR):
        t = 0.5 * (k + 1)
        if hold.accept(t):
            w.add_detection(t, 'trash', ex, ey, 0.0, 1.0)
    return w.items


def test_configured_startup_hold_leaves_no_ghost():
    items = items_seen_at_startup(CFG['startup_hold_s'])
    assert len(items) == 1
    assert math.hypot(items['wm_000'].x, items['wm_000'].y) < 0.2


def test_without_the_hold_the_startup_error_makes_a_ghost():
    assert len(items_seen_at_startup(None)) == 2


def test_hold_drops_everything_before_the_first_global_pose():
    hold = StartupHold(8.0)
    assert not hold.accept(100.0)
    hold.localized(100.0)
    assert not hold.accept(107.9) and hold.accept(108.0)
    assert hold.dropped == 2


STEADY = {'window_s': 3.0, 'max_change_m': 0.25}


def test_steady_gate_with_a_constant_offset_opens_at_the_hold():
    hold = StartupHold(8.0, STEADY)
    hold.localized(0.0)
    for k in range(1, 81):
        hold.offset(0.1 * k, 1.0, -2.0)
        if k < 80:
            assert not hold.accept(0.1 * k)
    assert hold.open and hold.accept(8.0)


def test_steady_gate_stays_closed_while_the_offset_jumps():
    hold = StartupHold(8.0, STEADY)
    hold.localized(0.0)
    for k in range(1, 301):                             # a 0.6 m jump every 2 s up to 30 s
        t = 0.1 * k
        hold.offset(t, 0.6 * (int(t / 2.0) % 2), 0.0)
    assert not hold.open and not hold.accept(30.0)
    for k in range(301, 341):                           # steady from 30 s: opens once 3 s have passed
        hold.offset(0.1 * k, 0.0, 0.0)
    assert not hold.open or hold.offsets[0][0] >= 30.0
    assert hold.open and hold.accept(34.0)


def test_steady_gate_off_is_the_time_only_hold():
    hold = StartupHold(8.0, None)
    hold.localized(0.0)
    assert hold.open and not hold.accept(7.9) and hold.accept(8.0)


def test_configured_steady_gate():
    assert CFG['startup_steady'] == STEADY
