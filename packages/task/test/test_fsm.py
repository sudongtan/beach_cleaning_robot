"""Task state machine against a fake world (no ROS): full runs, distractors, grasp retries,
unreachable items, safety pauses, a full basket, low confidence, failed placing, timeouts."""

import copy
import dataclasses
import math
from pathlib import Path

import pytest
import yaml

from task.fsm import (COLLECTED, PLACED, SEEN, SKIPPED, Capacity, Escape, ItemView, Snapshot, Task, min_planar,
                      to_robot)

REPO = Path(__file__).resolve().parents[3]
CFG = yaml.safe_load(open(REPO / 'config' / 'task.yaml'))['task']['fsm']
GRASP = yaml.safe_load(open(REPO / 'config' / 'grasping.yaml'))['grasping']
BINS = {'recyclable': (1.5, 13.3, 0.5, 0.0), 'residual': (1.5, 14.5, 0.5, 0.0)}
DT = 1.0 / CFG['rate_hz']


class Handle:
    def __init__(self, world, ticks, value):
        self.world, self.at, self.value = world, world.tick_no + ticks, value
        self.cancelled = False

    def cancel(self):
        self.cancelled = True

    def done(self):
        return self.world.tick_no >= self.at

    def result(self):
        return self.value


class FakeWorld:
    """Robot, items and world model; `io` of the task. Items are discovered within 5 m."""

    def __init__(self, items, materials, pick_fail=None, nav_fail=None, place_fail=(), confidence=None, lost=(),
                 store_full=()):
        self.tick_no, self.t = 0, 0.0
        self.robot = [4.0, 14.0, 0.0]
        self.truth = {k: dict(v) for k, v in items.items()}        # id -> {cls, x, y}
        self.materials = materials
        self.known = {}
        self.compartments = {'recyclable': [], 'residual': []}
        self.pick_fail = dict(pick_fail or {})                      # id -> failures before success
        self.nav_fail = set(nav_fail or ())                         # item ids whose stand-off can't be reached
        self.place_fail = set(place_fail)
        self.lost = set(lost)                                       # fall out of the basket once, back where picked
        self.picked_at = {}
        self.store_full = set(store_full)                           # compartment_full once on storing
        self.confidence = confidence or {}
        self.held = None
        self.safe = lambda t: True
        self.log_records, self.calls_while_unsafe = [], 0
        self.cmd = (0.0, 0.0, 0.0)
        self.cmds = []                                              # (t, command) of every cmd_vel call
        self.target_item = None
        self.nav_from_bin = 0                                       # Nav2 goals sent while facing a bin up close
        self.inspects, self.vanished, self.picks = [], set(), []      # C4: /inspect calls, items gone, pick goals

    def bin_dist(self, bin_id):
        bx, by, _, _ = BINS[bin_id]
        return math.hypot(self.robot[0] - bx, self.robot[1] - by)

    # --- io -----------------------------------------------------------------------------
    def _call(self):
        if not self.safe(self.t):
            self.calls_while_unsafe += 1

    def nav_to(self, x, y, yaw):
        self._call()
        if any(self.bin_dist(b) < CFG['bin_standoff_m'] - 0.05 for b in BINS):
            self.nav_from_bin += 1                                  # Nav2 refuses: lethal cells ahead
            return Handle(self, 5, False)
        near = [i for i in self.nav_fail if i in self.known and
                math.hypot(self.known[i].x - x, self.known[i].y - y) < 1.0]
        if near:
            return Handle(self, 5, False)
        self.robot = [x, y, yaw]                                    # arrives when the handle is done
        return Handle(self, 5, True)

    def cancel_nav(self):
        pass

    def pick(self, iid, pose, size, frame='map'):
        self._call()
        self.picks.append((iid, tuple(pose), tuple(size)))
        if self.pick_fail.get(iid, 0) > 0:
            self.pick_fail[iid] -= 1
            return Handle(self, 3, (False, 'attach_failed'))
        self.held = iid
        return Handle(self, 3, (True, 'ok'))

    def classify(self):
        self._call()
        m = self.materials[self.held]
        if m == 'distractor':
            return Handle(self, 2, ('distractor', '', 1.0))
        conf = self.confidence.get(self.held, 1.0)
        return Handle(self, 2, (m, 'residual' if m == 'residual' else 'recyclable', conf))

    def place(self, target, iid, bin_id, pose, frame='map'):
        self._call()
        if target == 'compartment' and iid in self.store_full:
            self.store_full.discard(iid)
            return Handle(self, 3, (False, 'compartment_full (pile 0.120)'))
        if target == 'bin' and iid in self.lost:
            self.lost.discard(iid)
            return Handle(self, 3, (False, 'not_in_basket (item at x -20.392 y -2.813 z -0.528)'))
        if target == 'bin' and iid in self.place_fail:
            return Handle(self, 3, (False, 'attach_failed'))
        if target == 'bin' and self.bin_dist(bin_id) > CFG['bin_place_distance_m'] + 0.1:
            return Handle(self, 3, (False, 'bin_unreachable'))
        if target == 'ground':
            self.held = None
        return Handle(self, 3, (True, 'ok'))

    def inspect(self, iid, pose, frame='map'):
        self._call()
        self.inspects.append(iid)
        v = self.truth.get(iid)
        if v is None or iid in self.vanished:
            return Handle(self, 2, ('none', tuple(pose), (0.0, 0.0, 0.0), 0.0, 'nothing'))
        cls = 'distractor' if self.materials[iid] == 'distractor' else 'trash'
        return Handle(self, 2, (cls, (v['x'], v['y'], 0.04, 0.3), (0.1, 0.06, 0.05), 1.0, iid))

    def update(self, iid, status, material='', bin_id='', skip_reason='', object_class=''):
        it = self.known[iid]
        if object_class:
            it.object_class = object_class
        if status == COLLECTED:
            self.compartments[bin_id].append(iid)
            it.bin_id = bin_id
            self.picked_at[iid] = self.truth.pop(iid, None)
        if status == SEEN and it.status == COLLECTED:
            self.compartments[it.bin_id].remove(iid)
            it.bin_id = ''
            self.truth[iid] = self.picked_at[iid]                  # lies where it was picked
        if status == PLACED:
            self.compartments[it.bin_id].remove(iid)
            it.bin_id = bin_id
        it.status = status
        it.skip_reason = skip_reason
        return True

    def cmd_vel(self, vx, vy, wz):
        if (vx, vy, wz) != (0.0, 0.0, 0.0) and not self.safe(self.t):
            self.calls_while_unsafe += 1
        self.cmd = (vx, vy, wz)
        self.cmds.append((self.t, (vx, vy, wz)))

    def log(self, rec):
        self.log_records.append(rec)

    # --- simulation -----------------------------------------------------------------------
    def snapshot(self):
        x, y, yaw = self.robot
        for iid, v in self.truth.items():
            if iid not in self.known and math.hypot(v['x'] - x, v['y'] - y) < 5.0:
                self.known[iid] = ItemView(iid, v['cls'], v['x'], v['y'], 0.03)
        return Snapshot(self.t, tuple(self.robot), self.known,
                        {k: list(v) for k, v in self.compartments.items()},
                        0.05 * sum(len(v) for v in self.compartments.values()), self.safe(self.t))

    def step(self):
        vx, vy, wz = self.cmd if self.safe(self.t) else (0.0, 0.0, 0.0)
        x, y, yaw = self.robot
        self.robot = [x + (vx * math.cos(yaw) - vy * math.sin(yaw)) * DT,
                      y + (vx * math.sin(yaw) + vy * math.cos(yaw)) * DT, yaw + wz * DT]
        self.tick_no += 1
        self.t += DT


def make(world, waypoints, capacity=Capacity(5, 2.0, 0.2), cfg=None, allowed=None):
    return Task(world, cfg or CFG, GRASP, capacity, waypoints, BINS, allowed=allowed)


def run(task, world, max_ticks=20000):
    while task.state != 'DONE' and world.tick_no < max_ticks:
        task.tick(world.snapshot())
        world.step()
    return task


ITEMS = {'a': {'cls': 'trash', 'x': 8.0, 'y': 14.5}, 'b': {'cls': 'trash', 'x': 15.0, 'y': 13.0},
         'c': {'cls': 'trash', 'x': 22.0, 'y': 16.0}, 'd': {'cls': 'distractor', 'x': 10.0, 'y': 14.0}}
MATS = {'a': 'pet', 'b': 'residual', 'c': 'glass', 'd': 'distractor'}
PATH = [(6.0, 14.0), (12.0, 14.0), (18.0, 14.0), (24.0, 14.0)]


def statuses(world):
    return {k: (v.status, v.bin_id) for k, v in world.known.items()}


def test_full_run_collects_sorts_and_places_everything():
    w = FakeWorld(ITEMS, MATS)
    t = run(make(w, PATH), w)
    assert t.state == 'DONE'
    s = statuses(w)
    assert s['a'] == (PLACED, 'recyclable') and s['c'] == (PLACED, 'recyclable') and s['b'] == (PLACED, 'residual')
    assert s['d'][0] == SEEN                                    # a known distractor is never picked
    assert w.compartments == {'recyclable': [], 'residual': []}
    events = [r['event'] for r in w.log_records]
    assert 'done' in events and events.count('place') == 3


def test_misdetected_distractor_is_put_back_and_skipped():
    items = dict(ITEMS, d={'cls': 'trash', 'x': 10.0, 'y': 14.0})      # detector calls it trash
    w = FakeWorld(items, MATS)
    run(make(w, PATH), w)
    assert w.known['d'].status == SKIPPED and w.known['d'].skip_reason == 'distractor'
    assert 'd' not in w.compartments['recyclable'] + w.compartments['residual']


def test_grasp_retried_then_succeeds():
    w = FakeWorld(ITEMS, MATS, pick_fail={'a': CFG['grasp_retries'] - 1})
    run(make(w, PATH), w)
    assert w.known['a'].status == PLACED


def test_grasp_fails_too_often_and_is_skipped():
    w = FakeWorld(ITEMS, MATS, pick_fail={'a': 99})
    t = run(make(w, PATH), w)
    assert t.state == 'DONE'
    assert (w.known['a'].status, w.known['a'].skip_reason) == (SKIPPED, 'grasp_failed')
    picks = [r for r in w.log_records if r['event'] == 'pick' and r['item'] == 'a']
    assert len(picks) == CFG['grasp_retries']


def test_unreachable_item_is_skipped():
    w = FakeWorld(ITEMS, MATS, nav_fail={'b'})
    t = run(make(w, PATH), w)
    assert t.state == 'DONE' and (w.known['b'].status, w.known['b'].skip_reason) == (SKIPPED, 'unreachable')


def test_nothing_starts_while_unsafe():
    w = FakeWorld(ITEMS, MATS)
    w.safe = lambda t: not (3.0 <= t < 30.0 or 60.0 <= t < 90.0)
    t = run(make(w, PATH), w)
    assert t.state == 'DONE' and w.calls_while_unsafe == 0
    assert all(w.known[i].status == PLACED for i in 'abc')


def test_full_basket_goes_to_the_bins_in_between():
    w = FakeWorld(ITEMS, MATS)
    t = run(make(w, PATH, capacity=Capacity(1, 2.0, 0.05)), w)
    assert t.state == 'DONE' and all(w.known[i].status == PLACED for i in 'abc')
    states = [r['state'] for r in w.log_records if r['event'] == 'state']
    assert states.count('GO_TO_BIN') >= 2                     # more than one trip


def test_low_confidence_goes_to_residual():
    w = FakeWorld(ITEMS, MATS, confidence={'a': 0.3})
    run(make(w, PATH), w)
    assert w.known['a'].bin_id == 'residual'


def test_failed_placing_leaves_the_item_and_finishes():
    w = FakeWorld(ITEMS, MATS, place_fail={'a'})
    t = run(make(w, PATH), w)
    assert t.state == 'DONE'
    assert w.known['a'].status == COLLECTED and 'a' in t.stuck
    assert all(w.known[i].status == PLACED for i in 'bc')
    assert any(r['event'] == 'left_in_basket' for r in w.log_records)


def test_final_approach_gets_the_item_into_reach():
    w = FakeWorld({'a': {'cls': 'trash', 'x': 8.0, 'y': 14.5}}, {'a': 'pet'})
    t = make(w, PATH)
    while t.state != 'PICK' and w.tick_no < 5000:
        t.tick(w.snapshot())
        w.step()
    assert t.state == 'PICK'
    x, y, yaw = w.robot
    c, s = math.cos(yaw), math.sin(yaw)
    rx, ry = c * (8.0 - x) + s * (14.5 - y), -s * (8.0 - x) + c * (14.5 - y)
    assert GRASP['reach_x_m'][0] <= rx <= GRASP['reach_x_m'][1] and abs(ry) <= GRASP['reach_y_max_m']
    assert w.cmd == (0.0, 0.0, 0.0)                            # standing still for the pick


def test_min_planar_scales_only_slow_nonzero_commands():
    assert min_planar(0.0, 0.0, 0.08) == (0.0, 0.0)
    assert min_planar(0.1, 0.0, 0.08) == (0.1, 0.0)
    assert min_planar(0.02, 0.0, 0.0) == (0.02, 0.0)                     # off
    vx, vy = min_planar(-0.03, 0.04, 0.08)                               # same direction, norm 0.08
    assert math.isclose(math.hypot(vx, vy), 0.08) and math.isclose(vy / vx, 0.04 / -0.03) and vx < 0


def deadband_world(band):
    """A walking controller that doesn't move on planar commands slower than `band` (robot_lab)."""
    w = FakeWorld({'a': {'cls': 'trash', 'x': 8.0, 'y': 14.5}}, {'a': 'pet'})
    real_step = w.step

    def step():
        vx, vy, wz = w.cmd
        if math.hypot(vx, vy) < band:
            w.cmd = (0.0, 0.0, wz)
        real_step()
        w.cmd = (vx, vy, wz)
    w.step = step
    return w


@pytest.mark.parametrize('min_speed, reached', [(0.0, False), (0.08, True)])
def test_min_speed_gets_a_deadband_controller_into_reach(min_speed, reached):
    fa = dict(CFG['final_approach'], min_speed_mps=min_speed)
    w = deadband_world(0.05)
    t = make(w, PATH, cfg=dict(CFG, final_approach=fa))
    while t.state != 'PICK' and w.known.get('a', None) is None or (w.known['a'].status == SEEN
                                                                     and t.state != 'PICK' and w.tick_no < 5000):
        t.tick(w.snapshot())
        w.step()
    assert (t.state == 'PICK') == reached
    if not reached:
        assert w.known['a'].skip_reason == 'no_progress'


def sway_world(amp, period=0.8):
    """The trunk sways `amp` along its heading while the feet stand (robot_lab at zero command, B4)."""
    w = FakeWorld({'a': {'cls': 'trash', 'x': 8.0, 'y': 14.5}}, {'a': 'pet'})
    real_snapshot = w.snapshot

    def snapshot():
        snap = real_snapshot()
        x, y, yaw = snap.robot
        d = amp * math.sin(2 * math.pi * w.t / period)
        return dataclasses.replace(snap, robot=(x + d * math.cos(yaw), y + d * math.sin(yaw), yaw))
    w.snapshot = snapshot
    return w


def test_a_swaying_body_settles_on_the_mean_error():
    w = sway_world(0.04)                    # instantaneous error leaves the 0.03 window every period
    t = make(w, PATH)
    while t.state != 'PICK' and ('a' not in w.known or w.known['a'].status == SEEN) and w.tick_no < 5000:
        t.tick(w.snapshot())
        w.step()
    assert t.state == 'PICK'


def test_settle_accepts_only_a_mean_error_inside_the_band():
    fa = CFG['final_approach']
    t = make(FakeWorld({}, {}), PATH)
    snap = lambda s: Snapshot(s, (0.0, 0.0, 0.0), {}, {}, 0.0, True)       # noqa: E731
    assert t.settle(snap(0.0), 0.04, 0.0, 0.03, 0.03) is None                 # outside: move
    ticks = int(fa['settle_s'] / DT) + 1
    for k in range(ticks):                                                  # entered, then drifted away
        r = t.settle(snap(k * DT), 0.03 if k == 0 else 0.03 + fa['settle_band_m'] + 0.02, 0.0, 0.03, 0.03)
    assert r is None and t.settle_since is None
    for k in range(ticks):                                                  # sways 0.01-0.05: mean 0.03
        r = t.settle(snap(k * DT), 0.01 + (0.04 if k % 2 else 0.0), 0.0, 0.03, 0.03)
    assert r is True


@pytest.mark.parametrize('short_x,accepted', [(None, True), (0.02, False)])
def test_settle_short_side(short_x, accepted):
    """bin_settle_short_m (C1): a mean 0.04 short of the target passes the symmetric window, not short_x 0.02."""
    fa = CFG['final_approach']
    t = make(FakeWorld({}, {}), PATH)
    snap = lambda s: Snapshot(s, (0.0, 0.0, 0.0), {}, {}, 0.0, True)       # noqa: E731
    for k in range(int(fa['settle_s'] / DT) + 1):                            # sways -0.02 .. -0.06: mean -0.04
        r = t.settle(snap(k * DT), -0.02 - (0.04 if k % 2 else 0.0), 0.0, 0.03, 0.03, short_x)
    assert r is (True if accepted else None)


def test_no_progress_times_out():
    cfg = dict(CFG, item_timeout_s=5.0)
    w = FakeWorld({'a': {'cls': 'trash', 'x': 8.0, 'y': 14.5}}, {'a': 'pet'})
    w.cmd_vel = lambda vx, vy, wz: None                        # the robot never moves on its own
    w.nav_to = lambda x, y, yaw: Handle(w, 1, True)            # "arrives" without moving
    t = run(make(w, PATH, cfg=cfg), w, max_ticks=3000)
    assert (w.known['a'].status, w.known['a'].skip_reason) == (SKIPPED, 'no_progress')


def test_empty_beach_finishes_after_the_search():
    w = FakeWorld({}, {})
    t = run(make(w, PATH), w)
    assert t.state == 'DONE' and t.wp == len(PATH)


@pytest.mark.parametrize('seed', range(5))
def test_random_scenes_always_finish(seed):
    import random
    rnd = random.Random(seed)
    items = {f'i{k}': {'cls': rnd.choice(['trash', 'trash', 'distractor']), 'x': rnd.uniform(5, 25),
                       'y': rnd.uniform(10, 18)} for k in range(12)}
    mats = {k: (rnd.choice(['pet', 'glass', 'residual', 'metal']) if v['cls'] == 'trash' else 'distractor')
            for k, v in items.items()}
    w = FakeWorld(items, mats, pick_fail={'i0': 99, 'i3': 1}, place_fail={'i5'})
    t = run(make(w, PATH, capacity=Capacity(2, 2.0, 0.05)), w, max_ticks=60000)
    assert t.state == 'DONE'
    for k, v in w.known.items():
        if v.status == PLACED:
            assert v.bin_id == ('residual' if mats[k] == 'residual' else 'recyclable')


def test_compartment_full_of_stuck_items_skips_instead_of_looping():
    items = {'a': {'cls': 'trash', 'x': 8.0, 'y': 14.5}, 'b': {'cls': 'trash', 'x': 15.0, 'y': 13.0}}
    w = FakeWorld(items, {'a': 'pet', 'b': 'glass'}, place_fail={'a'})
    t = run(make(w, PATH, capacity=Capacity(1, 2.0, 0.05)), w)
    assert t.state == 'DONE' and 'a' in t.stuck
    assert (w.known['b'].status, w.known['b'].skip_reason) == (SKIPPED, 'compartment_full')


def test_bin_approach_ends_at_the_place_distance():
    w = FakeWorld({'a': {'cls': 'trash', 'x': 8.0, 'y': 14.5}}, {'a': 'pet'})
    t = make(w, [])
    while t.state != 'PLACE' and w.tick_no < 10000:
        t.tick(w.snapshot())
        w.step()
    assert t.state == 'PLACE'
    bx, by, _, _ = BINS['recyclable']
    assert math.hypot(w.robot[0] - bx, w.robot[1] - by) == pytest.approx(CFG['bin_place_distance_m'], abs=0.04)
    assert w.cmd == (0.0, 0.0, 0.0)


@pytest.mark.parametrize('on_axis', [True, False])
def test_bin_approach_from_an_off_axis_standoff_ends_on_the_axis(on_axis):
    """c1_win s3: Nav2 accepts any heading at the standoff (arrived 0.18 m to the side, 1.03 rad off), and the
    approach that steers at the bin centre placed 0.32 m off the bin's axis. bin_axis ends on the axis."""
    cfg = CFG if on_axis else {**CFG, 'bin_axis': None}
    w = FakeWorld({'a': {'cls': 'trash', 'x': 8.0, 'y': 14.5}}, {'a': 'pet'})
    real_nav = w.nav_to

    def nav_to(x, y, yaw):
        h = real_nav(x, y, yaw)
        if math.hypot(x - BINS['recyclable'][0], y - BINS['recyclable'][1]) < CFG['bin_standoff_m'] + 0.01:
            w.robot = [x - 0.1, y - 0.18, yaw - 1.03]
        return h
    w.nav_to = nav_to
    t = make(w, [], cfg=cfg)
    while t.state != 'PLACE' and w.tick_no < 10000:
        t.tick(w.snapshot())
        w.step()
    assert t.state == 'PLACE'
    bx, by, _, _ = BINS['recyclable']                            # bin yaw 0: its axis is +x
    along, lateral, heading = w.robot[0] - bx, w.robot[1] - by, math.atan2(math.sin(w.robot[2] - math.pi),
                                                                           math.cos(w.robot[2] - math.pi))
    if on_axis:
        tol = CFG['final_approach']['settle_band_m']
        assert along == pytest.approx(CFG['bin_place_distance_m'], abs=0.03 + tol)
        assert abs(lateral) <= CFG['bin_axis']['lateral_tol_m'] + tol
        assert abs(heading) <= CFG['bin_axis']['heading_tol_rad']
    else:                                                        # facing the centre, from the side
        assert math.hypot(along, lateral) == pytest.approx(CFG['bin_place_distance_m'], abs=0.06)
        assert abs(heading) > CFG['bin_axis']['heading_tol_rad']


def test_settle_heading():
    """bin_axis (C1): a mean heading error beyond tol_h fails the settle, one inside passes."""
    fa = CFG['final_approach']
    snap = lambda s: Snapshot(s, (0.0, 0.0, 0.0), {}, {}, 0.0, True)       # noqa: E731
    for eh, accepted in ((0.10, True), (0.14, None)):
        t = make(FakeWorld({}, {}), PATH)
        for k in range(int(fa['settle_s'] / DT) + 1):                        # sways 0.08 .. eh + (eh - 0.08)
            r = t.settle(snap(k * DT), 0.0, 0.0, 0.03, 0.03, None, 0.08 + (2 * (eh - 0.08) if k % 2 else 0.0), 0.12)
        assert r is accepted


def test_items_outside_the_allowed_area_are_never_targeted():
    items = dict(ITEMS, e={'cls': 'trash', 'x': 20.0, 'y': 11.0})         # seen, but in a forbidden area
    w = FakeWorld(items, dict(MATS, e='pet'))
    t = run(make(w, PATH, allowed=lambda x, y: y > 12.0), w)
    assert t.state == 'DONE' and w.known['e'].status == SEEN
    assert not any(r.get('item') == 'e' for r in w.log_records if r['event'] in ('target', 'pick'))


class PhantomWorld(FakeWorld):
    """An item whose map position moves with the robot (a localization/TF artefact): it stays
    1 m ahead-left of the robot whatever the robot does."""

    def snapshot(self):
        snap = super().snapshot()
        if 'ghost' in self.known:
            x, y, yaw = self.robot
            g = self.known['ghost']
            g.x, g.y = x + math.cos(yaw + 0.5), y + math.sin(yaw + 0.5)
        return snap


def test_phantom_item_is_given_up_quickly_and_the_robot_stays_put():
    w = PhantomWorld({'ghost': {'cls': 'trash', 'x': 5.0, 'y': 14.5}}, {'ghost': 'pet'})
    t = make(w, PATH)
    start = None
    while w.tick_no < 3000 and w.known.get('ghost', None) is None or (w.known['ghost'].status == SEEN
                                                                         and w.tick_no < 3000):
        t.tick(w.snapshot())
        if t.state == 'APPROACH' and t.sub == 'final' and start is None:
            start = (w.t, tuple(w.robot))
        w.step()
    g = w.known['ghost']
    assert (g.status, g.skip_reason) == (SKIPPED, 'no_progress')
    fa = CFG['final_approach']
    assert w.t - start[0] <= fa['progress_timeout_s'] + 2.0
    assert math.dist(w.robot[:2], start[1][:2]) <= fa['max_vx'] * (fa['progress_timeout_s'] + 2.0) + 0.01


def test_safety_pause_during_final_approach_is_not_no_progress():
    w = FakeWorld({'a': {'cls': 'trash', 'x': 8.0, 'y': 14.5}}, {'a': 'pet'})
    t = make(w, PATH)
    while not (t.state == 'APPROACH' and t.sub == 'final') and w.tick_no < 5000:
        t.tick(w.snapshot())
        w.step()
    pause_from = w.t
    w.safe = lambda now: not (pause_from <= now < pause_from + 3 * CFG['final_approach']['progress_timeout_s'])
    run(t, w)
    assert w.known['a'].status == PLACED


def test_fall_stops_everything_and_ends_the_run():
    w = FakeWorld(ITEMS, MATS)
    t = make(w, PATH)
    fell_at = None
    while t.state not in ('DONE', 'FELL') and w.tick_no < 20000:
        snap = w.snapshot()
        if w.known.get('a') is not None and w.known['a'].status == COLLECTED and fell_at is None:
            fell_at = w.t                               # fall right after the first store
        if fell_at is not None:
            snap.tilt_deg = 95.0
        t.tick(snap)
        w.step()
    assert t.state == 'FELL' and w.cmd == (0.0, 0.0, 0.0)
    calls = len(w.log_records)
    for _ in range(50):                                 # nothing happens any more
        snap = w.snapshot()
        snap.tilt_deg = 0.0                             # even if it "looks" upright again
        t.tick(snap)
        w.step()
    assert t.state == 'FELL' and len(w.log_records) == calls
    assert [r for r in w.log_records if r['event'] == 'fell'][0]['tilt_deg'] == 95.0


def test_fall_during_an_arm_action_cancels_it():
    w = FakeWorld(ITEMS, MATS)
    t = make(w, PATH)
    while t.state != 'PICK' or t.pending is None:
        t.tick(w.snapshot())
        w.step()
    handle = t.pending
    snap = w.snapshot()
    snap.tilt_deg = 40.0
    t.tick(snap)
    assert t.state == 'FELL' and handle.cancelled


def test_first_bin_fails_then_the_robot_walks_to_the_second():
    """A2b a2b_bin2: after the recyclable item failed, the residual one was placed from the recyclable
    bin's spot (bin_unreachable). The fake world refuses placing from further than the place distance."""
    w = FakeWorld(ITEMS, MATS, place_fail={'a'})
    t = make(w, PATH)
    placed_from = {}
    real_place = w.place

    def place(target, iid, bin_id, pose, frame='map'):
        if target == 'bin':
            placed_from[iid] = (bin_id, w.bin_dist(bin_id))
        return real_place(target, iid, bin_id, pose)
    w.place = place
    run(t, w)
    assert t.state == 'DONE' and w.known['b'].status == PLACED and w.known['b'].bin_id == 'residual'
    assert placed_from['b'][0] == 'residual'
    assert placed_from['b'][1] == pytest.approx(CFG['bin_place_distance_m'], abs=0.04)


@pytest.mark.parametrize('reapproach', [True, False])
def test_reapproach_before_each_place_undoes_the_creep(reapproach):
    """devpose s3: robot_lab crept 0.805 -> 0.70 m towards the bin over 3 places and the stowed gripper
    hooked on the rim. Two recyclable items (a, c); each place lets the robot creep 0.1 m in."""
    w = FakeWorld(ITEMS, MATS)
    t = make(w, PATH, cfg={**CFG, 'reapproach_before_place': reapproach})
    placed_from = []
    real_place = w.place

    def place(target, iid, bin_id, pose, frame='map'):
        if target == 'bin':
            placed_from.append((iid, w.bin_dist(bin_id)))
            bx, by, _, _ = BINS[bin_id]
            d = w.bin_dist(bin_id)
            w.robot[0] -= 0.1 * (w.robot[0] - bx) / d
            w.robot[1] -= 0.1 * (w.robot[1] - by) / d
        return real_place(target, iid, bin_id, pose)
    w.place = place
    run(t, w)
    assert t.state == 'DONE' and w.known['a'].status == PLACED and w.known['c'].status == PLACED
    recyclable = [d for iid, d in placed_from if iid in 'ac']
    assert len(recyclable) == 2
    assert recyclable[0] == pytest.approx(CFG['bin_place_distance_m'], abs=0.04)
    expected = CFG['bin_place_distance_m'] - (0.0 if reapproach else 0.1)
    assert recyclable[1] == pytest.approx(expected, abs=0.04)


def test_robot_backs_out_of_the_bin_before_navigating():
    """A2b a2b_bin2: facing the bin at the place distance, Nav2 saw 'collision ahead' and never moved."""
    w = FakeWorld(ITEMS, MATS)
    t = run(make(w, PATH, capacity=Capacity(1, 2.0, 0.05)), w)
    assert t.state == 'DONE' and all(w.known[i].status == PLACED for i in 'abc')
    assert w.nav_from_bin == 0                               # every Nav2 goal from outside the bin zone


def test_safety_pause_while_backing_out_stops_the_robot():
    w = FakeWorld({'a': {'cls': 'trash', 'x': 8.0, 'y': 14.5}}, {'a': 'pet'})
    t = make(w, [])
    while not (t.state == 'PLACE' and t.sub == 'leave') and w.tick_no < 10000:
        t.tick(w.snapshot())
        w.step()
    assert t.sub == 'leave'
    t.tick(w.snapshot())
    assert w.cmd[0] < 0.0                                     # backing out
    w.safe = lambda now: False
    t.tick(w.snapshot())
    assert w.cmd == (0.0, 0.0, 0.0) and w.calls_while_unsafe == 0


def test_item_not_in_the_basket_frees_its_slot_and_is_picked_again():
    """A2b a2b_full1: the tin fell back out of the basket; three unload attempts on an item 20 m
    away, and it kept using a compartment slot."""
    w = FakeWorld(ITEMS, MATS, lost={'a'})
    t = run(make(w, PATH), w)
    assert t.state == 'DONE'
    assert statuses(w)['a'] == (PLACED, 'recyclable')               # found again, placed on the next trip
    places = [r for r in w.log_records if r['event'] == 'place' and r['item'] == 'a']
    assert [r['success'] for r in places] == [False, True]          # no retries on a missing item
    assert any(r['event'] == 'lost_from_basket' and r['item'] == 'a' for r in w.log_records)
    assert not any(r['event'] == 'left_in_basket' for r in w.log_records)
    assert w.compartments == {'recyclable': [], 'residual': []}


def test_store_refused_as_full_puts_the_item_back_and_empties_the_basket_first():
    """Grasping found no spot that keeps the item below the rim (the count limit isn't reached)."""
    w = FakeWorld(ITEMS, MATS, store_full={'c'})
    t = run(make(w, PATH), w)
    assert t.state == 'DONE'
    s = statuses(w)
    assert s['a'] == (PLACED, 'recyclable') and s['c'] == (PLACED, 'recyclable')
    ev = [(r['event'], r.get('item')) for r in w.log_records]
    i = ev.index(('store', 'c'))
    states = [r['state'] for r in w.log_records[i:] if r['event'] == 'state']
    assert states[:2] == ['PUT_BACK', 'GO_TO_BIN']


def test_own_commands_change_no_faster_than_the_smoother_limits():
    """A2b falls: steps in the turn rate tip the robot; the task's final approaches and backing out
    are rate-limited like Nav2's velocity smoother (immediate zero only to stop)."""
    w = FakeWorld(ITEMS, MATS)
    run(make(w, PATH), w)
    lim = CFG['final_approach']['max_accel']
    assert len(w.cmds) > 50
    for (t0, a), (t1, b) in zip(w.cmds, w.cmds[1:]):
        if b == (0.0, 0.0, 0.0):
            continue
        dt = max(t1 - t0, DT)
        for k in range(3):
            assert abs(b[k] - a[k]) <= lim[k] * min(dt, 0.5) + 1e-9, (t1, a, b)


# --- B2: from one bin to the other ----------------------------------------------------------
TWO_BINS = {'a': {'cls': 'trash', 'x': 8.0, 'y': 14.5}, 'b': {'cls': 'trash', 'x': 9.0, 'y': 14.0}}
TWO_MATS = {'a': 'pet', 'b': 'residual'}


def phases(world):
    """Event log as (state, sub) between the first and the last bin place."""
    ev = [r for r in world.log_records if r['event'] in ('place', 'bin_step', 'bin_step_done', 'bin_step_failed')]
    return [r['event'] for r in ev]


def test_bins_side_by_side_are_reached_with_a_sideways_step():
    """B2 (A3: 3 of 7 falls on the walk between the bins): no back-out, no turn, no Nav2 goal."""
    assert CFG['bin_placement'] == 'step'
    w = FakeWorld(TWO_BINS, TWO_MATS)
    t = make(w, PATH)
    navs, real_nav = [], w.nav_to

    def nav_to(x, y, yaw):
        navs.append((w.t, x, y))
        return real_nav(x, y, yaw)
    w.nav_to = nav_to
    placed_from, real_place = {}, w.place

    def place(target, iid, bin_id, pose, frame='map'):
        if target == 'bin':
            placed_from[iid] = (bin_id, w.bin_dist(bin_id), w.t)
        return real_place(target, iid, bin_id, pose)
    w.place = place
    run(t, w)
    assert t.state == 'DONE' and statuses(w)['a'] == (PLACED, 'recyclable') and statuses(w)['b'] == (PLACED, 'residual')
    assert phases(w) == ['place', 'bin_step', 'bin_step_done', 'place']
    for bin_id, dist, _ in placed_from.values():
        assert dist == pytest.approx(CFG['bin_place_distance_m'], abs=0.04)
    t0, t1 = sorted(v[2] for v in placed_from.values())
    assert not [n for n in navs if t0 < n[0] < t1]                       # no Nav2 between the bins
    step = [c for tc, c in w.cmds if t0 < tc < t1 and c != (0.0, 0.0, 0.0)]
    assert step and max(abs(c[1]) for c in step) <= CFG['bin_step']['max_vy'] + 1e-9
    assert max(abs(c[2]) for c in step) < 0.01 and min(c[0] for c in step) > -0.02   # no turn, no back-out


def test_walk_between_the_bins_is_the_baseline():
    w = FakeWorld(TWO_BINS, TWO_MATS)
    t = run(make(w, PATH, cfg=dict(CFG, bin_placement='walk')), w)
    assert t.state == 'DONE' and statuses(w)['b'] == (PLACED, 'residual')
    assert phases(w) == ['place', 'place']
    assert w.nav_from_bin == 0


def test_step_without_progress_backs_out_and_walks():
    """The robot doesn't move sideways (blocked, or the controller won't): after the final approach's
    no-progress time the task backs out and Nav2 walks to the other bin."""
    w = FakeWorld(TWO_BINS, TWO_MATS)
    t = make(w, PATH)
    real_step = w.step

    def step():
        if t.state == 'PLACE' and t.sub == 'step':
            w.cmd = (w.cmd[0], 0.0, w.cmd[2])
        real_step()
    w.step = step
    run(t, w)
    assert t.state == 'DONE' and statuses(w)['b'] == (PLACED, 'residual')
    assert phases(w) == ['place', 'bin_step', 'bin_step_failed', 'place']
    assert w.nav_from_bin == 0


def robot_lab_bin_step(band, no_forward=None):
    """Fake robot_lab (C1 log h3-h3d): stands at a backward part with a sideways one, drifts forward
    0.04 m/s stepping sideways. Returns the world and the commands sent during the step."""
    w = FakeWorld(TWO_BINS, TWO_MATS)
    nf = CFG['bin_step']['no_forward'] if no_forward is None else no_forward
    t = make(w, PATH, cfg=dict(CFG, bin_step=dict(CFG['bin_step'], back_band_m=band, no_forward=nf)))
    real_step, sent = w.step, []

    def step():
        if t.state == 'PLACE' and t.sub == 'step':
            vx, vy, wz = w.cmd
            sent.append(w.cmd)
            if vx < -0.005 and abs(vy) > 0.005:
                w.cmd = (0.0, 0.0, wz)
            elif abs(vy) > 0.01:
                w.cmd = (vx + 0.04, vy, wz)
        real_step()
    w.step = step
    run(t, w)
    return w, t, sent


def test_bin_step_sends_no_back_sideways_command():
    assert CFG['bin_step']['back_band_m'] > 0.0
    w, t, sent = robot_lab_bin_step(0.0, no_forward=False)                # B2: steers back while stepping
    assert phases(w) == ['place', 'bin_step', 'bin_step_failed', 'place']
    w, t, sent = robot_lab_bin_step(CFG['bin_step']['back_band_m'])
    assert t.state == 'DONE' and statuses(w)['b'] == (PLACED, 'residual')
    assert phases(w) == ['place', 'bin_step', 'bin_step_done', 'place']
    assert sent and not [c for c in sent if c[0] < -1e-9 and abs(c[1]) > 1e-9]
    assert [c for c in sent if c[0] < -1e-9]                              # it did back straight


def test_bin_step_sends_no_forward_command():
    """devref: the step started with +0.08 forward (min speed) and the sideways drift took the robot
    0.13 m nearer the bins; with no_forward short of the pose is left to the final approach."""
    assert CFG['bin_step']['no_forward']
    w, t, sent = robot_lab_bin_step(CFG['bin_step']['back_band_m'])
    assert phases(w) == ['place', 'bin_step', 'bin_step_done', 'place']
    assert sent and max(c[0] for c in sent) <= 0.0
    _, _, sent = robot_lab_bin_step(CFG['bin_step']['back_band_m'], no_forward=False)
    assert max(c[0] for c in sent) > 0.0                                   # as B2: it steers forward too


def test_safety_pause_during_the_step_stops_the_robot_and_is_not_no_progress():
    w = FakeWorld(TWO_BINS, TWO_MATS)
    t = make(w, PATH)
    while not (t.state == 'PLACE' and t.sub == 'step') and w.tick_no < 20000:
        t.tick(w.snapshot())
        w.step()
    for _ in range(5):
        t.tick(w.snapshot())
        w.step()
    assert abs(w.cmd[1]) > 0.0
    w.safe = lambda now: now < w.t                         # unsafe from now on ...
    for _ in range(int(2 * CFG['final_approach']['progress_timeout_s'] / DT)):
        t.tick(w.snapshot())
        w.step()
    assert w.cmd == (0.0, 0.0, 0.0) and w.calls_while_unsafe == 0 and t.sub == 'step'
    w.safe = lambda now: True                              # ... then ok again: the step goes on
    run(t, w)
    assert t.state == 'DONE' and phases(w) == ['place', 'bin_step', 'bin_step_done', 'place']


def test_bins_apart_are_walked_to():
    w = FakeWorld(TWO_BINS, TWO_MATS)
    bins = dict(BINS, residual=(4.0, 18.0, 0.5, 0.0))
    t = Task(w, CFG, GRASP, Capacity(5, 2.0, 0.2), PATH, bins)
    real_place = w.place
    w.place = lambda target, iid, bin_id, pose, frame='map': (Handle(w, 3, (True, 'ok')) if target == 'bin'
                                                 else real_place(target, iid, bin_id, pose))
    run(t, w)
    assert t.state == 'DONE' and phases(w) == ['place', 'place']


# --- B3: no Nav2 goal from a footprint on a lethal cell -------------------------------------
FOOTPRINT = [(0.38, 0.20), (0.38, -0.20), (-0.30, -0.20), (-0.30, -0.17), (-0.42, -0.17), (-0.42, 0.17),
             (-0.30, 0.17), (-0.30, 0.20)]
BLOB = (8.05, 14.85, 0.30)          # a distractor's lethal cells next to item 'a' (8.0, 14.5)


def free(x, y):
    return math.hypot(x - BLOB[0], y - BLOB[1]) > BLOB[2]


def escape_run(cfg=None, safe=None):
    w = FakeWorld({'a': {'cls': 'trash', 'x': 8.0, 'y': 14.5}}, {'a': 'pet'})
    t = Task(w, cfg or CFG, GRASP, Capacity(5, 2.0, 0.2), PATH, BINS, allowed=free, footprint=FOOTPRINT)
    starts, real_nav = [], w.nav_to

    def nav_to(x, y, yaw):
        starts.append((w.t, t.outline_clear(tuple(w.robot))))
        return real_nav(x, y, yaw)
    w.nav_to = nav_to
    if safe:
        w.safe = safe
    return w, t, starts


def test_outline_check_is_nav2s():
    """Nav2 footprintCost: the polygon's edges only; an obstacle wholly inside doesn't count."""
    t = Task(None, CFG, GRASP, Capacity(5, 2.0, 0.2), [], BINS, footprint=FOOTPRINT,
             allowed=lambda x, y: math.hypot(x - 1.0, y) > 0.05)
    m = CFG['escape']['outline_margin_m']
    assert t.outline_clear((1.0, 0.0, 0.0))                        # inside, clear of the edges
    assert not t.outline_clear((1.0 - 0.38 - m, 0.0, 0.0))         # on the front edge (+ margin)
    assert not t.outline_clear((1.0, 0.20 + m, 0.0))               # on a side edge (+ margin)
    assert not t.outline_clear((1.0 - 0.38 - 0.09, 0.0, 0.0))      # exact edge 9 cm off: clear for Nav2, not with the margin
    assert t.outline_clear((0.0, 0.0, 0.0))


def test_final_approach_into_a_lethal_blob_is_retraced_before_nav2():
    """A3 seeds 4, 6, dev 101: the item's final approach ended with the footprint on a distractor's
    lethal cells; Nav2 then refused every goal. Now the next goal starts from a clear outline."""
    assert CFG['nav_start'] == 'escape'
    w, t, starts = escape_run()
    run(t, w)
    assert t.state == 'DONE' and statuses(w)['a'] == (PLACED, 'recyclable')
    ev = [r for r in w.log_records if r['event'] in ('escape', 'escape_done')]
    assert ev and ev[0]['event'] == 'escape' and ev[1]['event'] == 'escape_done' and ev[1]['turn_free']
    assert all(ok for _, ok in starts)                             # every Nav2 goal from a clear outline
    t_esc = ev[0]['t']
    back = [c for tc, c in w.cmds if ev[0]['t'] <= tc <= ev[1]['t'] and c != (0.0, 0.0, 0.0)]
    assert back and min(c[0] for c in back) < 0.0                  # backed out the way it came
    assert t_esc > [r['t'] for r in w.log_records if r['event'] == 'store'][0]


def test_without_escape_nav2_starts_on_the_blob():
    w, t, starts = escape_run(cfg=dict(CFG, nav_start='none'))
    run(t, w)
    assert not any(r['event'] == 'escape' for r in w.log_records)
    assert not all(ok for _, ok in starts)                         # baseline A3: a goal from a lethal outline


def test_safety_pause_during_the_escape_stops_the_robot():
    w, t, starts = escape_run()
    while not any(r['event'] == 'escape' for r in w.log_records) and w.tick_no < 20000:
        t.tick(w.snapshot())
        w.step()
    for _ in range(3):
        t.tick(w.snapshot())
        w.step()
    w.safe = lambda now: False
    for _ in range(50):
        t.tick(w.snapshot())
        w.step()
    assert w.cmd == (0.0, 0.0, 0.0) and w.calls_while_unsafe == 0
    w.safe = lambda now: True
    run(t, w)
    assert t.state == 'DONE' and all(ok for _, ok in starts)


def test_fall_during_the_escape_stops_and_ends_the_run():
    w, t, _ = escape_run()
    while not any(r['event'] == 'escape' for r in w.log_records) and w.tick_no < 20000:
        t.tick(w.snapshot())
        w.step()
    snap = w.snapshot()
    snap.tilt_deg = 40.0
    t.tick(snap)
    assert t.state == 'FELL' and w.cmd == (0.0, 0.0, 0.0)


def test_escape_without_a_trail_goes_straight_to_a_turn_free_pose():
    """On a lethal cell without own moves to retrace (e.g. pushed there): straight back until it can turn."""
    w = FakeWorld({}, {})
    w.robot = [7.55, 14.85, 0.0]                                   # front edge (+ margin) in the blob
    t = Task(w, CFG, GRASP, Capacity(5, 2.0, 0.2), [(12.0, 14.85)], BINS, allowed=free, footprint=FOOTPRINT)
    assert not t.outline_clear(tuple(w.robot))
    starts, real_nav = [], w.nav_to
    w.nav_to = lambda x, y, yaw: (starts.append(t.outline_clear(tuple(w.robot))), real_nav(x, y, yaw))[1]
    run(t, w, max_ticks=600)
    done = [r for r in w.log_records if r['event'] == 'escape_done']
    assert done and done[0]['turn_free'] and done[0]['stage'] == 1
    assert done[0]['moved_m'] <= CFG['escape']['straight_max_m'] + 0.05 and done[0]['robot'][0] < 7.55   # went back
    assert starts and starts[0]


def test_trail_has_no_loops():
    """In to the bin and back out: the trail shrinks back to the start, so an escape never retraces
    towards the bin."""
    t = Task(FakeWorld({}, {}), CFG, GRASP, Capacity(5, 2.0, 0.2), [], BINS)
    for k in range(8):
        t.record((2.7 - 0.06 * k, 14.0, math.pi))                 # in: 2.70 -> 2.28
    assert len(t.trail) == 8
    for k in range(8):
        t.record((2.28 + 0.06 * k, 14.0, math.pi))                # back out the same way
    assert len(t.trail) == 1 and t.trail[0][0] == pytest.approx(2.7)


def test_escape_turns_on_the_spot_when_a_heading_is_clear():
    """b2_bins seed 8: Nav2 stopped in a corridor between the lifeguard tower's lethal cells and the
    geofence edge, outline on lethal cells at its heading, clear when facing along the corridor."""
    w = FakeWorld({}, {})
    w.robot = [15.17, 18.02, 0.6]
    corridor = lambda x, y: 17.70 < y < 18.35                      # noqa: E731
    t = Task(w, CFG, GRASP, Capacity(5, 2.0, 0.2), [(20.0, 18.0)], BINS, allowed=corridor, footprint=FOOTPRINT)
    assert not t.outline_clear(tuple(w.robot)) and t.outline_clear((15.17, 18.02, 0.0))
    run(t, w, max_ticks=600)
    done = [r for r in w.log_records if r['event'] == 'escape_done']
    # a corridor too narrow to turn in anywhere: best effort, turn to a clear heading (stage 2)
    assert done and done[0]['clear'] and not done[0]['turn_free'] and done[0]['stage'] == 2
    assert done[0]['moved_m'] < 0.05


def test_escape_leaves_a_pocket_too_narrow_to_turn_in():
    """devb3 seed 6: between a seaweed's and a rock's lethal cells (free strip ~0.75 m) the outline was
    clear at the robot's heading, but RPP's turn towards its path collided (it projects rotations too):
    every goal failed. Now the robot drives along the strip until it can turn."""
    w = FakeWorld({}, {})
    w.robot = [22.56, 8.64, 0.25]
    lethal = [((21.56, 22.31), (7.20, 8.20)), ((22.06, 22.81), (8.96, 9.70))]     # the two blobs (x, y ranges)
    free = lambda x, y: not any(a <= x <= b and c <= y <= d for (a, b), (c, d) in lethal)   # noqa: E731
    t = Task(w, CFG, GRASP, Capacity(5, 2.0, 0.2), [(12.0, 8.6)], BINS, allowed=free, footprint=FOOTPRINT)
    assert t.outline_clear(tuple(w.robot)) and not t.turn_free(tuple(w.robot))
    starts, real_nav = [], w.nav_to
    w.nav_to = lambda x, y, yaw: (starts.append(t.turn_free(tuple(w.robot))), real_nav(x, y, yaw))[1]
    run(t, w, max_ticks=600)
    done = [r for r in w.log_records if r['event'] == 'escape_done']
    assert done and done[0]['turn_free'] and done[0]['stage'] == 1 and starts and starts[0]
    esc = done[0]['robot']
    assert abs(esc[1] - 8.64) < 0.2 and abs(esc[0] - 22.56) > 0.2                  # moved along the strip


def freeze_planar(w, when):
    """The walking controller ignores every planar command while when() (robot_lab on small
    backward / sideways moves, B4); turning still works."""
    real_step = w.step

    def step():
        vx, vy, wz = w.cmd
        if when():
            w.cmd = (0.0, 0.0, wz)
        real_step()
        w.cmd = (vx, vy, wz)
    w.step = step


def test_escape_ends_when_the_controller_does_not_move():
    """b4_robot_lab s0, s1: an escape step the controller didn't make stalled the run for > 200 s.
    Now the escape ends after progress_timeout_s without progress and Nav2 tries anyway."""
    w, t, starts = escape_run()
    freeze_planar(w, lambda: any(r['event'] == 'escape' for r in w.log_records))
    run(t, w)
    done = [r for r in w.log_records if r['event'] == 'escape_done']
    esc = [r for r in w.log_records if r['event'] == 'escape']
    assert done and done[0]['stalled'] and not done[0]['turn_free']
    assert done[0]['t'] - esc[0]['t'] <= CFG['final_approach']['progress_timeout_s'] + 2.0
    assert t.state == 'DONE'


def jitter_map_pose(w, amp):
    """The map pose jumps by +-amp every tick (the EKF's GNSS corrections); odom holds the true pose."""
    real, n = w.snapshot, [0]

    def snapshot():
        snap = real()
        n[0] += 1
        x, y, yaw = snap.robot
        snap.local_robot = (x, y, yaw)
        snap.robot = (x + amp * (-1) ** n[0], y, yaw)
        return snap
    w.snapshot = snapshot


def escape_moved(frame, amp):
    w, t, _ = escape_run(cfg=dict(CFG, escape=dict(CFG['escape'], travel_frame=frame)))
    jitter_map_pose(w, amp)
    run(t, w)
    done = [r for r in w.log_records if r['event'] == 'escape_done']
    assert done and done[0]['turn_free']
    return done[0]['moved_m']


def test_escape_distance_ignores_map_pose_jitter():
    """devesc s1: standing still the EKF map pose adds up 2.18 m per 10 s, so max_m ended every escape after 9 s.
    `odom` (the default) measures what was walked; the jitter barely changes it. `map` counts it."""
    assert CFG['escape']['travel_frame'] == 'odom'
    assert escape_moved('odom', 0.02) == pytest.approx(escape_moved('odom', 0.0), abs=0.05)
    assert escape_moved('map', 0.02) > 1.5 * escape_moved('odom', 0.02)


def test_escape_turning_on_the_spot_is_progress():
    w, t, _ = escape_run()
    e = Escape(t, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    cfg = {**CFG['final_approach'], **CFG['escape']}
    target, dt = (0.0, 0.0, 1.5), cfg['progress_timeout_s'] / 2
    assert not e.stalled(target, 0.0, 1.5, 0.0, cfg)
    assert not e.stalled(target, 0.0, 1.0, dt, cfg)                # turning
    assert not e.stalled(target, 0.0, 0.5, 2 * dt + 0.1, cfg)
    assert not e.stalled(target, 0.0, 0.5, 4 * dt, cfg)           # < progress_timeout_s since the last turn
    assert e.stalled(target, 0.0, 0.5, 4 * dt + 0.2, cfg)         # stopped turning


def test_bin_approach_without_progress_renavigates_then_leaves_the_items():
    """b4_robot_lab s2: the bin's final approach never converged and had no timeout (stall). Now each
    attempt ends after progress_timeout_s, Nav2 walks to the standoff again, and after nav_retries
    the bin's items stay in the basket; the run still finishes."""
    w = FakeWorld({'a': {'cls': 'trash', 'x': 8.0, 'y': 14.5}}, {'a': 'pet'})
    t = make(w, PATH)
    freeze_planar(w, lambda: t.state == 'GO_TO_BIN' and t.sub == 'final')
    run(t, w)
    fails = [r for r in w.log_records if r['event'] == 'bin_approach_failed']
    assert len(fails) == CFG['nav_retries'] + 1
    assert any(r['event'] == 'left_in_basket' and r['items'] == ['a'] for r in w.log_records)
    assert t.state == 'DONE'


class EstimateWorld(FakeWorld):
    """The map pose is an estimate: true pose + an offset that jumps by `jump` (m, in x) once the item
    is known (GNSS fusion moving map -> odom); odom = the true pose, items and bins detected there."""

    def __init__(self, *a, jump=0.4, **k):
        super().__init__(*a, **k)
        self.jump, self.offset = jump, 0.0

    def snapshot(self):
        snap = super().snapshot()
        if self.known:
            self.offset = self.jump
        x, y, yaw = self.robot
        snap.robot = (x + self.offset, y, yaw)
        # the world model holds positions seen before the jump: the true ones
        snap.local_robot = (x, y, yaw)
        snap.local_items = {i: (v.x, v.y, v.z, 0.0) for i, v in self.known.items()}
        snap.local_bins = {b: BINS[b] for b in BINS}
        return snap


def in_reach(world, ix, iy):
    x, y, yaw = world.robot
    c, s = math.cos(yaw), math.sin(yaw)
    rx, ry = c * (ix - x) + s * (iy - y), -s * (ix - x) + c * (iy - y)
    return GRASP['reach_x_m'][0] <= rx <= GRASP['reach_x_m'][1] and abs(ry) <= GRASP['reach_y_max_m']


@pytest.mark.parametrize('mode, reach', [('odom', True), ('map', False)])
def test_close_range_in_odom_survives_a_map_jump(mode, reach):
    """B4: the item was seen before the map estimate moved by 0.4 m. In odom the final approach still
    ends with the item in reach and the pick goal is in odom; on the map it ends 0.4 m off."""
    w = EstimateWorld({'a': {'cls': 'trash', 'x': 8.0, 'y': 14.5}}, {'a': 'pet'})
    picks = []
    pick = w.pick
    w.pick = lambda iid, pose, size, frame='map': picks.append((pose, frame)) or pick(iid, pose, size, frame)
    t = make(w, PATH, cfg=dict(CFG, close_range=mode))
    while t.state != 'PICK' and w.tick_no < 5000:
        t.tick(w.snapshot())
        w.step()
    assert t.state == 'PICK'
    assert in_reach(w, 8.0, 14.5) == reach
    t.tick(w.snapshot())
    assert picks[-1][1] == mode


def test_close_range_without_a_fresh_detection_uses_the_map():
    w = EstimateWorld({'a': {'cls': 'trash', 'x': 8.0, 'y': 14.5}}, {'a': 'pet'}, jump=0.0)
    t = make(w, PATH)
    snap = w.snapshot()
    snap.local_items = {}
    it = ItemView('a', 'trash', 8.0, 14.5, 0.03)
    robot, pose, frame = t.item_target(snap, it)
    assert (robot, frame) == (snap.robot, 'map') and pose[:2] == (8.0, 14.5)


def test_bin_seen_gives_the_other_bin_by_the_layout():
    """Only the recyclable bin seen (in a frame rotated by 90 degrees): the residual bin follows from
    the known layout (1.2 m beside it in the map)."""
    w = FakeWorld({}, {})
    t = make(w, PATH)
    snap = w.snapshot()
    snap.local_robot = (0.0, 0.0, 0.0)
    rx, ry, rz, ryaw = BINS['recyclable']
    snap.local_bins = {'recyclable': (10.0, 20.0, 0.3, ryaw + math.pi / 2)}
    _, (x, y, z, yaw), frame = t.bin_target(snap, 'residual')
    dx, dy = BINS['residual'][0] - rx, BINS['residual'][1] - ry
    assert frame == 'odom'
    assert math.isclose(x, 10.0 - dy, abs_tol=1e-9) and math.isclose(y, 20.0 + dx, abs_tol=1e-9)
    assert math.isclose(z, 0.3 + BINS['residual'][2] - rz) and math.isclose(yaw, ryaw + math.pi / 2)


def test_bin_seen_long_ago_follows_the_fresher_bin():
    """Both bins detected, the residual one long ago (odom has drifted since): with bin_reference
    `freshest` its pose follows the recyclable one's fresh detection, with `own` it is the old one."""
    w = FakeWorld({}, {})
    snap = w.snapshot()
    snap.local_robot = (0.0, 0.0, 0.0)
    rx, ry, rz, ryaw = BINS['recyclable']
    stale = (BINS['residual'][0] + 0.16, BINS['residual'][1], BINS['residual'][2], BINS['residual'][3])
    snap.local_bins = {'recyclable': BINS['recyclable'], 'residual': stale}
    snap.local_bins_seen = {'recyclable': 770.0, 'residual': 300.0}
    _, pose, _ = make(w, PATH).bin_target(snap, 'residual')
    assert all(math.isclose(a, b, abs_tol=1e-9) for a, b in zip(pose, BINS['residual']))
    _, pose, _ = make(w, PATH).bin_target(snap, 'recyclable')         # the fresh one is its own
    assert pose == BINS['recyclable']
    _, pose, _ = make(w, PATH, cfg={**CFG, 'bin_reference': 'own'}).bin_target(snap, 'residual')
    assert pose == stale
    snap.local_bins_seen = {'recyclable': 300.0, 'residual': 770.0}
    _, pose, _ = make(w, PATH).bin_target(snap, 'residual')
    assert pose == stale


def test_full_run_with_a_moving_map_estimate():
    """The whole cycle with the map estimate off by 0.4 m: everything collected and placed."""
    w = EstimateWorld(ITEMS, MATS)
    run(make(w, PATH), w)
    trash = [i for i, m in MATS.items() if m != 'distractor']
    assert all(w.known[i].status == PLACED for i in trash)


@pytest.mark.parametrize('order', ['last_first', 'first_first'])
def test_unload_order_takes_the_last_stored_item_first(order):
    w = FakeWorld(ITEMS, MATS)
    run(make(w, PATH, cfg=dict(CFG, unload_order=order)), w)
    places = [r['item'] for r in w.log_records if r['event'] == 'place' and r['bin'] == 'recyclable']
    assert places == (['c', 'a'] if order == 'last_first' else ['a', 'c'])    # a stored before c


def test_an_item_no_compartment_takes_is_put_back_and_skipped():
    """B5b: the grasping node refuses an item every time (store.check_unload_margin: too wide to unload from
    the centre landed off by the margin): it is put back, the basket emptied, then skipped compartment_full;
    the rest is collected and the task ends."""
    items = {'a': {'cls': 'trash', 'x': 8.0, 'y': 14.5}, 'b': {'cls': 'trash', 'x': 15.0, 'y': 13.0},
             'c': {'cls': 'trash', 'x': 12.0, 'y': 15.0}}
    w = FakeWorld(items, {'a': 'residual', 'b': 'residual', 'c': 'pet'})

    class Always(set):
        def discard(self, x):
            pass
    w.store_full = Always({'a'})
    t = run(make(w, PATH, capacity=Capacity(1, 2.0, 0.05)), w)
    assert t.state == 'DONE'
    assert (w.known['a'].status, w.known['a'].skip_reason) == (SKIPPED, 'compartment_full')
    assert w.known['b'].status == PLACED and w.known['c'].status == PLACED


# --- C4 close look (fsm.inspect) ------------------------------------------------------------------
INSPECT_CFG = dict(CFG, inspect=dict(CFG['inspect'], mode='ground_truth'))
CANDIDATES = {k: dict(v, cls='candidate') for k, v in ITEMS.items()}       # C3: class-agnostic detections


def test_inspect_off_by_default():
    assert CFG['inspect']['mode'] == 'off'
    w = FakeWorld(ITEMS, MATS)
    run(make(w, PATH), w)
    assert w.inspects == []


def test_inspected_candidates_are_sorted_and_distractors_skipped_unpicked():
    w = FakeWorld(CANDIDATES, MATS)
    t = run(make(w, PATH, cfg=INSPECT_CFG), w)
    assert t.state == 'DONE'
    s = statuses(w)
    assert s['a'] == (PLACED, 'recyclable') and s['b'] == (PLACED, 'residual') and s['c'] == (PLACED, 'recyclable')
    assert s['d'][0] == SKIPPED and w.known['d'].skip_reason == 'distractor'
    assert w.known['d'].object_class == 'distractor' and w.known['a'].object_class == 'trash'
    assert 'd' not in [p[0] for p in w.picks]
    assert sorted(w.inspects) == ['a', 'b', 'c', 'd']
    assert w.calls_while_unsafe == 0


def test_inspect_finds_nothing_skips_not_found():
    w = FakeWorld(CANDIDATES, MATS)
    w.vanished.add('a')
    run(make(w, PATH, cfg=INSPECT_CFG), w)
    assert w.known['a'].status == SKIPPED and w.known['a'].skip_reason == 'not_found'
    assert 'a' not in [p[0] for p in w.picks]


def test_pick_uses_the_inspected_pose_and_size_and_retries_without_reinspecting():
    w = FakeWorld(CANDIDATES, MATS, pick_fail={'a': 2})
    run(make(w, PATH, cfg=INSPECT_CFG), w)
    assert w.inspects.count('a') == 1
    picks = [p for p in w.picks if p[0] == 'a']
    assert len(picks) == 3 and all(p[2] == (0.1, 0.06, 0.05) for p in picks)
    assert picks[0][1][2:] == (0.04, 0.3)                          # z and yaw of the close look
    assert w.known['a'].status == PLACED


def test_inspect_faces_the_item_first():
    w = FakeWorld({'a': {'cls': 'candidate', 'x': 8.0, 'y': 14.5}}, {'a': 'pet'})
    task = make(w, [(6.0, 14.0)], cfg=INSPECT_CFG)
    yaw_at = []
    orig = w.inspect

    def spy(iid, pose, frame='map'):
        x, y, yaw = w.robot
        yaw_at.append(abs(math.remainder(math.atan2(pose[1] - y, pose[0] - x) - yaw, 2 * math.pi)))
        return orig(iid, pose, frame)
    w.inspect = spy
    run(task, w)
    assert yaw_at and yaw_at[0] <= CFG['inspect']['face_tol_rad'] + 0.02


def turn_after_stop_world(turn_rad=0.15, turn_s=1.5, walk_mps=0.05):
    """robot_lab keeps turning left for 1-2 s after it stops from a forward walk (C1 H15, b6_moveit: yaw +0.048
    rad median over the settle second, p90 +0.18; the item at y -0.042 median at PICK, -0.055 2 s later); a stop
    after a small correction (vx below walk_mps) doesn't."""
    w = FakeWorld({'a': {'cls': 'trash', 'x': 8.0, 'y': 14.5}}, {'a': 'pet'})
    state = {'last': (0.0, 0.0, 0.0), 'until': -1.0, 'peak': 0.0}
    real_step = w.step

    def step():
        state['peak'] = max(state['peak'], w.cmd[0])
        if w.cmd == (0.0, 0.0, 0.0) and state['last'] != w.cmd:
            if state['peak'] >= walk_mps:
                state['until'] = w.t + turn_s
            state['peak'] = 0.0
        state['last'] = w.cmd
        real_step()
        if w.t <= state['until'] and w.cmd == (0.0, 0.0, 0.0):
            w.robot[2] += turn_rad / turn_s * DT
    w.step = step
    return w


@pytest.mark.parametrize('final', [False, True])
def test_settle_final_waits_out_the_turn_after_a_stop(final):
    """settle_final (C1 H15): the mean over settle_s accepts while the turn after the stop goes on, and the
    item ends up beyond the window during the pick (off); with it on the task waits for the turn to end,
    sees the error, corrects and picks with the item inside the window."""
    cfg = copy.deepcopy(CFG)
    if not final:
        cfg['final_approach']['settle_final'] = None
    assert CFG['final_approach']['settle_final']
    w = turn_after_stop_world()
    t = make(w, PATH, cfg=cfg)
    while t.state != 'PICK' and ('a' not in w.known or w.known['a'].status == SEEN) and w.tick_no < 5000:
        t.tick(w.snapshot())
        w.step()
    assert t.state == 'PICK'
    for _ in range(int(1.5 / DT)):                  # the arm plans and moves while the robot stands
        w.step()
    _, y = to_robot(tuple(w.robot), 8.0, 14.5)
    fa = cfg['final_approach']
    if final:
        assert abs(y) <= fa['tolerance_m'] + fa['settle_band_m']
    else:
        assert y < -(fa['tolerance_m'] + fa['settle_band_m'])


def escape_path_error(frame, jump):
    """The map pose jumps by `jump` (x) when the escape starts (a GNSS correction); odom holds the true pose.
    Returns the escape's largest distance from the path the robot really walked in (true poses)."""
    w, t, _ = escape_run(cfg=dict(CFG, escape=dict(CFG['escape'], trail_frame=frame)))
    real, walked, err = w.snapshot, [], []

    def snapshot():
        snap = real()
        x, y, yaw = snap.robot
        snap.local_robot = (x, y, yaw)
        escaping = isinstance(t.pending, Escape)
        if escaping:
            snap.robot = (x + jump, y, yaw)
            if t.pending.stage == 0 and t.trail:                 # retracing the trail
                err.append(min(math.dist((x, y), p) for p in walked))
        elif t.trail:
            walked.append((x, y))
        return snap
    w.snapshot = snapshot
    run(t, w)
    assert t.state == 'DONE' and any(r['event'] == 'escape' for r in w.log_records) and err
    return max(err)


def test_escape_trail_in_odom_ignores_a_map_pose_jump():
    """c1_b5_ekf s3, s1: the trail was recorded in map; between recording and retracing the EKF pose moved
    0.1-0.3 m, so retracing walked the robot that far off its way out, also towards the bin. `odom` retraces
    the way it really came; `map` (the default, B3) is off by the jump."""
    assert CFG['escape']['trail_frame'] == 'map'
    assert escape_path_error('odom', 0.15) < 0.03                 # 0.007 (0.005 without the jump)
    assert escape_path_error('map', 0.15) > 0.08                  # 0.104
