"""B6 (notes/briefs/B6.md S3): planner:=b5 (B5's node and check, unchanged) gives B5's plans exactly; MoveIt paths count only if B5's
check passes them; the timing of a planned move keeps the joint speed cap and resumes on its path."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('pinocchio')

from b5_plans import REFUSED_HELD, plans  # noqa: E402
from test_arm import LIMITS, ROW  # noqa: E402

from grasping.arm import Arm  # noqa: E402
from grasping.collision import Collision, State  # noqa: E402
from grasping.moveit_planner import path_key, plan_move, plan_paths, timed_points  # noqa: E402
from grasping.path_check import check_path, scan_path  # noqa: E402
from grasping.sequence import Step, store_steps  # noqa: E402

DATA = Path(__file__).parent / 'data'
VMAX = ROW['max_joint_speed_radps']


@pytest.fixture(scope='module')
def arm():
    return Arm(LIMITS['variant'], ROW['ik_restarts'], ROW['ik_tolerance_m'], seed=0)


@pytest.fixture(scope='module')
def col(arm):
    return Collision.from_config(arm, ROW['collision'])


class FakePlanner:
    """Yields the given attempts for every move: callables (qa, qb) -> points, or None (planner failed)."""

    def __init__(self, *attempts):
        self.attempts, self.vmax, self.calls = attempts, VMAX, []

    def plan(self, qa, qb, state, phase):
        for k, make in enumerate(self.attempts):
            self.calls.append((phase, k))
            if make is None:
                yield {'planner': f'fake{k}', 'ok': False, 'plan_s': 0.01, 'error': '-1'}
                continue
            pts = make(np.asarray(qa), np.asarray(qb))
            t = [0.0]
            for a, b in zip(pts[:-1], pts[1:]):
                t.append(t[-1] + float(np.max(np.abs(np.asarray(b) - a))) / VMAX)
            yield {'planner': f'fake{k}', 'ok': True, 'plan_s': 0.01, 'points': pts, 'times': t}


def straight(qa, qb, n=4):
    return [qa + s * (qb - qa) for s in np.linspace(0, 1, n + 1)]


def through_body(qa, qb):
    """A detour that swings the shoulder far back: the arm into the trunk."""
    mid = (qa + qb) / 2
    mid[1] = -1.8
    return [qa, mid, qb]


def test_scripted_plans_are_b5s(arm, col):
    """planner:=b5: the plans of 1be73b8, exactly (B6 leaves collision.py, sequence.py and node.py as B5 ran them)."""
    ref = json.loads((DATA / 'plans_1be73b8.json').read_text())
    got = json.loads(json.dumps(plans()))
    assert got == ref


def test_without_a_moveit_path_the_verdict_is_b5s(arm, col):
    """No MoveIt path: every move falls back to the straight line, so plan_paths' verdict is check_steps'."""
    def by_paths(col, steps, start, state):
        return plan_paths(col, FakePlanner(None), steps, start, state)[0]
    ref = json.loads((DATA / 'plans_1be73b8.json').read_text())
    got = json.loads(json.dumps(plans(by_paths)))
    assert got['pick'] == ref['pick'] and got['unload'] == ref['unload']
    assert [s[:2] for s in got['store']] == [s[:2] for s in ref['store']]
    assert got['refused'][0] is not None and ref['refused'][0] is not None


def test_a_colliding_path_is_refused_and_the_straight_line_taken(arm, col):
    rest = np.asarray(arm.poses['rest']['arm'], dtype=float)
    up = np.asarray(arm.poses['up']['arm'], dtype=float)
    assert check_path(col, through_body(rest, up), State()) is not None
    rec, hit, tried = plan_move(col, FakePlanner(through_body), rest, up, State(), 'up')
    assert hit is None and rec['planner'] == 'scripted' and rec['points'] is None
    assert len(tried) == 1 and 'b5' in tried[0]


def test_the_first_accepted_path_is_kept(arm, col):
    rest = np.asarray(arm.poses['rest']['arm'], dtype=float)
    up = np.asarray(arm.poses['up']['arm'], dtype=float)
    planner = FakePlanner(None, through_body, straight)
    rec, hit, tried = plan_move(col, planner, rest, up, State(), 'up')
    assert hit is None and rec['planner'] == 'fake2' and len(rec['points']) == 5
    assert len(tried) == 2
    steps = [Step('arm', up, 'up'), Step('fingers', arm.finger_open, 'open'), Step('arm', rest, 'rest')]
    failure, q, _, paths, _ = plan_paths(col, FakePlanner(straight), steps, rest, State())
    assert failure is None and np.allclose(q, rest)
    assert set(paths) == {path_key(rest, up), path_key(up, rest)}


def test_a_refused_move_fails_as_with_the_scripted_planner(arm, col):
    """The b5_single s0 trash_01 store: no path passes, so the failure is check_move's (same refusal text)."""
    seen = []
    from grasping.arm import plan_store
    plan_store(arm, 'recyclable', dict(REFUSED_HELD), [], ROW, lambda p: seen.append(p) or 'collect', None)
    steps = store_steps(arm.poses, 'recyclable', arm.finger_open, 'held', seen[0])
    start = [0.0, 1.685, -1.78, 0.043, 1.687, -0.089]
    failure = plan_paths(col, FakePlanner(through_body), steps, start, State(held=dict(REFUSED_HELD)))[0]
    assert failure is not None and failure['phase'] == 'above_spot'
    assert failure['pair'] == ['basket_link', 'held:held'] or tuple(failure['pair']) == ('basket_link', 'held:held')


def path(points, vmax=VMAX):
    t = [0.0]
    for a, b in zip(points[:-1], points[1:]):
        t.append(t[-1] + float(np.max(np.abs(np.asarray(b) - a))) / vmax)
    return {'points': [np.asarray(p, dtype=float) for p in points], 'times': t}


def speeds(start, pts, ts):
    prev, tp, out = np.asarray(start), 0.0, []
    for p, t in zip(pts, ts):
        out.append(float(np.max(np.abs(p - prev))) / (t - tp))
        prev, tp = p, t
    return out


def test_timing_matches_the_scripted_move_and_keeps_the_cap():
    a, b = np.zeros(6), np.array([0.6, 0, 0, 0, 0, 0])
    p = path(straight(a, b))                                     # 2.0 s at the cap
    pts, ts, why = timed_points(p, b, None, 2.5, VMAX, True, 0.02)
    assert why is None and len(pts) == 4 and ts[-1] == pytest.approx(2.5)  # the t = 0 point dropped
    assert max(speeds(a, pts, ts)) <= VMAX
    pts, ts, why = timed_points(p, b, None, 2.5, VMAX, False, 0.02)
    assert why is None and ts[-1] == pytest.approx(2.0)
    fast = path(straight(a, b), vmax=2 * VMAX)
    assert timed_points(fast, b, None, 0.5, VMAX, False, 0.02)[2].startswith('joint speed')


def test_a_resumed_move_goes_on_from_its_path():
    a, b = np.zeros(6), np.array([0.6, 0.4, 0, 0, 0, 0])
    mid = np.array([0.6, 0.0, 0, 0, 0, 0])
    p = path([a, mid, b])                                        # an L: waist, then shoulder
    ref = np.array([0.6, 0.1, 0, 0, 0, 0])                       # stopped on the second leg
    pts, ts, why = timed_points(p, b, ref, 2.5, VMAX, False, 0.02)
    assert why is None and len(pts) == 1 and np.allclose(pts[0], b)
    assert speeds(ref, pts, ts)[0] <= VMAX
    off = np.array([0.3, 0.3, 0, 0, 0, 0])                       # nowhere on the path
    assert 'off the planned path' in timed_points(p, b, off, 2.5, VMAX, False, 0.02)[2]


def test_moveit_ptp_on_a_clear_move_is_the_straight_line(arm, col):
    """The real pipeline (needs MoveIt 2): Pilz PTP from rest to up passes B5 and follows the joint line."""
    pytest.importorskip('moveit.planning')
    from grasping.moveit_planner import MoveItPlanner
    repo = Path(__file__).resolve().parents[3]
    planner = MoveItPlanner(arm, col, ROW['moveit'], VMAX, repo / 'packages' / 'beach_description' / 'moveit',
                            node_name='grasping_moveit_test')
    try:
        rest = np.asarray(arm.poses['rest']['arm'], dtype=float)
        up = np.asarray(arm.poses['up']['arm'], dtype=float)
        rec, hit, tried = plan_move(col, planner, rest, up, State(), 'up')
        assert hit is None and rec['planner'] == 'PTP', tried
        pts = np.asarray(rec['points'])
        assert np.allclose(pts[0], rest, atol=1e-4) and np.allclose(pts[-1], up, atol=1e-6)
        s = (pts - rest) @ (up - rest) / float((up - rest) @ (up - rest))
        assert np.all(np.diff(s) >= -1e-9)
        assert np.max(np.linalg.norm(pts - rest - np.outer(s, up - rest), axis=1)) < 1e-3
        assert max(speeds(pts[0], pts[1:], np.asarray(rec['times'][1:]))) <= VMAX * (1 + 1e-3)
        assert not math.isnan(rec['plan_s'])
    finally:
        planner.shutdown()


def test_scan_path_measures_a_path_as_scan_move(arm, col):
    """The sweep's measure of a MoveIt path (S4): one segment is scan_move; contacts only from a later
    waypoint on are never separating."""
    rest = np.asarray(arm.poses['rest']['arm'], dtype=float)
    up = np.asarray(arm.poses['up']['arm'], dtype=float)
    assert scan_path(col, [rest, up], State(), col.step / 3) == col.scan_move(rest, up, State(), None, col.step / 3)
    hits = scan_path(col, through_body(rest, up), State(), col.step / 3)
    assert hits and not any(sep for s, *_, sep in hits if s >= 1)


def test_ompl_only_for_its_steps():
    """moveit.ompl_steps (S4 (d)): RRTConnect is tried only for the listed steps; null = every step."""
    from types import SimpleNamespace
    from grasping.moveit_planner import MoveItPlanner
    p = SimpleNamespace(lin_steps={'descend'}, ompl_steps={'lift', 'rest'})
    assert MoveItPlanner.order(p, 'lift') == ['pilz_ptp', 'ompl_plan']
    assert MoveItPlanner.order(p, 'above_spot') == ['pilz_ptp']
    assert MoveItPlanner.order(p, 'descend') == ['pilz_lin', 'pilz_ptp']
    p.ompl_steps = None
    assert MoveItPlanner.order(p, 'above_spot') == ['pilz_ptp', 'ompl_plan']


def test_node_logs_every_step_with_its_b5_minimum(arm, col):
    """with_paths (planner:=b6): a planned step and a scripted fallback both log the planner and B5's
    minimum distance (S5 run 2: the fallback's log line crashed the unload)."""
    from types import SimpleNamespace
    from grasping.moveit_node import MoveItGraspingNode
    rest = np.asarray(arm.poses['rest']['arm'], dtype=float)
    up = np.asarray(arm.poses['up']['arm'], dtype=float)
    planned, _, _ = plan_move(col, FakePlanner(straight), rest, up, State(), 'up')
    fallback, _, _ = plan_move(col, FakePlanner(None), up, rest, State(), 'rest')
    lines = []
    fake = SimpleNamespace(collision=col,
                           paths=[(rest, up, planned), (up, rest, fallback)],
                           get_logger=lambda: SimpleNamespace(info=lines.append))
    steps = [Step('arm', up, 'up'), Step('arm', rest, 'rest')]
    out, q = MoveItGraspingNode.with_paths(fake, steps, rest)
    assert np.allclose(q, rest) and out[0][1] is planned and out[1][1] is None
    assert lines[0].startswith('path up: fake0') and ' min ' in lines[0]
    assert lines[1].startswith('path rest: scripted, min ') and 'mm' in lines[1]
