"""Graspability, IK reach envelope, pick plans, compartments and the bin (robot model from the
xacro; needs a sourced ROS environment with beach_description built and Pinocchio)."""

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip('pinocchio')
pytest.importorskip('ament_index_python')

from grasping.arm import (TCP, TIPS, Arm, bin_release_target, compartment, graspable, held_item, supported,  # noqa: E402
                          in_basket, in_envelope, item_yaw, near, plan_pick, plan_store, plan_unload,
                          release_clearances)

REPO = Path(__file__).resolve().parents[3]
ROW = yaml.safe_load(open(REPO / 'config' / 'grasping.yaml'))['grasping']   # as configured (B5b: centre, one item)
CFG = {**ROW, 'store': {**ROW['store'], 'placement': 'grid', 'max_items': None,   # the slot grid (c076fa5) the
                        'check_unload_margin': False},                             # tests below were written for
       'unload': {**ROW['unload'], 'lift_toward_middle_m': 0.0}}
LIMITS = yaml.safe_load(open(REPO / 'config' / 'robot_limits.yaml'))['robot_limits']
OBJECTS = yaml.safe_load(open(REPO / 'sim' / 'common' / 'objects.yaml'))
MAX_H = 0.075                                    # = cross-phase limit: jaw length + tip height - bar clearance


def box_size(spec):
    return spec['collision'][0]['size']


@pytest.fixture(scope='module')
def arm():
    return Arm(LIMITS['variant'], CFG['ik_restarts'], CFG['ik_tolerance_m'])


def test_every_trash_item_is_graspable(arm):
    for name, spec in OBJECTS['trash'].items():
        ok, why = graspable(box_size(spec), arm.finger_closed, arm.finger_open, LIMITS['jaw_margin_m'], MAX_H)
        assert ok, f'{name}: {why}'


def test_graspability_limits(arm):
    args = (arm.finger_closed, arm.finger_open, LIMITS['jaw_margin_m'], MAX_H)
    assert graspable([0.32, 0.14, 0.06], *args) == (False, 'too_wide')
    assert graspable([0.10, 0.015, 0.015], *args) == (False, 'too_narrow')
    assert graspable([0.08, 0.08, 0.10], *args) == (False, 'too_tall')


@pytest.mark.parametrize('body_height', LIMITS['bin_drop']['body_heights_m'])
@pytest.mark.parametrize('item_height', [0.022, 0.075])
def test_whole_envelope_is_reachable(arm, body_height, item_height):
    """Every item centre on a grid over the envelope, on flat ground, gives a full pick plan."""
    fails = []
    for x in np.linspace(*CFG['reach_x_m'], 4):
        for y in np.linspace(-CFG['reach_y_max_m'], CFG['reach_y_max_m'], 3):
            centre = (x, y, -body_height + item_height / 2)
            ok, why, _ = plan_pick(arm, centre, item_height, CFG)
            if not ok:
                fails.append((round(x, 3), round(y, 3), why))
    assert not fails


def test_pick_plan_phases(arm):
    centre, h = (0.48, 0.0, -0.285 + 0.033), 0.066
    ok, why, plan = plan_pick(arm, centre, h, CFG)
    assert ok, why
    tips = {p: arm.fk(q, TIPS)[0] for p, q in plan.items()}
    top = centre[2] + h / 2
    assert tips['hover'][2] == pytest.approx(top + CFG['hover_above_item_m'], abs=CFG['ik_tolerance_m'])
    assert tips['hover'][:2] == pytest.approx(centre[:2], abs=CFG['ik_tolerance_m'])
    assert tips['above'][2] == pytest.approx(tips['hover'][2] + CFG['pregrasp_above_m'], abs=0.01)
    assert tips['lift'][2] == pytest.approx(tips['hover'][2] + CFG['lift_above_m'], abs=0.01)
    for q in plan.values():
        axis = arm.fk(q, TIPS)[1]
        assert np.degrees(np.arccos(-axis[2])) <= CFG['approach_max_tilt_deg'] + 0.5


def test_physics_pick_plan_has_a_grasp_pose(arm):
    """grasp_tip_height (C6): jaw tips that far above the item's bottom; None = the attach plan."""
    centre, h = (0.48, 0.0, -0.285 + 0.033), 0.066
    assert set(plan_pick(arm, centre, h, CFG)[2]) == {'hover', 'above', 'lift'}
    ok, why, plan = plan_pick(arm, centre, h, CFG, grasp_tip_height=0.005)
    assert ok, why
    tips = arm.fk(plan['grasp'], TIPS)[0]
    assert tips[2] == pytest.approx(centre[2] - h / 2 + 0.005, abs=CFG['ik_tolerance_m'])
    assert tips[:2] == pytest.approx(centre[:2], abs=CFG['ik_tolerance_m'])
    assert np.degrees(np.arccos(-arm.fk(plan['grasp'], TIPS)[1][2])) <= CFG['approach_max_tilt_deg'] + 0.5
    spread = np.asarray(CFG['pick_joint_spread_rad'])
    assert np.all(np.abs(np.asarray(plan['grasp']) - plan['hover']) <= spread + 1e-9)


@pytest.mark.parametrize('deg', [0, 45, 90, 150])
def test_jaw_axis_turns_every_pick_phase(arm, deg):
    """jaw_axis (C6 step 1): every phase's jaws open along it, the tips where the plan without it puts them;
    None = off: the plan of grasp_tip_height alone."""
    centre, h = (0.48, 0.03, -0.285 + 0.033), 0.066

    def plan(**kw):                                       # the IK restarts draw from the arm's generator:
        arm.rng = np.random.default_rng(0)                # the same draws for every plan compared
        return plan_pick(arm, centre, h, CFG, grasp_tip_height=0.005, **kw)
    off = plan()[2]
    none = plan(jaw_axis=None)[2]
    assert none.keys() == off.keys()
    for p in off:
        assert np.allclose(none[p], off[p])
    axis = (np.cos(np.radians(deg)), np.sin(np.radians(deg)))
    ok, why, plan = plan(jaw_axis=axis)
    assert ok, why
    for p, q in plan.items():
        a = arm.jaw_axis(q)
        assert abs(a[0] * axis[0] + a[1] * axis[1]) >= np.cos(np.radians(5)), p
        assert arm.fk(q, TIPS)[0] == pytest.approx(arm.fk(off[p], TIPS)[0], abs=0.002), p
    for p in ('above', 'lift', 'grasp'):                  # no half turn of the wrist between the phases
        assert abs(plan[p][-1] - plan['hover'][-1]) <= np.radians(10), p


def test_keep_jaws_descends_without_turning_the_jaws(arm):
    """keep_jaws (C6 step 0): above, lift and grasp open along hover's jaw direction; off: the IK's own wrist."""
    turned = []
    grid = [(x, y, -0.252) for x in np.arange(0.36, 0.62, 0.04) for y in np.arange(-0.24, 0.25, 0.06)]
    for centre in [c for c in grid if in_envelope(c[0], c[1], CFG)]:
        for keep in (False, True):
            arm.rng = np.random.default_rng(0)
            ok, why, plan = plan_pick(arm, centre, 0.066, CFG, grasp_tip_height=0.005, keep_jaws=keep)
            assert ok, why
            h = arm.jaw_axis(plan['hover'])
            worst = max(math.degrees(math.acos(min(1.0, abs(float(h[:2] @ arm.jaw_axis(plan[p])[:2])) /
                                                   np.linalg.norm(h[:2]) / np.linalg.norm(arm.jaw_axis(plan[p])[:2]))))
                        for p in ('above', 'lift', 'grasp'))
            if keep:
                assert worst <= 5, (centre, worst)
            else:
                turned.append(worst)
    assert max(turned) > 5                                 # off: some plan turns the jaws on the way down


@pytest.mark.parametrize('spread', ['config', None])
def test_pick_moves_stay_on_one_side(arm, spread):
    """No pick move swings the waist or turns the forearm roll: bounded (config), over the envelope;
    unbounded (None, the old solve), at least one lift turns either by more than 3 rad."""
    cfg = CFG if spread == 'config' else dict(CFG, pick_joint_spread_rad=None)
    worst = np.zeros(6)
    for x in np.linspace(*CFG['reach_x_m'], 4):
        for y in np.linspace(-CFG['reach_y_max_m'], CFG['reach_y_max_m'], 3):
            for h in (0.022, 0.075):
                ok, why, plan = plan_pick(arm, (x, y, -0.285 + h / 2), h, cfg)
                assert ok, why
                for a, b in (('above', 'hover'), ('hover', 'lift')):
                    worst = np.maximum(worst, np.abs(np.subtract(plan[b], plan[a])))
    if spread == 'config':
        assert worst[0] <= 0.1 and worst[3] <= 0.2, worst
    else:
        assert max(worst[0], worst[3]) > 3.0, worst


def test_outside_envelope_is_refused(arm):
    assert plan_pick(arm, (0.9, 0.0, -0.25), 0.05, CFG)[1] == 'outside_envelope'
    assert plan_pick(arm, (-0.4, 0.0, -0.25), 0.05, CFG)[1] == 'outside_envelope'
    assert not in_envelope(0.48, CFG['reach_y_max_m'] + 0.01, CFG)


@pytest.mark.parametrize('comp', ['recyclable', 'residual'])
def test_named_pose_is_over_its_compartment(arm, comp):
    tcp, axis = arm.fk(arm.poses[f'over_{comp}']['arm'], TCP)
    centre = arm.frame(f'basket_{comp}_link')
    assert np.hypot(*(tcp[:2] - centre[:2])) < 0.03
    assert tcp[2] > centre[2] and axis[2] < -0.95                         # above the rim, pointing down


@pytest.mark.parametrize('body_height', LIMITS['bin_drop']['body_heights_m'])
def test_reaches_over_the_bin(arm, body_height):
    bd = LIMITS['bin_drop']
    rim = max(p['pose'][2] + p['size'][2] / 2 for p in OBJECTS['bins']['bin_recyclable']['collision'])
    place = yaml.safe_load(open(REPO / 'config' / 'task.yaml'))['task']['fsm']['bin_place_distance_m']
    near_wall = place - 0.3
    up = arm.poses['up']['arm']
    for hang in (0.0, MAX_H + CFG['hover_above_item_m']):            # empty jaws / the tallest item held
        target = bin_release_target((place, 0.0, -body_height + rim), near_wall, bd, hang)
        ok, q, err, tilt = arm.ik(target, bd['max_tilt_deg'], seed_q=up,
                                  bounds=near(up, CFG['release_joint_spread_rad']))
        assert ok, f'hang {hang}: err {err * 100:.1f} cm, tilt {tilt:.0f} deg'
        assert abs(q[0]) < 1.0 + 1e-6                                 # on the front side, no half-turn swing


def item_sizes():
    """(name, vertical extent, lying length) of every trash item as it lies (flat, largest face down)."""
    return [(n, box_size(s)[2], box_size(s)[0]) for n, s in OBJECTS['trash'].items()]


@pytest.mark.parametrize('comp', ['recyclable', 'residual'])
def test_items_can_be_taken_out_of_the_basket(arm, comp):
    """Anywhere it can lie in a compartment, every item gets an unload plan: tips hover above it,
    the gripper bar stays inside the compartment, and the lift takes the item over the rim."""
    c = compartment(arm, comp)
    u = CFG['unload']
    fails = []
    for name, h, length in item_sizes():
        half = min(length, c['x'][1] - c['x'][0]) / 2
        for x in np.linspace(c['x'][0] + half, c['x'][1] - half, 3):
            for y in np.linspace(c['y'][0] + 0.035, c['y'][1] - 0.035, 2):
                centre = (x, y, c['floor'] + h / 2)
                ok, why, plan = plan_unload(arm, comp, centre, h, CFG)
                if not ok:
                    fails.append((name, round(x, 3), round(y, 3), why))
                    continue
                tips = arm.fk(plan['hover'], TIPS)[0]
                assert tips[2] == pytest.approx(c['floor'] + h + CFG['hover_above_item_m'], abs=0.006)
                assert abs(arm.jaw_axis(plan['hover'])[0]) > 0.99            # bar along the compartment
                bar = arm.bar[1] / 2
                assert c['x'][0] + bar <= tips[0] + 1e-6 and tips[0] - 1e-6 <= c['x'][1] - bar
                lifted = arm.fk(plan['above'], TIPS)[0][2] - CFG['hover_above_item_m'] - h
                assert lifted >= c['rim'] + u['rim_clearance_m'] - 0.006       # item bottom over the rim
    assert not fails


@pytest.mark.parametrize('comp', ['recyclable', 'residual'])
def test_unload_moves_stay_on_one_side(arm, comp):
    """over -> above -> hover never swings a joint by more than the configured spread."""
    c = compartment(arm, comp)
    ok, why, plan = plan_unload(arm, comp, ((c['x'][0] + c['x'][1]) / 2, (c['y'][0] + c['y'][1]) / 2,
                                            c['floor'] + 0.033), 0.066, CFG)
    assert ok, why
    over = np.array(arm.poses[f'over_{comp}']['arm'])
    for q in [plan['above'], plan['hover']] + list(plan.get('via', [])):
        assert abs(q[0] - over[0]) <= 1.0 + 1e-6 and abs(q[3] - over[3]) <= 1.0 + 1e-6


@pytest.mark.parametrize('comp', ['recyclable', 'residual'])
def test_unload_lift_keeps_the_item_over_its_spot(arm, comp):
    """unload.lift_vias: the item (it hangs below the tips) stays over the spot it lay on from
    hover up through the waypoints to above, on the plan's IK points (sweep 7: the joint line
    from hover to above swung it into the walls)."""
    c = compartment(arm, comp)
    assert CFG['unload']['lift_vias'] > 0
    centre = np.array([c['x'][0] + 0.04, c['y'][0] + 0.04, c['floor'] + 0.035])
    ok, why, plan = plan_unload(arm, comp, centre, 0.07, CFG)
    assert ok, why
    assert len(plan['via']) == CFG['unload']['lift_vias']
    t0, R0 = arm.pose(plan['hover'], TIPS)
    p = R0.T @ (centre - t0)
    zs = []
    for q in list(plan['via'])[::-1] + [plan['above']]:
        t, R = arm.pose(q, TIPS)
        item = t + R @ p
        assert np.linalg.norm(item[:2] - centre[:2]) < 0.004
        zs.append(item[2])
    assert zs == sorted(zs) and zs[0] > centre[2]


def test_release_clearances_step_down_to_the_minimum():
    bd = LIMITS['bin_drop']
    c = release_clearances(bd)
    assert c[0] == bd['clearance_above_rim_m'] and c[-1] == pytest.approx(bd['min_clearance_above_rim_m'])
    assert all(0.0 < a - b <= 0.01 + 1e-9 for a, b in zip(c, c[1:]))


@pytest.mark.parametrize('body_height', LIMITS['bin_drop']['body_heights_m'])
@pytest.mark.parametrize('lowest', [False, True])
def test_release_moves_with_the_item_clear_the_bin_wall(arm, body_height, lowest):
    """up -> release -> up (joint space, as the controller runs it) with the tallest item hanging
    below the tips: neither the arm frames nor the item's lowest point pass the near wall below the rim."""
    import pinocchio as pin
    bd = LIMITS['bin_drop']
    rim = max(p['pose'][2] + p['size'][2] / 2 for p in OBJECTS['bins']['bin_recyclable']['collision']) - body_height
    place = yaml.safe_load(open(REPO / 'config' / 'task.yaml'))['task']['fsm']['bin_place_distance_m']
    wall = place - 0.3
    hang = MAX_H + CFG['hover_above_item_m']
    up = np.array(arm.poses['up']['arm'])
    clearance = bd['min_clearance_above_rim_m'] if lowest else None        # the lowest fallback release too
    ok, rel, *_ = arm.ik(bin_release_target((place, 0.0, rim), wall, bd, hang, clearance), bd['max_tilt_deg'],
                         seed_q=up, bounds=near(up, CFG['release_joint_spread_rad']))
    assert ok
    clear = bd['arm_wall_clearance_m']
    frames = [f.name for f in arm.model.frames if f.name.startswith('arm_') and f.type == pin.FrameType.BODY]
    for s in np.linspace(0, 1, 41):
        q = up + s * (rel - up)
        tips, axis = arm.fk(q, TIPS)
        points = {'item': tips + hang * axis}
        pin.framesForwardKinematics(arm.model, arm.data, arm.full(q))
        points.update({f: arm.data.oMf[arm.model.getFrameId(f)].translation for f in frames})
        for name, p in points.items():
            assert not (abs(p[0] - wall) < clear and p[2] < rim + clear), f'{name} at {p.round(3)}, s={s:.2f}'


def test_in_basket():
    from grasping.arm import compartment, in_basket
    arm = Arm('custom')
    for b in ('recyclable', 'residual'):
        c = compartment(arm, b)
        x, y = (c['x'][0] + c['x'][1]) / 2, (c['y'][0] + c['y'][1]) / 2
        assert in_basket(arm, (x, y, c['floor'] + 0.03))
        assert in_basket(arm, (x, y, c['rim'] + 0.05))                  # lying on other items
        assert not in_basket(arm, (x, y, c['floor'] - 0.30))             # on the ground below
        assert not in_basket(arm, (c['x'][1] + 0.10, y, c['floor'] + 0.03))
    assert not in_basket(arm, (-20.392, -2.813, -0.528))


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def picked(arm, spec, yaw):
    """An item as held after an attach-mode pick from flat ground at yaw (the jaws don't turn to it)."""
    size = box_size(spec)
    centre = np.array([0.48, 0.0, -0.25 + size[2] / 2])
    ok, why, plan = plan_pick(arm, centre, size[2], CFG)
    assert ok, why
    t, R = arm.pose(plan['hover'], TIPS)
    return {'p': R.T @ (centre - t), 'R': R.T @ rz(yaw), 'size': size}


def landed(arm, q, held, drop):
    c, Rb, e = held_item(arm, q, held)
    return {'centre': c - [0, 0, drop], 'half': e[:2] / 2, 'top': c[2] + e[2] / 2 - drop}, Rb, e


@pytest.mark.parametrize('comp', ['recyclable', 'residual'])
def test_store_lays_every_item_along_the_compartment_on_its_floor(arm, comp):
    """A2b a2b_full1 / store_drop_test: one fixed release point stacked the items to the rim; and a
    held bottle can hang across the 14.4 cm compartment (the pick doesn't turn the jaws to the item)."""
    c = compartment(arm, comp)
    st = CFG['store']
    for name, spec in OBJECTS['trash'].items():
        for yaw in (0.0, 0.7, 1.571, 2.5):
            held = picked(arm, spec, yaw)
            ok, why, plan, info = plan_store(arm, comp, held, [], CFG)
            assert ok, (name, yaw, why)
            item, Rb, e = landed(arm, plan['release'], held, info['drop'])
            # drop_gap_m, more only for items so flat that the gripper bar would reach the rim (cigarette pack)
            assert st['drop_gap_m'] - 0.006 <= info['drop'], (name, yaw, info['drop'])
            under = arm.bar_underside if st.get('bar_box_exact') else \
                (lambda q: arm.fk(q, 'arm_gripper_bar_link')[0][2] - arm.bar[0] / 2)
            if info['drop'] > 0.03:                                              # only with the bar at its limit
                assert under(plan['release']) <= c['rim'] + st['bar_clearance_m'] + 0.006, (name, yaw, info['drop'])
            assert item['centre'][2] - e[2] / 2 == pytest.approx(c['floor'], abs=0.006), (name, yaw)
            if abs(held['size'][0] - held['size'][1]) > 0.01:                     # square: any yaw
                assert abs(np.sin(item_yaw(Rb, held['size']))) < np.sin(np.radians(5)), (name, yaw)   # along x
            x, y = item['centre'][:2]
            assert c['x'][0] - 1e-3 <= x - e[0] / 2 and x + e[0] / 2 <= c['x'][1] + 1e-3, (name, yaw)
            assert c['y'][0] - 1e-3 <= y - e[1] / 2 and y + e[1] / 2 <= c['y'][1] + 1e-3, (name, yaw)
            for q in (plan['release'], plan['above']):
                assert under(q) >= c['rim'] + st['bar_clearance_m'] - 0.006, (name, yaw)


FILL = {'recyclable': ['pet_bottle_500', 'food_tin', 'can_330', 'glass_bottle_330', 'glass_jar'],
        'residual': ['food_container', 'poly_cup', 'cigarette_pack', 'food_container', 'poly_cup']}


@pytest.mark.parametrize('comp', ['recyclable', 'residual'])
def test_a_full_compartment_stays_below_the_rim(arm, comp):
    """Five items (the world model's limit) fit without anything sticking out above the rim; one
    more that wouldn't fit is refused as compartment_full."""
    c = compartment(arm, comp)
    others, rng = [], np.random.default_rng(3)
    for name in FILL[comp]:
        held = picked(arm, OBJECTS['trash'][name], rng.uniform(-np.pi, np.pi))
        ok, why, plan, info = plan_store(arm, comp, held, others, CFG)
        assert ok, (name, why)
        item, _, _ = landed(arm, plan['release'], held, info['drop'])
        assert item['top'] <= c['rim'] - CFG['store']['top_below_rim_m'] + 1e-3, name
        others.append(item)
    tall = [{'centre': (np.mean(c['x']), np.mean(c['y']), c['rim'] - 0.03), 'half': (0.2, 0.1), 'top': c['rim'] - 0.02}]
    ok, why, _, _ = plan_store(arm, comp, picked(arm, OBJECTS['trash']['food_tin'], 0.0), tall, CFG)
    assert not ok and why == 'compartment_full'


def lowest_over_basket(arm, qa, qb, held, rim, n=40):
    """Lowest held-item bottom above the rim along a joint-space move, while over the basket."""
    worst = np.inf
    for f in np.linspace(0.0, 1.0, n):
        c, _, e = held_item(arm, np.asarray(qa) + f * (np.asarray(qb) - np.asarray(qa)), held)
        if in_basket(arm, c, 0.10):
            worst = min(worst, c[2] - e[2] / 2 - rim)
    return worst


@pytest.mark.parametrize('comp', ['recyclable', 'residual'])
def test_store_move_keeps_the_held_item_above_the_rim(arm, comp):
    """A2b a2b_s3full: up -> over_<comp> -> above let the item hang 3 cm below the rim while the wrist
    turned; it hit the basket and the rigid attach pushed the robot over. up -> above stays clear."""
    c = compartment(arm, comp)
    up = arm.poses['up']['arm']
    for name, spec in OBJECTS['trash'].items():
        for yaw in (0.0, 0.7, 1.571, 2.5):
            held = picked(arm, spec, yaw)
            ok, why, plan, _ = plan_store(arm, comp, held, [], CFG)
            assert ok, why
            assert lowest_over_basket(arm, up, plan['above'], held, c['rim']) > 0.005, (name, yaw)


def deepest_in_wall(arm, qa, qb, held, c, n=60):
    """Deepest the held item's bbox reaches through a compartment's inner walls (m, > 0 = through)
    along a joint-space move, while its bottom is below the rim."""
    worst = -np.inf
    for f in np.linspace(0.0, 1.0, n):
        ci, _, e = held_item(arm, np.asarray(qa) + f * (np.asarray(qb) - np.asarray(qa)), held)
        if ci[2] - e[2] / 2 <= c['rim']:
            worst = max(worst, c['x'][0] - (ci[0] - e[0] / 2), ci[0] + e[0] / 2 - c['x'][1],
                        c['y'][0] - (ci[1] - e[1] / 2), ci[1] + e[1] / 2 - c['y'][1])
    return worst


@pytest.mark.parametrize('branch', ['nearest', 'any'])
@pytest.mark.parametrize('comp', ['recyclable', 'residual'])
def test_store_lower_keeps_the_held_item_inside_the_walls(arm, comp, branch):
    """c1_axis s3: with wrist_branch any, `above` and `release` took wrist turns ~pi apart, so the
    bottle turned half a turn while lowered into the compartment (9 cm through the wall). nearest
    keeps the turn; what is left is the joint-space arc (<= 6 mm of the bbox past the wall). Unchecked,
    on the centre-first slot order of 9ac4816: from a corner (B5.4) the first slot is 5 mm from two walls
    and only the collision check keeps the arc inside (test_collision: checked stores stay inside)."""
    c = compartment(arm, comp)
    cfg = {**CFG, 'wrist_branch': branch,
           'store': {**CFG['store'], 'fill_corner': None, 'wall_retry_m': None, 'inside_walls': False}}
    worst = (-np.inf, 0.0, '')
    for name, spec in OBJECTS['trash'].items():
        for yaw in np.linspace(-np.pi, np.pi, 7)[:-1]:
            held = picked(arm, spec, yaw)
            ok, why, plan, _ = plan_store(arm, comp, held, [], cfg)
            assert ok, (name, yaw, why)
            turn = abs(plan['release'][-1] - plan['above'][-1])
            worst = max(worst, (deepest_in_wall(arm, plan['above'], plan['release'], held, c), turn, name))
    if branch == 'nearest':
        assert worst[0] <= 0.006 and worst[1] <= 0.1, worst
    else:
        assert worst[0] > 0.03, worst                  # the old behaviour: reproduces the half turn


def test_unload_keeps_the_wrist_turn(arm):
    """wrist_branch nearest: the jaws don't turn between hovering in the compartment and lifting."""
    cfg = {**CFG, 'wrist_branch': 'nearest'}
    for comp in ('recyclable', 'residual'):
        c = compartment(arm, comp)
        for x in np.linspace(c['x'][0] + 0.05, c['x'][1] - 0.05, 3):
            centre = (x, np.mean(c['y']), c['floor'] + 0.033)
            ok, why, plan = plan_unload(arm, comp, centre, 0.066, cfg)
            assert ok, (comp, x, why)
            assert abs(plan['above'][-1] - plan['hover'][-1]) <= 0.1, (comp, x)


def test_a_stacked_item_rests_flat_on_what_lies_there():
    """devb5 s8: a 0.23 m bottle stacked over the end of a 0.12 m one (its centre 4 mm inside the one
    below) tipped; a spot over the middle of an item of that height is fine, the floor always."""
    short = {'centre': (-0.034, 0.100), 'half': (0.059, 0.034), 'top': 0.170}
    m = CFG['store']['support_margin_m']
    assert not supported((-0.089, 0.107), [short], 0.170, 0.105, m)
    assert supported((-0.034, 0.107), [short], 0.170, 0.105, m)
    assert supported((-0.200, 0.040), [short], 0.105, 0.105, m)
    assert not supported((-0.034, 0.107), [short], 0.200, 0.105, m)   # nothing of that height


def test_a_spot_the_item_cannot_be_unloaded_from_is_skipped(arm):
    """devb5b s2: a cube in a corner stored fine but no unload planned from there. With unload_check
    the first spot that fails it is rejected (no_unload) and the next spot is used; the landed box
    handed to it is the one the item will be."""
    held = picked(arm, OBJECTS['trash'][next(iter(OBJECTS['trash']))], 0.0)
    ok, _, plan, info = plan_store(arm, 'recyclable', held, [], CFG)
    assert ok
    first = info['slot']
    seen = []

    def unload_check(box, height):
        seen.append((box, height))
        return 'unreachable (above)' if len(seen) == 1 else None
    ok, _, plan2, info2 = plan_store(arm, 'recyclable', held, [], CFG, unload_check=unload_check)
    assert ok and info2['slot'] != first
    assert any(xy == first and w.startswith('no_unload') for xy, w in info2['rejected'])
    item, _, e = landed(arm, plan2['release'], held, info2['drop'])
    box, height = seen[-1]
    assert np.allclose(box['centre'], item['centre'], atol=1e-6) and abs(height - e[2]) < 1e-6


# --- B5b: one centred item per compartment -------------------------------------------------------

CENTRE = {**CFG, 'store': {**CFG['store'], 'placement': 'centre'}}


@pytest.mark.parametrize('comp', ['recyclable', 'residual'])
def test_centre_placement_is_the_middle_of_the_floor(arm, comp):
    """B5b: one spot, the middle of the compartment floor (with slots_x/y 1 the grid's linspace gives the edge
    spot, not the middle)."""
    c = compartment(arm, comp)
    held = picked(arm, OBJECTS['trash']['pet_bottle_500'], 0.0)
    ok, why, plan, info = plan_store(arm, comp, held, [], CENTRE)
    assert ok, why
    assert info['slot'] == pytest.approx((np.mean(c['x']), np.mean(c['y'])), abs=1e-9)
    item, _, _ = landed(arm, plan['release'], held, info['drop'])
    assert item['centre'][:2] == pytest.approx(info['slot'], abs=0.015)
    one = {**CFG, 'store': {**CFG['store'], 'slots_x': 1, 'slots_y': 1}}
    ok, _, _, info = plan_store(arm, comp, held, [], one)                          # grid n = 1: the edge spot
    assert not ok or info['slot'][0] < np.mean(c['x']) - 0.03                   # (or none at all)


def test_centre_placement_never_falls_back_to_the_grid(arm):
    held = picked(arm, OBJECTS['trash']['pet_bottle_500'], 0.0)
    ok, why, plan, info = plan_store(arm, 'recyclable', held, [], CENTRE, check=lambda plan: 'collision:lower:x/y')
    assert (ok, why) == (False, 'compartment_full') and len(info['rejected']) == 1
    ok, why, _, info = plan_store(arm, 'recyclable', held, [], CENTRE, unload_check=lambda box, h: 'unreachable')
    assert (ok, why) == (False, 'compartment_full') and info['rejected'][0][1].startswith('no_unload')


@pytest.mark.parametrize('comp', ['recyclable', 'residual'])
def test_max_items_refuses_an_occupied_compartment(arm, comp):
    """Defence in depth: whatever the task counts, a compartment with an item lying in it (ground truth) takes
    no other; an item in the other compartment doesn't count."""
    c, o = compartment(arm, comp), compartment(arm, 'residual' if comp == 'recyclable' else 'recyclable')
    cfg = {**CENTRE, 'store': {**CENTRE['store'], 'max_items': 1}}
    held = picked(arm, OBJECTS['trash']['can_330'], 0.0)
    lying = lambda k: {'centre': (np.mean(k['x']), np.mean(k['y']), k['floor'] + 0.03), 'half': (0.06, 0.03),  # noqa: E731
                       'top': k['floor'] + 0.06}
    ok, why, _, info = plan_store(arm, comp, held, [lying(c)], cfg)
    assert (ok, why) == (False, 'compartment_full') and info['rejected'][0][1].startswith('max_items 1')
    assert plan_store(arm, comp, held, [lying(o)], cfg)[0]
    assert plan_store(arm, comp, held, [lying(c)], CENTRE)[0]                  # null = off: it stacks


def test_margin_check_tries_each_offset_nearest_wall_first(arm):
    """check_unload_margin: the planned spot and the 8 offsets of landing_margin_m (a number or [x, y]), the
    least slack to a wall or the divider first; the first failure refuses the store and names the offset."""
    m = (0.015, 0.01)
    cfg = {**CENTRE, 'store': {**CENTRE['store'], 'check_unload_margin': True, 'landing_margin_m': list(m)}}
    held = picked(arm, OBJECTS['trash']['pet_bottle_500'], 0.0)
    seen = []

    def unload_check(box, height):
        seen.append(np.asarray(box['centre'][:2]))
        return None
    ok, _, _, info = plan_store(arm, 'recyclable', held, [], cfg, unload_check=unload_check)
    assert ok and len(seen) == 9
    spot = np.mean(seen, axis=0)                                                 # the offsets are symmetric
    offs = {tuple(np.round(s - spot, 4)) for s in seen}
    assert offs == {(sx * m[0], sy * m[1]) for sx in (-1, 0, 1) for sy in (-1, 0, 1)}
    c = compartment(arm, 'recyclable')
    side = lambda p: min(p[1] - c['y'][0], c['y'][1] - p[1])  # noqa: E731
    assert side(seen[0]) <= side(seen[-1])                                       # nearest a wall first
    seen.clear()

    def second_fails(box, height):
        seen.append(box)
        return 'collision:lift' if len(seen) == 2 else None
    ok, why, _, info = plan_store(arm, 'recyclable', held, [], cfg, unload_check=second_fails)
    assert not ok and len(seen) == 2 and info['rejected'][0][1].startswith('no_unload at (')
    off = {**cfg, 'store': {**cfg['store'], 'check_unload_margin': False}}
    seen.clear()
    assert plan_store(arm, 'recyclable', held, [], off, unload_check=unload_check)[0] and len(seen) == 1


def test_b5b_switches_off_give_the_c076fa5_plans():
    """placement grid, max_items null, check_unload_margin false = the store config without these keys
    (c076fa5), plan for plan on fixed seeds."""
    old = {**CFG, 'store': {k: v for k, v in CFG['store'].items()
                            if k not in ('placement', 'max_items', 'check_unload_margin', 'landing_margin_m',
                                         'centre_nudge_m')}}
    lying = {'centre': (-0.2, 0.075, 0.14), 'half': (0.03, 0.03), 'top': 0.17}
    for name in ('pet_bottle_500', 'poly_cup', 'food_container'):
        out = []
        for cfg in (old, CFG):
            arm = Arm(LIMITS['variant'], CFG['ik_restarts'], CFG['ik_tolerance_m'], seed=4)
            held = picked(arm, OBJECTS['trash'][name], 0.5)
            out.append(plan_store(arm, 'recyclable', held, [lying], cfg, unload_check=lambda box, h: None))
        (ok_a, why_a, plan_a, info_a), (ok_b, why_b, plan_b, info_b) = out
        assert (ok_a, why_a, info_a.get('slot')) == (ok_b, why_b, info_b.get('slot')), name
        assert all(np.array_equal(plan_a[k], plan_b[k]) for k in ('above', 'release')), name
    no_key = {**CFG, 'unload': {k: v for k, v in CFG['unload'].items() if k != 'lift_toward_middle_m'}}
    c = compartment(Arm(LIMITS['variant'], CFG['ik_restarts'], CFG['ik_tolerance_m']), 'recyclable')
    centre = (-0.15, c['y'][0] + 0.035, c['floor'] + 0.033)                     # off the middle: a lift that moves
    out = []                                                                     # would show here
    for cfg in (no_key, CFG):
        arm = Arm(LIMITS['variant'], CFG['ik_restarts'], CFG['ik_tolerance_m'], seed=4)
        out.append(plan_unload(arm, 'recyclable', centre, 0.066, cfg))
    assert out[0][:2] == out[1][:2] and set(out[0][2]) == set(out[1][2])
    assert all(np.array_equal(np.asarray(out[0][2][k]), np.asarray(out[1][2][k])) for k in out[0][2])
