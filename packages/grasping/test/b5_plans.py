"""B5's checked plans (row config, collision on) on fixed seeds, for B6's planner:=scripted identity test
(test_moveit_planner.py; reference test/data/plans_1be73b8.json, made with the 1be73b8 grasping package)."""
import numpy as np

from test_arm import LIMITS, OBJECTS, ROW, box_size, rz

from grasping.arm import TIPS, Arm, compartment, first_plan_only, plan_pick, plan_store, plan_unload
from grasping.collision import Collision, State, reason
from grasping.sequence import bin_steps, pick_steps, store_steps

SHOW = np.asarray(ROW['show_pose'], dtype=float)
# b5_single s0 trash_01: the store refused at above_spot (launch log; notes/logs/B6.md S2.5)
REFUSED_HELD = {'id': 'held', 'p': [0.03938, -0.00755, 0.00484],
                'R': [[-0.02985, 0.05011, -0.9983], [0.99921, 0.0276, -0.02849], [0.02613, -0.99836, -0.05089]],
                'size': (0.23, 0.06, 0.06)}


def tolist(x):
    if isinstance(x, dict):
        return {k: tolist(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [tolist(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def plans(check_steps=None):
    """{'pick', 'store', 'unload', 'refused'}: plans and verdicts. check_steps(col, steps, start, state) ->
    failure dict or None (default: Collision.check_steps, B5)."""
    arm = Arm(LIMITS['variant'], ROW['ik_restarts'], ROW['ik_tolerance_m'], seed=0)
    col = Collision.from_config(arm, ROW['collision'])
    if check_steps is None:
        def check_steps(col, steps, start, state):
            return col.check_steps(steps, start, state)[0]
    rest = np.asarray(arm.poses['rest']['arm'], dtype=float)
    out = {'pick': [], 'store': [], 'unload': [], 'refused': []}
    for c in ((0.45, 0.05, -0.25), (0.50, -0.08, -0.26), (0.55, 0.0, -0.24)):
        state = State({'target': {'centre': np.array(c), 'R': np.eye(3), 'size': (0.066, 0.066, 0.12)}},
                      excluded={'target'})

        def check(plan):
            f = check_steps(col, pick_steps(plan, arm.poses, ROW['show_pose'], arm.finger_open,
                                            arm.finger_closed, 'target'), rest, state)
            return None if f is None else reason(f)
        out['pick'].append(plan_pick(arm, c, 0.066, ROW, check)[:3])
    for name, yaw, comp in (('pet_bottle_500', 0.3, 'recyclable'), ('can_330', 1.2, 'recyclable'),
                            ('food_container', -0.8, 'residual')):
        size = box_size(OBJECTS['trash'][name])
        centre = np.array([0.48, 0.0, -0.25 + size[2] / 2])
        ok, why, plan = plan_pick(arm, centre, size[2], ROW)
        t, R = arm.pose(plan['hover'], TIPS)
        held = {'id': 'held', 'p': R.T @ (centre - t), 'R': R.T @ rz(yaw), 'size': size}
        state = State(held=held)

        def check(plan):
            f = check_steps(col, store_steps(arm.poses, comp, arm.finger_open, 'held', plan), SHOW, state)
            return None if f is None else reason(f)

        def unload_check(box, height, comp=comp):
            st = State({'held': box}, excluded={'held'})

            def chk(plan):
                steps = bin_steps(arm.poses, comp, plan, plan['above'], arm.finger_open, arm.finger_closed, 'held')
                f = check_steps(col, steps[:next(i for i, s in enumerate(steps) if s.phase == 'over_bin')], rest, st)
                return None if f is None else reason(f)
            ok, why, _ = plan_unload(arm, comp, box['centre'], height, first_plan_only(ROW), chk)
            return None if ok else why
        out['store'].append(plan_store(arm, comp, held, [], ROW, check, unload_check))
    for comp in ('recyclable', 'residual'):
        cc = compartment(arm, comp)
        centre = (np.mean(cc['x']), np.mean(cc['y']), cc['floor'] + 0.033)
        state = State({'held': {'centre': np.array(centre), 'R': np.eye(3), 'size': (0.066, 0.066, 0.066)}},
                      excluded={'held'})

        def check(plan, comp=comp):
            steps = bin_steps(arm.poses, comp, plan, plan['above'], arm.finger_open, arm.finger_closed, 'held')
            f = check_steps(col, steps[:next(i for i, s in enumerate(steps) if s.phase == 'over_bin')], rest, state)
            return None if f is None else reason(f)
        out['unload'].append(plan_unload(arm, comp, centre, 0.066, ROW, check))
    seen = []
    plan_store(arm, 'recyclable', dict(REFUSED_HELD), [], ROW, lambda p: seen.append(p) or 'collect', None)
    steps = store_steps(arm.poses, 'recyclable', arm.finger_open, 'held', seen[0])
    out['refused'].append(check_steps(col, steps, [0.0, 1.685, -1.78, 0.043, 1.687, -0.089],
                                      State(held=dict(REFUSED_HELD))))
    return tolist(out)
