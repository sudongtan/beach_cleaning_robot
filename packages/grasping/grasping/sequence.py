"""Pick / place step sequences and the runner that executes them under the arm safety rule,
as plain Python (no ROS). The node supplies an `io` object; tests use a fake one.

Every sequence after which the robot walks ends in `rest`, the walking pose from A0: walking
with the arm at `up` fell in the wet-zone test (A2b, 2026-10-31). Pick ends at the camera-view
pose (the robot stands still to classify, then stores).

io interface:
  move_arm(q, secs) -> 'ok' | 'interrupted' | 'failed'   ('interrupted': stopped for safety)
  fingers(value, secs) -> bool
  attach(object_id) -> bool, detach(object_id) -> bool   (attach mode: /sim/attach, /sim/detach)
  fingers(value, secs) is also how physics mode (C6) holds and lets go: its `grip` and `release` steps
  only mark the item held or let go (no simulator call), `wait` sleeps (the grip settles)
  safety_ok() -> bool                                    (/safety/state == ok)
  sleep(seconds), now() -> seconds
"""

from dataclasses import dataclass


@dataclass
class Step:
    kind: str           # arm, fingers, attach, detach; physics mode: grip, release, drop, wait, guarded (C6 step 2)
    value: object       # joint list, finger value, object id, seconds (wait) or the rest arm pose (drop)
    phase: str          # feedback text


def pick_steps(plan, poses, show_pose, finger_open, finger_closed, object_id, physics=None):
    """Top-down attach-mode pick ending with the item held in front of the camera. physics (C6, a dict
    with grip_wait_s; plan has `grasp`, from arm.plan_pick): from the hover the jaws go down to the grasp
    pose (tips grasp_tip_height_m above the item's bottom), close on the item and wait, no attach; the
    first three steps are the same (the re-aim splits there)."""
    if physics is not None:
        return [Step('arm', poses['up']['arm'], 'up'),
                Step('fingers', finger_open, 'open'),
                Step('arm', plan['above'], 'above'),
                Step('arm', plan['hover'], 'descend'),
                Step('guarded' if physics.get('guard') else 'arm', plan['grasp'], 'descend'),
                Step('fingers', finger_closed, 'close'),
                Step('grip', object_id, 'grip'),
                Step('wait', physics['grip_wait_s'], 'grip'),
                Step('arm', plan['lift'], 'lift'),
                Step('arm', show_pose, 'show')]
    return [Step('arm', poses['up']['arm'], 'up'),
            Step('fingers', finger_open, 'open'),
            Step('arm', plan['above'], 'above'),
            Step('arm', plan['hover'], 'descend'),
            Step('attach', object_id, 'attach'),
            Step('fingers', finger_closed, 'close'),
            Step('arm', plan['lift'], 'lift'),
            Step('arm', show_pose, 'show')]


def store_steps(poses, bin_id, finger_open, object_id, plan=None, physics=None):
    """Release the held item into compartment bin_id: lowered to a planned spot (plan from
    arm.plan_store; the jaws stay closed, the item hangs below them), or without a plan from the
    fixed over-compartment pose. With a plan the arm goes from `up` straight to the point above
    the spot (item turned, 3 cm over the rim): via over_<bin> the item hung below the rim and the
    wrist turn swept it into the basket wall; the rigid attach pushed the robot over (a2b_s3full).
    physics (C6, a dict with finger_closed, release_wait_s): the jaws open at the release pose to let go,
    and close again once back above the spot (fixed pose: over the compartment). physics release_at 'above'
    (C6 step 0, the brief's "open above the spot"): the jaws open at the point above the spot and the item
    drops in; 'lowered' (default) lowers it to the release pose first (step0 run: the open jaws met the walls)."""
    if physics is not None:
        let_go = [Step('fingers', finger_open, 'open'), Step('release', object_id, 'release'),
                  Step('wait', physics['release_wait_s'], 'release')]
        close = Step('fingers', physics['finger_closed'], 'close')
        if plan and physics.get('release_at', 'lowered') == 'above':      # the item drops onto the spot: the
            drop = [let_go[0], Step('drop', plan['release'], 'release'), let_go[2]]  # check rests it at `release`
            return [Step('arm', poses['up']['arm'], 'up'),
                    Step('arm', plan['above'], 'above_spot')] + drop + \
                   [close,
                    Step('arm', poses['up']['arm'], 'up'),
                    Step('arm', poses['rest']['arm'], 'rest')]
        if plan:
            via = list(plan.get('via') or [])
            return [Step('arm', poses['up']['arm'], 'up'),
                    Step('arm', plan['above'], 'above_spot')] + \
                   [Step('arm', q, 'lower') for q in via] + \
                   [Step('arm', plan['release'], 'lower')] + let_go + \
                   [Step('arm', q, 'raise') for q in via[::-1]] + \
                   [Step('arm', plan['above'], 'above_spot'), close,
                    Step('arm', poses['up']['arm'], 'up'),
                    Step('arm', poses['rest']['arm'], 'rest')]
        return [Step('arm', poses['up']['arm'], 'up'),
                Step('arm', poses[f'over_{bin_id}']['arm'], f'over_{bin_id}')] + let_go + \
               [close,
                Step('arm', poses['up']['arm'], 'up'),
                Step('arm', poses['rest']['arm'], 'rest')]
    if plan:
        via = list(plan.get('via') or [])                    # top first (store.lower_vias)
        return [Step('arm', poses['up']['arm'], 'up'),
                Step('arm', plan['above'], 'above_spot')] + \
               [Step('arm', q, 'lower') for q in via] + \
               [Step('arm', plan['release'], 'lower'),
                Step('detach', object_id, 'release')] + \
               [Step('arm', q, 'raise') for q in via[::-1]] + \
               [Step('arm', plan['above'], 'above_spot'),
                Step('arm', poses['up']['arm'], 'up'),
                Step('arm', poses['rest']['arm'], 'rest')]
    return [Step('arm', poses['up']['arm'], 'up'),
            Step('arm', poses[f'over_{bin_id}']['arm'], f'over_{bin_id}'),
            Step('fingers', finger_open, 'open'),
            Step('detach', object_id, 'release'),
            Step('arm', poses['up']['arm'], 'up'),
            Step('arm', poses['rest']['arm'], 'rest')]


def ground_steps(plan, poses, finger_open, object_id, physics=None):
    """Put the held item back where it was picked (the reverse of the pick). physics (C6): down to the
    grasp pose before the jaws open, closed again at `above`."""
    if physics is not None:
        return [Step('arm', poses['up']['arm'], 'up'),
                Step('arm', plan['above'], 'above'),
                Step('arm', plan['hover'], 'descend'),
                Step('arm', plan['grasp'], 'descend'),
                Step('fingers', finger_open, 'open'),
                Step('release', object_id, 'release'),
                Step('wait', physics['release_wait_s'], 'release'),
                Step('arm', plan['above'], 'above'),
                Step('fingers', physics['finger_closed'], 'close'),
                Step('arm', poses['up']['arm'], 'up'),
                Step('arm', poses['rest']['arm'], 'rest')]
    return [Step('arm', poses['up']['arm'], 'up'),
            Step('arm', plan['above'], 'above'),
            Step('arm', plan['hover'], 'descend'),
            Step('fingers', finger_open, 'open'),
            Step('detach', object_id, 'release'),
            Step('arm', plan['above'], 'above'),
            Step('arm', poses['up']['arm'], 'up'),
            Step('arm', poses['rest']['arm'], 'rest')]


def bin_steps(poses, bin_id, plan, release_q, finger_open, finger_closed, object_id):
    """Take item object_id out of compartment bin_id and release it over the bin (one item).
    plan (grasping.arm.plan_unload): jaws hover just above the item, then lift straight up until
    it clears the rim. Attaching from above the rim instead (the item ~23 cm below the jaws)
    dragged it through the basket wall (A2b a2b_bin2). plan['via']: top first (unload.lift_vias)."""
    via = list(plan.get('via') or [])
    return [Step('arm', poses['up']['arm'], 'up'),
            Step('fingers', finger_closed, 'close'),          # jaws closed inside the compartment
            Step('arm', poses[f'over_{bin_id}']['arm'], f'over_{bin_id}'),
            Step('arm', plan['above'], 'above_item')] + \
           [Step('arm', q, 'descend') for q in via] + \
           [Step('arm', plan['hover'], 'descend'),
            Step('attach', object_id, 'attach')] + \
           [Step('arm', q, 'lift') for q in via[::-1]] + \
           [Step('arm', plan['above'], 'lift'),
            Step('arm', poses['up']['arm'], 'up'),
            Step('arm', release_q, 'over_bin'),
            Step('fingers', finger_open, 'open'),
            Step('detach', object_id, 'release'),
            Step('fingers', finger_closed, 'close'),
            Step('arm', poses['up']['arm'], 'up'),
            Step('arm', poses['rest']['arm'], 'rest')]


def recovery_steps(poses):
    """Back to the walking pose after a failed sequence (via `up`, like every named move)."""
    return [Step('arm', poses['up']['arm'], 'up'), Step('arm', poses['rest']['arm'], 'rest')]


class Runner:

    def __init__(self, io, move_time, finger_time, hold_timeout, poll=0.1):
        self.io, self.move_time, self.finger_time = io, move_time, finger_time
        self.hold_timeout, self.poll = hold_timeout, poll
        self.held = None                # object attached by the last attach step, until its detach
        self.gripped = False            # held by a physics grip step (let go by opening the jaws)

    def wait_safe(self, feedback, phase):
        """Hold until /safety/state is ok. False if that takes longer than the hold timeout."""
        if self.io.safety_ok():
            return True
        feedback(f'hold ({phase})')
        start = self.io.now()
        while not self.io.safety_ok():
            if self.io.now() - start > self.hold_timeout:
                return False
            self.io.sleep(self.poll)
        return True

    def run(self, steps, feedback=lambda phase: None, cancelled=lambda: False):
        """Execute steps; returns (success, message). A move stopped for safety is repeated
        once the state is ok again. Every step starts only while the state is ok. Once the item
        has been released (detach succeeded) it is where it was meant to go, so a later failure
        (e.g. the move back to `up`) is reported as success with a note."""
        released = False
        for step in steps:
            while True:
                if cancelled():
                    return False, 'cancelled'
                if not self.wait_safe(feedback, step.phase):
                    return False, 'safety_hold_timeout'
                feedback(step.phase)
                if step.kind == 'arm':
                    r = self.io.move_arm(step.value, self.move_time)
                    if r == 'interrupted':
                        continue
                    if r != 'ok':
                        if released:
                            return True, f'released; then arm_failed ({step.phase})'
                        return False, f'arm_failed ({step.phase})'
                elif step.kind == 'guarded':                # an arm move that stops on wrist contact (C6 step 2)
                    r = self.io.move_arm(step.value, self.move_time, guard=True)
                    if r == 'interrupted':
                        continue
                    if r not in ('ok', 'contact'):
                        return False, f'arm_failed ({step.phase})'
                elif step.kind == 'fingers':
                    if not self.io.fingers(step.value, self.finger_time):
                        return False, f'fingers_failed ({step.phase})'
                elif step.kind == 'attach':
                    if not self.io.attach(step.value):
                        return False, 'attach_failed'
                    self.held, self.gripped = step.value, False
                elif step.kind == 'detach':
                    if not self.io.detach(step.value):
                        return False, 'detach_failed'
                    self.held, released = None, True
                elif step.kind == 'grip':
                    self.held, self.gripped = step.value, True
                elif step.kind in ('release', 'drop'):
                    self.held, self.gripped, released = None, False, True
                elif step.kind == 'wait':
                    self.io.sleep(step.value)
                else:
                    raise ValueError(step.kind)
                break
        return True, 'ok'
