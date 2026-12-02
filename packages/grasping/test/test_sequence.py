"""Pick/place sequences and the arm safety rule, with a fake arm (no ROS)."""

import pytest

from grasping.sequence import Runner, bin_steps, ground_steps, pick_steps, store_steps

POSES = {'up': {'arm': ['up']}, 'rest': {'arm': ['rest']}, 'over_recyclable': {'arm': ['over_rec']}, 'over_residual': {'arm': ['over_res']}}
PLAN = {'above': ['above'], 'hover': ['hover'], 'lift': ['lift']}


class FakeIo:
    """Records what happened; `unsafe` is a set of times (ticks) when the safety state is not ok."""

    def __init__(self, unsafe=(), interrupt_at=(), fail=()):
        self.t = 0.0
        self.log = []
        self.unsafe = set(unsafe)
        self.interrupt_at = list(interrupt_at)      # arm targets that get interrupted once
        self.fail = set(fail)
        self.moving_while_unsafe = 0

    def now(self):
        return self.t

    def sleep(self, s):
        self.t = round(self.t + s, 6)

    def safety_ok(self):
        return int(self.t) not in self.unsafe

    def _act(self, what):
        if not self.safety_ok():
            self.moving_while_unsafe += 1
        self.log.append(what)

    def move_arm(self, q, secs):
        if q[0] in self.interrupt_at:
            self.interrupt_at.remove(q[0])
            self.log.append(('interrupted', q[0]))
            self.t += 1.0                           # the stop happens; state goes bad for this tick
            self.unsafe.add(int(self.t))
            return 'interrupted'
        if q[0] in self.fail:
            return 'failed'
        self._act(('arm', q[0]))
        self.t += 0.1
        return 'ok'

    def fingers(self, v, secs):
        self._act(('fingers', v))
        return True

    def attach(self, oid):
        self._act(('attach', oid))
        return 'attach' not in self.fail

    def detach(self, oid):
        self._act(('detach', oid))
        return True


def runner(io, hold=30.0):
    return Runner(io, move_time=2.5, finger_time=1.0, hold_timeout=hold)


def test_pick_order():
    io = FakeIo()
    ok, msg = runner(io).run(pick_steps(PLAN, POSES, ['show'], 0.075, 0.01, 'wm_001'))
    assert (ok, msg) == (True, 'ok')
    assert io.log == [('arm', 'up'), ('fingers', 0.075), ('arm', 'above'), ('arm', 'hover'),
                      ('attach', 'wm_001'), ('fingers', 0.01), ('arm', 'lift'), ('arm', 'show')]


def test_attach_happens_at_hover_before_closing():
    """Gazebo can't attach while touching: attach must come before the jaws close."""
    io = FakeIo()
    runner(io).run(pick_steps(PLAN, POSES, ['show'], 0.075, 0.01, 'x'))
    assert io.log.index(('attach', 'x')) == io.log.index(('arm', 'hover')) + 1
    assert io.log.index(('attach', 'x')) < io.log.index(('fingers', 0.01))


def test_store_and_bin_and_ground_sequences():
    io = FakeIo()
    assert runner(io).run(store_steps(POSES, 'residual', 0.075, 'a'))[0]
    assert ('arm', 'over_res') in io.log and io.log[-3:] == [('detach', 'a'), ('arm', 'up'), ('arm', 'rest')]
    io = FakeIo()
    assert runner(io).run(bin_steps(POSES, 'recyclable', PLAN, ['bin'], 0.075, 0.01, 'b'))[0]
    order = [e for e in io.log if e[0] in ('arm', 'attach', 'detach')]
    # into the compartment above the item, down, attach, straight up, only then swing
    assert order[order.index(('arm', 'over_rec')):order.index(('arm', 'bin')) + 2] == [
        ('arm', 'over_rec'), ('arm', 'above'), ('arm', 'hover'), ('attach', 'b'), ('arm', 'above'),
        ('arm', 'up'), ('arm', 'bin'), ('detach', 'b')]
    io = FakeIo()
    assert runner(io).run(ground_steps(PLAN, POSES, 0.075, 'c'))[0]
    assert io.log.index(('detach', 'c')) > io.log.index(('arm', 'hover'))


def test_no_step_starts_while_unsafe():
    io = FakeIo(unsafe={0, 1, 2})                      # someone near for the first 3 s
    ok, _ = runner(io).run(pick_steps(PLAN, POSES, ['show'], 0.075, 0.01, 'x'))
    assert ok and io.moving_while_unsafe == 0
    assert io.t >= 3.0


def test_interrupted_move_is_repeated_after_the_hold():
    io = FakeIo(interrupt_at=['hover'])
    ok, _ = runner(io).run(pick_steps(PLAN, POSES, ['show'], 0.075, 0.01, 'x'))
    assert ok and io.moving_while_unsafe == 0
    i = io.log.index(('interrupted', 'hover'))
    assert io.log[i + 1] == ('arm', 'hover')           # resumed at the same step
    assert io.log.count(('attach', 'x')) == 1


def test_hold_timeout_fails():
    io = FakeIo(unsafe=set(range(0, 100)))
    ok, msg = runner(io, hold=5.0).run(pick_steps(PLAN, POSES, ['show'], 0.075, 0.01, 'x'))
    assert (ok, msg) == (False, 'safety_hold_timeout') and io.log == []


@pytest.mark.parametrize('fail,msg', [({'hover'}, 'arm_failed (descend)'), ({'attach'}, 'attach_failed')])
def test_failures_are_reported(fail, msg):
    io = FakeIo(fail=fail)
    assert runner(io).run(pick_steps(PLAN, POSES, ['show'], 0.075, 0.01, 'x')) == (False, msg)


def test_cancel():
    io = FakeIo()
    calls = iter([False, False, True])
    assert runner(io).run(pick_steps(PLAN, POSES, ['show'], 0.075, 0.01, 'x'),
                          cancelled=lambda: next(calls, True)) == (False, 'cancelled')


def test_failure_after_release_still_counts_as_placed():
    """The item is in the compartment once detached; failing the move back to `up` doesn't undo that."""
    class FailLastUp(FakeIo):
        def move_arm(self, q, secs):
            if q[0] == 'up' and ('detach', 'a') in self.log:
                return 'failed'
            return super().move_arm(q, secs)
    io = FailLastUp()
    ok, msg = runner(io).run(store_steps(POSES, 'residual', 0.075, 'a'))
    assert ok and msg == 'released; then arm_failed (up)'


def test_every_walking_sequence_ends_in_rest():
    """The robot walks after store, put-back and bin: the arm must be in the walking pose."""
    for steps in (store_steps(POSES, 'residual', 0.075, 'a'), ground_steps(PLAN, POSES, 0.075, 'a'),
                  bin_steps(POSES, 'recyclable', PLAN, ['bin'], 0.075, 0.01, 'a')):
        assert steps[-1].value == ['rest'] and steps[-2].value == ['up']


def test_runner_tracks_the_held_item():
    """The node releases a held item after a failure (A2b: an item stayed attached)."""
    io = FakeIo(fail={'up'})
    r = runner(io)
    ok, _ = r.run(bin_steps(POSES, 'recyclable', PLAN, ['bin'], 0.075, 0.01, 'b')[3:])   # from above_item
    assert not ok and r.held == 'b'
    io = FakeIo()
    r = runner(io)
    assert r.run(bin_steps(POSES, 'recyclable', PLAN, ['bin'], 0.075, 0.01, 'b'))[0] and r.held is None


def test_store_with_a_planned_spot_lowers_the_item_with_the_jaws_closed():
    io = FakeIo()
    plan = {'above': ['above'], 'release': ['low']}
    assert runner(io).run(store_steps(POSES, 'recyclable', 0.075, 'a', plan))[0]
    order = [e for e in io.log if e[0] in ('arm', 'detach', 'fingers')]
    assert order == [('arm', 'up'), ('arm', 'above'), ('arm', 'low'), ('detach', 'a'),
                     ('arm', 'above'), ('arm', 'up'), ('arm', 'rest')]


PHYS = {'grip_wait_s': 0.5, 'release_wait_s': 0.5, 'finger_closed': 0.01}
PLAN_P = dict(PLAN, grasp=['grasp'])


def test_physics_off_is_the_attach_sequence():
    """grasp_mode:=attach (physics None) gives the same steps as before C6."""
    plan = {'above': ['above'], 'release': ['low']}
    assert pick_steps(PLAN, POSES, ['show'], 0.075, 0.01, 'x', None) == pick_steps(PLAN, POSES, ['show'], 0.075,
                                                                                  0.01, 'x')
    assert store_steps(POSES, 'residual', 0.075, 'a', plan, None) == store_steps(POSES, 'residual', 0.075, 'a', plan)
    assert ground_steps(PLAN, POSES, 0.075, 'c', None) == ground_steps(PLAN, POSES, 0.075, 'c')


def test_physics_pick_closes_on_the_item_without_attaching():
    io = FakeIo()
    r = runner(io)
    steps = pick_steps(PLAN_P, POSES, ['show'], 0.075, 0.01, 'x', PHYS)
    assert steps[:3] == pick_steps(PLAN, POSES, ['show'], 0.075, 0.01, 'x')[:3]     # the re-aim splits at 3
    t0 = io.t
    assert r.run(steps) == (True, 'ok')
    assert io.log == [('arm', 'up'), ('fingers', 0.075), ('arm', 'above'), ('arm', 'hover'), ('arm', 'grasp'),
                      ('fingers', 0.01), ('arm', 'lift'), ('arm', 'show')]
    assert r.held == 'x' and r.gripped and io.t - t0 >= 0.5                       # held by contact, waited


def test_physics_store_and_ground_open_the_jaws_to_let_go():
    plan = {'above': ['above'], 'release': ['low']}
    for steps in (store_steps(POSES, 'recyclable', 0.075, 'a', plan, PHYS),
                  store_steps(POSES, 'residual', 0.075, 'a', None, PHYS)):
        io = FakeIo()
        r = runner(io)
        r.held, r.gripped = 'a', True
        assert r.run(steps)[0] and r.held is None and not r.gripped
        assert not any(e[0] in ('attach', 'detach') for e in io.log)
        assert io.log[-3:] == [('fingers', 0.01), ('arm', 'up'), ('arm', 'rest')]   # walks with closed jaws
        assert steps[-1].value == ['rest'] and steps[-2].value == ['up']
    io = FakeIo()
    assert runner(io).run(store_steps(POSES, 'recyclable', 0.075, 'a', plan, PHYS))[0]
    assert io.log[:4] == [('arm', 'up'), ('arm', 'above'), ('arm', 'low'), ('fingers', 0.075)]   # open at the spot
    io = FakeIo()
    assert runner(io).run(ground_steps(PLAN_P, POSES, 0.075, 'c', PHYS))[0]
    assert io.log.index(('fingers', 0.075)) == io.log.index(('arm', 'grasp')) + 1  # down to the grasp pose first
    assert not any(e[0] == 'detach' for e in io.log)


def test_physics_release_at_above_opens_over_the_spot():
    plan = {'above': ['above'], 'release': ['low'], 'via': [['v']]}
    io = FakeIo()
    assert runner(io).run(store_steps(POSES, 'recyclable', 0.075, 'a', plan, PHYS))[0]
    assert ('arm', 'low') in io.log                                              # off: lowered first
    io = FakeIo()
    r = runner(io)
    r.held, r.gripped = 'a', True
    assert r.run(store_steps(POSES, 'recyclable', 0.075, 'a', plan, dict(PHYS, release_at='above')))[0]
    assert io.log == [('arm', 'up'), ('arm', 'above'), ('fingers', 0.075), ('fingers', 0.01), ('arm', 'up'),
                      ('arm', 'rest')]                                           # open at the point above the spot
    assert r.held is None and not r.gripped
    kinds = [s.kind for s in store_steps(POSES, 'recyclable', 0.075, 'a', plan, dict(PHYS, release_at='above'))]
    assert 'drop' in kinds and 'release' not in kinds                            # the check rests it at `release`
    assert 'drop' not in [s.kind for s in store_steps(POSES, 'recyclable', 0.075, 'a', plan, PHYS)]


def test_physics_release_counts_as_placed():
    class FailLastUp(FakeIo):
        def move_arm(self, q, secs):
            if q[0] == 'up' and ('fingers', 0.075) in self.log:
                return 'failed'
            return super().move_arm(q, secs)
    io = FailLastUp()
    ok, msg = runner(io).run(store_steps(POSES, 'residual', 0.075, 'a', None, PHYS))
    assert ok and msg == 'released; then arm_failed (up)'


def test_physics_bin_unload_still_attaches():
    io = FakeIo()
    assert runner(io).run(bin_steps(POSES, 'recyclable', PLAN, ['bin'], 0.075, 0.01, 'b'))[0]
    assert ('attach', 'b') in io.log and ('detach', 'b') in io.log


@pytest.mark.parametrize('guard', [None, {'force_n': 5.0}])
def test_physics_guard_makes_the_last_descend_guarded(guard):
    """C6 step 2: physics.guard turns the move down to the grasp into a guarded move (stopped on contact counts
    as reached); off: the plain arm move of step 0."""
    phys = dict(PHYS, guard=guard)
    steps = pick_steps(PLAN_P, POSES, ['show'], 0.075, 0.01, 'obj', phys)
    assert steps[4].kind == ('guarded' if guard else 'arm') and steps[4].value == ['grasp']

    class ContactIo(FakeIo):
        def move_arm(self, q, secs, guard=False):
            if guard:
                self.log.append(('guarded', q[0]))
                return 'contact'
            return super().move_arm(q, secs)
    io = ContactIo()
    assert Runner(io, 2.0, 1.0, 30.0).run(steps) == (True, 'ok')
    assert (('guarded', 'grasp') in io.log) == bool(guard)
