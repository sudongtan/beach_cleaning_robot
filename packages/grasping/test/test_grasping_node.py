"""Grasping node against fake controllers, a fake /sim/attach, a fake world model and safety
state (own ROS domain). Needs a sourced ROS environment (skipped otherwise)."""

import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest

rclpy = pytest.importorskip('rclpy')
pytest.importorskip('beach_interfaces')
pytest.importorskip('pinocchio')
os.environ.setdefault('ROS_DOMAIN_ID', '65')
os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'

from beach_interfaces.action import PickObject, PlaceObject  # noqa: E402
from beach_interfaces.msg import TrashItem, WorldModel  # noqa: E402
from beach_interfaces.srv import SimAttach  # noqa: E402
from control_msgs.action import FollowJointTrajectory  # noqa: E402
from control_msgs.msg import JointTrajectoryControllerState  # noqa: E402
from geometry_msgs.msg import PoseStamped, WrenchStamped  # noqa: E402
from sensor_msgs.msg import Image  # noqa: E402
from rclpy.action import ActionClient, ActionServer, CancelResponse  # noqa: E402
from rclpy.callback_groups import ReentrantCallbackGroup  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile  # noqa: E402
from std_msgs.msg import String  # noqa: E402

from grasping.arm import ARM, TIPS  # noqa: E402
from grasping.collision import State  # noqa: E402
from grasping.moveit_planner import plan_move  # noqa: E402
from grasping.node import GraspingNode  # noqa: E402

REPO = str(Path(__file__).resolve().parents[3])
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class Fakes:

    def __init__(self, node):
        self.n = node
        self.arm_goals, self.arm_secs, self.cancelled, self.sim_calls = [], [], 0, []
        self.arm_paths = []                         # every point of each arm goal: [(positions, secs)]
        self.fail_goal = None                       # number of the arm goal that fails (1 = first)
        self.on_goal = {}                           # arm goal number -> called when it ends (before succeed)
        cb = ReentrantCallbackGroup()
        for name in ('arm_controller', 'gripper_controller'):
            ActionServer(node, FollowJointTrajectory, f'/{name}/follow_joint_trajectory',
                         self.execute(name), callback_group=cb, cancel_callback=lambda _: CancelResponse.ACCEPT)
        node.create_service(SimAttach, '/sim/attach', self.sim('attach'), callback_group=cb)
        node.create_service(SimAttach, '/sim/detach', self.sim('detach'), callback_group=cb)
        self.safety = node.create_publisher(String, '/safety/state', LATCHED)
        self.wm = node.create_publisher(WorldModel, '/world_model', 10)

    def execute(self, name):
        def cb(goal_handle):
            if name == 'arm_controller':
                p = goal_handle.request.trajectory.points[0]
                self.arm_goals.append(list(p.positions))
                self.arm_secs.append(p.time_from_start.sec + p.time_from_start.nanosec * 1e-9)
                self.arm_paths.append([(list(x.positions), x.time_from_start.sec + x.time_from_start.nanosec * 1e-9)
                                       for x in goal_handle.request.trajectory.points])
            end = time.monotonic() + 0.3
            while time.monotonic() < end:
                if goal_handle.is_cancel_requested:
                    self.cancelled += 1
                    goal_handle.canceled()
                    return FollowJointTrajectory.Result()
                time.sleep(0.01)
            if name == 'arm_controller' and len(self.arm_goals) in self.on_goal:
                self.on_goal.pop(len(self.arm_goals))()
            goal_handle.succeed()
            if name == 'arm_controller' and len(self.arm_goals) == self.fail_goal:
                return FollowJointTrajectory.Result(error_code=-5)   # GOAL_TOLERANCE_VIOLATED
            return FollowJointTrajectory.Result(error_code=0)
        return cb

    def sim(self, kind):
        def cb(req, res):
            self.sim_calls.append((kind, req.object_id))
            res.success, res.message = True, 'ok'
            return res
        return cb


def make_system(cls, mode='attach'):
    rclpy.init()
    grasping = cls(parameter_overrides=[Parameter('repo', value=REPO), Parameter('base_frame', value='base_link'),
                                        Parameter('grasp_mode', value=mode)])
    fake_node = rclpy.create_node('fakes')
    fakes = Fakes(fake_node)
    ex = MultiThreadedExecutor()
    ex.add_node(grasping)
    ex.add_node(fake_node)
    t = threading.Thread(target=ex.spin, daemon=True)
    t.start()
    wm = WorldModel()
    wm.items.append(TrashItem(id='wm_000', scene_id='trash_03'))
    end = time.monotonic() + 3.0
    while time.monotonic() < end and grasping.scene_ids.get('wm_000') != 'trash_03':
        fakes.wm.publish(wm)
        time.sleep(0.05)
    yield grasping, fake_node, fakes
    ex.shutdown()
    grasping.destroy_node()
    fake_node.destroy_node()
    rclpy.try_shutdown()


@pytest.fixture
def system():
    yield from make_system(GraspingNode)


@pytest.fixture
def physics_system():
    yield from make_system(GraspingNode, 'physics')


def set_safety(grasping, fakes, state):
    """Publish a safety state and wait until the grasping node has it."""
    fakes.safety.publish(String(data=state))
    end = time.monotonic() + 3.0
    while time.monotonic() < end and grasping.safety_state != state:
        time.sleep(0.02)
    assert grasping.safety_state == state


def send(node, action, name, goal, timeout=60.0):
    client = ActionClient(node, action, name)
    assert client.wait_for_server(timeout_sec=5.0)
    fut = client.send_goal_async(goal)
    end = time.monotonic() + timeout
    while not fut.done() and time.monotonic() < end:
        time.sleep(0.02)
    res = fut.result().get_result_async()
    while not res.done() and time.monotonic() < end:
        time.sleep(0.02)
    return res.result().result


def pick_goal():
    g = PickObject.Goal(id='wm_000')
    g.pose = PoseStamped()
    g.pose.header.frame_id = 'base_link'
    g.pose.pose.position.x, g.pose.pose.position.z = 0.48, -0.285 + 0.033
    g.pose.pose.orientation.w = 1.0
    return g


def test_pick_and_store(system):
    grasping, node, fakes = system
    set_safety(grasping, fakes, 'ok')
    r = send(node, PickObject, '/grasp/pick', pick_goal())
    assert r.success, r.message
    assert fakes.sim_calls == [('attach', 'trash_03')]
    assert len(fakes.arm_goals) == 5                       # up, above, hover, lift, show
    r = send(node, PlaceObject, '/grasp/place',
             PlaceObject.Goal(target=PlaceObject.Goal.COMPARTMENT, item_id='wm_000', bin_id='recyclable'))
    assert r.success, r.message
    assert fakes.sim_calls[-1] == ('detach', 'trash_03')


def test_physics_pick_and_store_hold_by_contact(physics_system):
    """grasp_mode:=physics (C6): no /sim/attach or /sim/detach; the jaws go down to the grasp pose."""
    grasping, node, fakes = physics_system
    set_safety(grasping, fakes, 'ok')
    g = pick_goal()
    g.size.x, g.size.y, g.size.z = 0.115, 0.066, 0.066     # bottom at -0.285
    r = send(node, PickObject, '/grasp/pick', g)
    assert r.success, r.message
    assert r.message.startswith('ok (finger gap ')
    assert fakes.sim_calls == []
    assert len(fakes.arm_goals) == 6                       # up, above, hover, grasp, lift, show
    tips = grasping.arm.fk(fakes.arm_goals[3], TIPS)[0]
    assert tips[2] == pytest.approx(-0.285 + 0.005, abs=grasping.cfg['ik_tolerance_m'])
    r = send(node, PlaceObject, '/grasp/place',
             PlaceObject.Goal(target=PlaceObject.Goal.COMPARTMENT, item_id='wm_000', bin_id='recyclable'))
    assert r.success, r.message
    assert fakes.sim_calls == []


@pytest.mark.parametrize('profile', ['', 'c_all'])
def test_row_profile_reaches_the_physics_store(monkeypatch, profile):
    """c_all: PROFILE=c_all (BEACH_PROFILE) opens above the spot with hover's jaws (C6 step0_above); without a
    profile grasping.yaml's lowered release stays."""
    monkeypatch.setenv('BEACH_PROFILE', profile)
    for grasping, _, _ in make_system(GraspingNode, 'physics'):
        phys = grasping.cfg['physics']
        assert (phys['release_at'], phys['keep_jaws']) == (('above', True) if profile else ('lowered', False))


def test_arm_holds_while_not_ok_and_resumes(system):
    grasping, node, fakes = system
    set_safety(grasping, fakes, 'slow')                      # someone within 3 m: no arm motion at all
    result = {}
    th = threading.Thread(target=lambda: result.update(r=send(node, PickObject, '/grasp/pick', pick_goal())))
    th.start()
    time.sleep(4.0)                                          # IK (~1.5 s) then waiting
    assert fakes.arm_goals == [] and fakes.sim_calls == []
    fakes.safety.publish(String(data='ok'))
    while len(fakes.arm_goals) < 3:                          # moving again
        time.sleep(0.01)
    fakes.safety.publish(String(data='stop'))                # person steps in mid-move
    time.sleep(1.0)
    n = len(fakes.arm_goals)
    assert fakes.cancelled >= 1
    time.sleep(1.0)
    assert len(fakes.arm_goals) == n                         # nothing new while stopped
    fakes.safety.publish(String(data='ok'))
    th.join(timeout=30.0)
    assert result['r'].success, result['r'].message
    assert fakes.sim_calls == [('attach', 'trash_03')]


def test_stop_holds_the_controller_reference(system):
    """safety_stop hold_reference: a move stopped by not-ok is preempted by a goal to the reference."""
    grasping, node, fakes = system
    assert grasping.cfg['safety_stop'] == 'hold_reference'
    ref = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    pub = node.create_publisher(JointTrajectoryControllerState, '/arm_controller/controller_state', 10)
    msg = JointTrajectoryControllerState(joint_names=list(reversed(ARM)))      # order by name, not index
    msg.reference.positions = list(reversed(ref))
    running = threading.Event()
    running.set()

    def publish():
        while running.is_set():
            pub.publish(msg)
            time.sleep(0.02)
    th_ref = threading.Thread(target=publish, daemon=True)
    th_ref.start()
    set_safety(grasping, fakes, 'ok')
    result = {}
    th = threading.Thread(target=lambda: result.update(r=send(node, PickObject, '/grasp/pick', pick_goal())))
    th.start()
    while len(fakes.arm_goals) < 3:
        time.sleep(0.01)
    n = len(fakes.arm_goals)
    fakes.safety.publish(String(data='slow'))
    time.sleep(1.0)
    assert len(fakes.arm_goals) == n + 1 and fakes.arm_goals[n] == pytest.approx(ref)
    assert fakes.cancelled == 0
    fakes.safety.publish(String(data='ok'))
    th.join(timeout=30.0)
    running.clear()
    assert result['r'].success, result['r'].message


def test_moves_are_stretched_to_the_joint_speed_cap(system):
    """max_joint_speed_radps: a move from the controller reference takes at least max |dq| / cap."""
    grasping, node, fakes = system
    vmax, base = grasping.cfg['max_joint_speed_radps'], grasping.cfg['move_time_s']
    assert vmax > 0
    pub = node.create_publisher(JointTrajectoryControllerState, '/arm_controller/controller_state', 10)
    msg = JointTrajectoryControllerState(joint_names=list(ARM))
    msg.reference.positions = [0.0] * len(ARM)              # every move starts at zero (fake)
    running = threading.Event()
    running.set()

    def publish():
        while running.is_set():
            pub.publish(msg)
            time.sleep(0.02)
    threading.Thread(target=publish, daemon=True).start()
    time.sleep(0.3)
    set_safety(grasping, fakes, 'ok')
    r = send(node, PickObject, '/grasp/pick', pick_goal())
    running.clear()
    assert r.success, r.message
    for q, secs in zip(fakes.arm_goals, fakes.arm_secs):
        assert secs == pytest.approx(max(base, max(abs(v) for v in q) / vmax), abs=1e-6)
    assert max(fakes.arm_secs) > base                      # at least one move was stretched


def test_unreachable_pick_is_refused(system):
    grasping, node, fakes = system
    set_safety(grasping, fakes, 'ok')
    g = pick_goal()
    g.pose.pose.position.x = 1.2
    r = send(node, PickObject, '/grasp/pick', g)
    assert not r.success and r.message.startswith('outside_envelope') and fakes.arm_goals == []


def test_pick_hovers_over_the_item_height_from_the_goal(system):
    grasping, node, fakes = system
    set_safety(grasping, fakes, 'ok')
    g = pick_goal()
    g.size.x, g.size.y, g.size.z = 0.115, 0.066, 0.066
    r = send(node, PickObject, '/grasp/pick', g)
    assert r.success, r.message
    tips_z = grasping.arm.fk(fakes.arm_goals[2], TIPS)[0][2]          # hover
    top = g.pose.pose.position.z + g.size.z / 2
    assert tips_z == pytest.approx(top + grasping.cfg['hover_above_item_m'], abs=grasping.cfg['ik_tolerance_m'])


def base_in_odom(grasping, y):
    """odom -> base_link: the body y m to the left of the odom origin (static: lookups take the newest)."""
    from geometry_msgs.msg import TransformStamped
    t = TransformStamped()
    t.header.frame_id, t.child_frame_id = 'odom', 'base_link'
    t.transform.translation.y, t.transform.rotation.w = y, 1.0
    grasping.tf_buffer.set_transform_static(t, 'test')


def odom_pick(grasping, fakes, reaim):
    """Pick an item given in odom while the body moves 3 cm to the left once the arm is at `above`
    (robot_lab yaws during the swing to `up`, b5b_s4g)."""
    grasping.cfg['pick_reaim_m'] = reaim
    base_in_odom(grasping, 0.0)
    g = pick_goal()
    g.pose.header.frame_id = 'odom'
    fakes.on_goal[2] = lambda: base_in_odom(grasping, 0.03)          # goal 2 = above
    return g


def test_pick_reaims_when_the_body_moved_before_the_descent(system):
    grasping, node, fakes = system
    set_safety(grasping, fakes, 'ok')
    r = send(node, PickObject, '/grasp/pick', odom_pick(grasping, fakes, 0.01))
    assert r.success, r.message
    assert len(fakes.arm_goals) == 6                       # up, above, above again, hover, lift, show
    tips = grasping.arm.fk(fakes.arm_goals[3], TIPS)[0]
    assert tips[1] == pytest.approx(-0.03, abs=grasping.cfg['ik_tolerance_m'])


def test_pick_without_reaim_descends_to_the_planned_spot(system):
    grasping, node, fakes = system
    set_safety(grasping, fakes, 'ok')
    r = send(node, PickObject, '/grasp/pick', odom_pick(grasping, fakes, None))
    assert r.success, r.message
    assert len(fakes.arm_goals) == 5
    tips = grasping.arm.fk(fakes.arm_goals[2], TIPS)[0]
    assert tips[1] == pytest.approx(0.0, abs=grasping.cfg['ik_tolerance_m'])


def test_pick_keeps_its_plan_when_the_body_moved_less_than_the_threshold(system):
    grasping, node, fakes = system
    set_safety(grasping, fakes, 'ok')
    r = send(node, PickObject, '/grasp/pick', odom_pick(grasping, fakes, 0.05))
    assert r.success, r.message
    assert len(fakes.arm_goals) == 5


def gt_objects(*objs):
    from vision_msgs.msg import Detection3D, Detection3DArray
    arr = Detection3DArray()
    arr.header.frame_id = 'base_link'
    for oid, (x, y, z) in objs:
        d = Detection3D(id=oid)
        d.bbox.center.position.x, d.bbox.center.position.y, d.bbox.center.position.z = x, y, z
        d.bbox.center.orientation.w = 1.0
        arr.detections.append(d)
    return arr


def test_pick_refused_when_the_item_is_not_at_the_grasp_point(system):
    """A2b: a phantom item carried the scene id of an item already in the basket; attach mode
    attached it there, far from the jaws."""
    from vision_msgs.msg import Detection3DArray
    grasping, node, fakes = system
    set_safety(grasping, fakes, 'ok')
    pub = node.create_publisher(Detection3DArray, '/sim/ground_truth/objects', 10)
    end = time.monotonic() + 3.0
    while time.monotonic() < end and grasping.gt is None:
        pub.publish(gt_objects(('trash_03', (-0.2, 0.0, 0.05))))      # in the basket
        time.sleep(0.05)
    r = send(node, PickObject, '/grasp/pick', pick_goal())
    assert not r.success and r.message == 'no_sim_object'
    assert fakes.sim_calls == [] and fakes.arm_goals == []

    g = pick_goal()                                                   # really there: picked
    p = g.pose.pose.position
    grasping.gt = gt_objects(('trash_03', (p.x, p.y, p.z)))
    r = send(node, PickObject, '/grasp/pick', g)
    assert r.success, r.message
    assert fakes.sim_calls == [('attach', 'trash_03')]


def bin_goal():
    g = PlaceObject.Goal(target=PlaceObject.Goal.BIN, item_id='wm_000', bin_id='recyclable')
    g.pose = PoseStamped()
    g.pose.header.frame_id = 'base_link'
    g.pose.pose.position.x, g.pose.pose.position.z = 0.87, 0.5 - 0.285     # bin rim centre ahead
    g.pose.pose.orientation.w = 1.0
    return g


def test_bin_place_takes_the_item_from_inside_the_compartment(system):
    """A2b a2b_bin2: attaching from above the rim dragged the item through the basket wall."""
    from grasping.arm import compartment
    grasping, node, fakes = system
    set_safety(grasping, fakes, 'ok')
    c = compartment(grasping.arm, 'recyclable')
    item = ((c['x'][0] + c['x'][1]) / 2, (c['y'][0] + c['y'][1]) / 2, c['floor'] + 0.011)   # cigarette pack
    grasping.gt = gt_objects(('trash_03', item))
    grasping.gt.detections[0].bbox.size.x, grasping.gt.detections[0].bbox.size.y = 0.088, 0.055
    grasping.gt.detections[0].bbox.size.z = 0.022
    r = send(node, PlaceObject, '/grasp/place', bin_goal())
    assert r.success, r.message
    assert fakes.sim_calls == [('attach', 'trash_03'), ('detach', 'trash_03')]
    n = grasping.cfg['unload'].get('lift_vias') or 0
    hover = grasping.arm.fk(fakes.arm_goals[3 + n], TIPS)[0]                 # up, over, above, vias, hover
    assert hover[2] == pytest.approx(item[2] + 0.011 + grasping.cfg['hover_above_item_m'], abs=0.006)
    assert hover[:2] == pytest.approx(item[:2], abs=0.01)
    release = fakes.arm_goals[-3]
    assert abs(release[0]) <= 1.0 + 1e-6                                     # front side: no half-turn swing


def test_failed_bin_place_releases_the_item(system):
    from grasping.arm import compartment
    grasping, node, fakes = system
    set_safety(grasping, fakes, 'ok')
    c = compartment(grasping.arm, 'recyclable')
    grasping.gt = gt_objects(('trash_03', ((c['x'][0] + c['x'][1]) / 2, 0.07, c['floor'] + 0.03)))
    grasping.gt.detections[0].bbox.size.z = 0.06
    fakes.fail_goal = 5 + (grasping.cfg['unload'].get('lift_vias') or 0)   # up, over, above, vias, hover,
                                                                            # then the lift out fails
    r = send(node, PlaceObject, '/grasp/place', bin_goal())
    assert not r.success and 'item released' in r.message
    assert fakes.sim_calls == [('attach', 'trash_03'), ('detach', 'trash_03')]


def test_bin_place_refused_when_the_item_is_not_in_the_basket(system):
    """A2b a2b_full1: the tin had left the basket; the unload tried an item 20 m behind the robot.
    A distinct reason lets the task free the compartment and look for the item again."""
    grasping, node, fakes = system
    set_safety(grasping, fakes, 'ok')
    grasping.gt = gt_objects(('trash_03', (-20.392, -2.813, -0.528)))
    r = send(node, PlaceObject, '/grasp/place', bin_goal())
    assert not r.success and r.message.startswith('not_in_basket')
    assert fakes.sim_calls == [] and fakes.arm_goals == []


def hold_at_show_pose(grasping, size, yaw=0.6):
    """TF of the jaw tips at the show pose, and ground truth of an item hanging below them."""
    import numpy as np
    from geometry_msgs.msg import TransformStamped
    t, R = grasping.arm.pose(grasping.cfg['show_pose'], TIPS)
    tf = TransformStamped()
    tf.header.frame_id, tf.child_frame_id = 'base_link', TIPS
    tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = map(float, t)
    w = np.sqrt(max(1e-12, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    tf.transform.rotation.w = w
    tf.transform.rotation.x = (R[2, 1] - R[1, 2]) / (4 * w)
    tf.transform.rotation.y = (R[0, 2] - R[2, 0]) / (4 * w)
    tf.transform.rotation.z = (R[1, 0] - R[0, 1]) / (4 * w)
    grasping.tf_buffer.set_transform_static(tf, 'test')
    # the arm is at the show pose (a pick ends there): the collision check starts the store from it
    grasping.arm_reference = (dict(zip(ARM, grasping.cfg['show_pose'])), time.monotonic() + 60.0)
    c = t + R @ np.array([size[2] / 2 + grasping.cfg['hover_above_item_m'], 0.0, 0.0])   # tool x = down
    grasping.gt = gt_objects(('trash_03', tuple(c)))
    d = grasping.gt.detections[0]
    d.bbox.size.x, d.bbox.size.y, d.bbox.size.z = size
    d.bbox.center.orientation.z, d.bbox.center.orientation.w = np.sin(yaw / 2), np.cos(yaw / 2)
    return c


def store_goal():
    return PlaceObject.Goal(target=PlaceObject.Goal.COMPARTMENT, item_id='wm_000', bin_id='recyclable')


def test_store_lowers_the_item_to_a_spot_in_the_compartment(system):
    grasping, node, fakes = system
    set_safety(grasping, fakes, 'ok')
    hold_at_show_pose(grasping, (0.21, 0.065, 0.065))                 # PET bottle
    r = send(node, PlaceObject, '/grasp/place', store_goal())
    assert r.success, r.message
    over = grasping.arm.fk(grasping.arm.poses['over_recyclable']['arm'], TIPS)[0]
    low = min((grasping.arm.fk(q, TIPS)[0] for q in fakes.arm_goals), key=lambda t: t[2])   # the release
    assert low[2] < over[2] - 0.05
    assert fakes.sim_calls == [('detach', 'trash_03')]


def test_store_refused_when_the_compartment_is_full(system):
    """Still held, nothing moved: the task puts the item back and empties the basket first."""
    from grasping.arm import compartment
    grasping, node, fakes = system
    set_safety(grasping, fakes, 'ok')
    hold_at_show_pose(grasping, (0.11, 0.075, 0.075))                 # tin
    c = compartment(grasping.arm, 'recyclable')
    pile = gt_objects(('trash_05', (sum(c['x']) / 2, sum(c['y']) / 2, c['rim'] - 0.06))).detections[0]
    pile.bbox.size.x, pile.bbox.size.y, pile.bbox.size.z = 0.34, 0.15, 0.08
    grasping.gt.detections.append(pile)
    r = send(node, PlaceObject, '/grasp/place', store_goal())
    assert not r.success and r.message.startswith('compartment_full')
    assert fakes.sim_calls == [] and fakes.arm_goals == []


def test_store_without_ground_truth_releases_from_the_fixed_pose(system):
    grasping, node, fakes = system
    set_safety(grasping, fakes, 'ok')
    grasping.gt = gt_objects(('trash_03', (0.5, 0.0, 0.0)))           # no TF of the jaw tips
    r = send(node, PlaceObject, '/grasp/place', store_goal())
    assert r.success, r.message
    assert fakes.arm_goals[1] == pytest.approx(grasping.arm.poses['over_recyclable']['arm'])
    assert fakes.sim_calls == [('detach', 'trash_03')]


def test_bin_place_of_an_item_already_in_the_bin_succeeds_without_moving(system):
    """A2b a2b_dev1: a bottle lying on the jar came out with it and fell into the bin."""
    grasping, node, fakes = system
    set_safety(grasping, fakes, 'ok')
    grasping.gt = gt_objects(('trash_03', (0.811, 0.034, -0.250)))     # bin rim centre at x 0.87
    r = send(node, PlaceObject, '/grasp/place', bin_goal())
    assert r.success and r.message == 'already_in_bin'
    assert fakes.sim_calls == [] and fakes.arm_goals == []


SAND = 0.20            # B1: robot and bin both stand on sand this far above map z 0
BODY = 0.285           # base_link above the sand (loaded walking height)


def map_bin_goal(grasping, rim_map):
    """Bin goal in the map frame (as the task sends it), base_link on SAND + BODY, bin centre 0.87 ahead."""
    from geometry_msgs.msg import TransformStamped
    tf = TransformStamped()
    tf.header.frame_id, tf.child_frame_id = 'map', 'base_link'
    tf.transform.translation.z = SAND + BODY
    tf.transform.rotation.w = 1.0
    grasping.tf_buffer.set_transform_static(tf, 'test')
    g = bin_goal()
    g.pose.header.frame_id = 'map'
    g.pose.pose.position.z = rim_map
    return g


def test_bin_place_on_raised_sand_releases_over_the_real_rim(system):
    """B1: with the task's rim from the terrain (0.50 + SAND in map) the item is released
    clearance_above_rim_m above the real rim; the old fixed 0.50 put it SAND lower."""
    from grasping.arm import compartment
    grasping, node, fakes = system
    set_safety(grasping, fakes, 'ok')
    c = compartment(grasping.arm, 'recyclable')
    item = ((c['x'][0] + c['x'][1]) / 2, (c['y'][0] + c['y'][1]) / 2, c['floor'] + 0.011)   # cigarette pack
    grasping.gt = gt_objects(('trash_03', item))
    grasping.gt.detections[0].bbox.size.z = 0.022
    r = send(node, PlaceObject, '/grasp/place', map_bin_goal(grasping, 0.50 + SAND))
    assert r.success, r.message
    tips = grasping.arm.fk(fakes.arm_goals[-3], TIPS)[0]
    rim_base = 0.50 - BODY
    hang = 0.022 + grasping.cfg['hover_above_item_m']
    assert tips[2] == pytest.approx(rim_base + grasping.limits['bin_drop']['clearance_above_rim_m'] + hang,
                                    abs=0.006)


def test_already_in_bin_uses_the_raised_rim(system):
    """B1: an item lying in a bin on raised sand, above map z 0.50 but below the real rim."""
    grasping, node, fakes = system
    set_safety(grasping, fakes, 'ok')
    grasping.gt = gt_objects(('trash_03', (0.811, 0.034, 0.60 - SAND - BODY)))     # map z 0.60
    r = send(node, PlaceObject, '/grasp/place', map_bin_goal(grasping, 0.50 + SAND))
    assert r.success and r.message == 'already_in_bin'
    assert fakes.sim_calls == [] and fakes.arm_goals == []
    r = send(node, PlaceObject, '/grasp/place', map_bin_goal(grasping, 0.50))           # bin_rim: fixed
    assert not r.success and r.message.startswith('not_in_basket')


def test_tall_hang_out_of_reach_is_released_lower_over_the_rim(system):
    """b1_rim seed 4: bin_unreachable 3x once the rim was right. A hang the arm can't lift
    clearance_above_rim_m over the rim is released lower, but at least min_clearance_above_rim_m."""
    from grasping.arm import bin_release_target, compartment, near
    grasping, node, fakes = system
    set_safety(grasping, fakes, 'ok')
    bd = grasping.limits['bin_drop']
    c = compartment(grasping.arm, 'recyclable')
    size_z = 0.10                                     # hangs lower than any item lying flat (a tilted can)
    item = ((c['x'][0] + c['x'][1]) / 2, (c['y'][0] + c['y'][1]) / 2, c['floor'] + size_z / 2)
    grasping.gt = gt_objects(('trash_03', item))
    d = grasping.gt.detections[0]
    d.bbox.size.x, d.bbox.size.y, d.bbox.size.z = 0.066, 0.066, size_z
    hang = size_z + grasping.cfg['hover_above_item_m']
    goal = bin_goal()
    rim = goal.pose.pose.position.z
    up = grasping.arm.poses['up']['arm']
    full = grasping.arm.ik(bin_release_target((0.87, 0.0, rim), 0.87 - 0.30, bd, hang), bd['max_tilt_deg'],
                           seed_q=up, bounds=near(up, grasping.cfg['release_joint_spread_rad']))[0]
    assert not full                                   # the case under test: out of reach at full clearance
    r = send(node, PlaceObject, '/grasp/place', goal)
    assert r.success, r.message
    tips = grasping.arm.fk(fakes.arm_goals[-3], TIPS)[0]
    clearance = tips[2] - hang - rim
    assert bd['min_clearance_above_rim_m'] - 0.006 <= clearance < bd['clearance_above_rim_m'] - 0.005


class DetourPlanner:
    """planner:=b6 without MoveIt: every move as a 3-point path, the waist 0.05 rad off the line at its middle."""

    def __init__(self, vmax):
        self.vmax = vmax

    def plan(self, qa, qb, state, phase):
        mid = (qa + qb) / 2
        mid[0] += 0.05
        pts = [qa, mid, qb]
        t = [0.0]
        for a, b in zip(pts[:-1], pts[1:]):
            t.append(t[-1] + float(np.max(np.abs(b - a))) / self.vmax)
        yield {'planner': 'detour', 'ok': True, 'plan_s': 0.0, 'points': pts, 'times': t}


@pytest.fixture
def moveit_system():
    """The B6 node (planner:=b6) with DetourPlanner instead of MoveIt."""
    from grasping.moveit_node import MoveItGraspingNode

    class DetourNode(MoveItGraspingNode):
        def make_planner(self):
            return DetourPlanner(self.cfg['max_joint_speed_radps'])
    yield from make_system(DetourNode)


def test_planned_paths_are_followed_and_stop_for_safety(moveit_system):
    """planner:=b6: the arm goals carry the checked paths (no joint over the cap, at least the scripted
    duration); a stop mid-path cancels (no fresh reference) and the move resumes on its path."""
    grasping, node, fakes = moveit_system
    rest = np.asarray(grasping.arm.poses['rest']['arm'], dtype=float)
    up = np.asarray(grasping.arm.poses['up']['arm'], dtype=float)
    assert plan_move(grasping.collision, grasping.planner, rest, up, State(), 'up')[0]['planner'] == 'detour'
    set_safety(grasping, fakes, 'ok')
    result = {}
    th = threading.Thread(target=lambda: result.update(r=send(node, PickObject, '/grasp/pick', pick_goal())))
    th.start()
    while len(fakes.arm_goals) < 2:
        time.sleep(0.01)
    fakes.safety.publish(String(data='stop'))
    time.sleep(1.0)
    assert fakes.cancelled >= 1
    fakes.safety.publish(String(data='ok'))
    th.join(timeout=30.0)
    assert result['r'].success, result['r'].message
    planned = [g for g in fakes.arm_paths if len(g) > 1]
    assert len(planned) >= 5                               # up, above, hover, lift, show (and the resumed one)
    for g in planned:
        assert len(g) == 2                                 # the start point dropped: mid, goal
        assert g[-1][1] >= grasping.cfg['move_time_s'] - 1e-6
        assert g[1][1] > g[0][1] > 0


def yawed_goal(deg):
    g = pick_goal()
    g.pose.pose.orientation.z, g.pose.pose.orientation.w = np.sin(np.radians(deg) / 2), np.cos(np.radians(deg) / 2)
    g.size.x, g.size.y, g.size.z = 0.115, 0.066, 0.066                 # a can lying, its long side along x
    return g


def gap_at(grasping, fakes, goal_no, gap):
    """When arm goal goal_no ends, the gripper feedback reads a jaw opening of gap (m)."""
    fakes.on_goal[goal_no] = lambda: setattr(grasping, 'fingers_now', (
        {'arm_left_finger': gap / 2, 'arm_right_finger': -gap / 2}, time.monotonic()))


@pytest.mark.parametrize('source', [None, 'own', 'simple_grasping'])
def test_physics_candidates_open_the_jaws_across_the_narrow_side(physics_system, source):
    """C6 step 1: physics.candidates null (step 0) leaves the jaws where the IK puts the wrist (for an item
    yawed 45 deg: not across it); own / simple_grasping open them across the can's narrow side."""
    grasping, node, fakes = physics_system
    grasping.physics['candidates'] = source
    set_safety(grasping, fakes, 'ok')
    r = send(node, PickObject, '/grasp/pick', yawed_goal(45))
    assert r.success, r.message
    assert len(fakes.arm_goals) == 6                       # up, above, hover, grasp, lift, show
    a = grasping.arm.jaw_axis(fakes.arm_goals[3])
    across = abs(a[0] * np.cos(np.radians(135)) + a[1] * np.sin(np.radians(135))) >= np.cos(np.radians(5))
    assert across == (source is not None)


@pytest.mark.parametrize('source', [None, 'own'])
def test_physics_miss_tries_the_next_candidate(physics_system, source):
    """C6 step 1: a finger gap under miss_gap_m after the lift lets go and picks with the next candidate (off:
    the pick reports ok, as step 0 does); a second miss with tries 2 fails the pick and opens the jaws."""
    grasping, node, fakes = physics_system
    grasping.physics['candidates'] = source
    set_safety(grasping, fakes, 'ok')
    gap_at(grasping, fakes, 5, 0.020)                       # fully closed after the first lift
    gap_at(grasping, fakes, 9, 0.066)                       # the can between the jaws after the second
    r = send(node, PickObject, '/grasp/pick', yawed_goal(45))
    assert r.success, r.message
    if source is None:
        assert len(fakes.arm_goals) == 6
        return
    assert len(fakes.arm_goals) == 10                       # up, above, hover, grasp, lift, above .. lift, show
    a1, a2 = (grasping.arm.jaw_axis(fakes.arm_goals[i]) for i in (3, 7))
    t1, t2 = (grasping.arm.fk(fakes.arm_goals[i], TIPS)[0] for i in (3, 7))
    assert abs(a1[0] * a2[0] + a1[1] * a2[1]) < np.cos(np.radians(5)) or np.hypot(*(t1 - t2)[:2]) >= 0.01
    fakes.arm_goals.clear()
    grasping.physics['tries'] = 2
    gap_at(grasping, fakes, 5, 0.020)
    gap_at(grasping, fakes, 9, 0.020)
    r = send(node, PickObject, '/grasp/pick', yawed_goal(45))
    assert not r.success and r.message.startswith('missed (finger gap 20.0 mm, 2 tries)'), r.message


@pytest.mark.parametrize('on', [False, True])
@pytest.mark.parametrize('gap', [0.020, 0.120])
def test_physics_close_check_rises_and_tries_the_next_candidate(physics_system, on, gap):
    """C6 step 2: with check_after_close a miss (gap under miss_gap_m) or a jam (wider than the candidate's extent
    + jam_m) after the grip opens the jaws, rises to the hover and picks with the next candidate before any lift
    (off: the first lift runs; a jam is not seen)."""
    grasping, node, fakes = physics_system
    grasping.physics.update(candidates='own', check_after_close=on)
    set_safety(grasping, fakes, 'ok')
    gap_at(grasping, fakes, 4 if on else 5, gap)            # after the first grasp descend (off: the lift)
    gap_at(grasping, fakes, 8 if on else 9, 0.066)
    r = send(node, PickObject, '/grasp/pick', yawed_goal(45))
    assert r.success, r.message
    hover = fakes.arm_goals[2]
    if on:
        assert len(fakes.arm_goals) == 10                   # up, above, hover, grasp, rise, above .. lift, show
        assert np.allclose(fakes.arm_goals[4], hover)
    else:
        assert not np.allclose(fakes.arm_goals[4], hover)   # the lift
        assert len(fakes.arm_goals) == (10 if gap < 0.03 else 6)


@pytest.mark.parametrize('force_n', [None, 5.0])
def test_physics_guard_stops_the_descend_on_contact(physics_system, force_n):
    """C6 step 2: with guard the last descend stops once the wrist force changes by more than force_n from its
    mean at the move's start (force_n null: the peak is only reported); off: no guard."""
    grasping, node, fakes = physics_system
    set_safety(grasping, fakes, 'ok')
    pub = node.create_publisher(WrenchStamped, '/arm/wrist_ft', 10)
    stop = threading.Event()

    def publish():
        while not stop.is_set():
            m = WrenchStamped()
            m.wrench.force.z = -15.0 if len(fakes.arm_goals) == 4 else -5.0
            pub.publish(m)
            time.sleep(0.01)
    t = threading.Thread(target=publish, daemon=True)
    t.start()
    try:
        grasping.physics['guard'] = {'force_n': force_n}
        time.sleep(0.3)
        r = send(node, PickObject, '/grasp/pick', yawed_goal(0))
        assert r.success, r.message
        assert '(guard 10.0 N' + (' contact)' if force_n else ')') in r.message, r.message
        assert fakes.cancelled == (1 if force_n else 0)
        fakes.cancelled = 0
        grasping.physics['guard'] = None
        r = send(node, PickObject, '/grasp/pick', yawed_goal(0))
        assert r.success and 'guard' not in r.message and fakes.cancelled == 0, r.message
    finally:
        stop.set()
        t.join()


@pytest.mark.parametrize('tol_m', ['off', None, 0.05])
def test_physics_relook_empty_jaws_try_the_next_candidate(physics_system, tol_m):
    """C6 step 2: with relook the depth between the jaw tips at the show pose is checked; empty jaws (the beach
    far behind them) more than tol_m past the tips let go and pick with the next candidate, at most `tries`
    (tol_m null: measure only; off: no re-look)."""
    grasping, node, fakes = physics_system
    grasping.physics.update(candidates='own', tries=2)
    set_safety(grasping, fakes, 'ok')
    if tol_m != 'off':
        grasping.physics['relook'] = {'tol_m': tol_m}
        grasping.start_relook()
    pub = node.create_publisher(Image, '/camera/depth', 2)
    stop = threading.Event()

    def publish():
        while not stop.is_set():
            m = Image(height=480, width=640, encoding='32FC1', step=640 * 4)
            m.header.stamp = node.get_clock().now().to_msg()
            m.data = np.full((480, 640), 1.5, np.float32).tobytes()
            pub.publish(m)
            time.sleep(0.05)
    t = threading.Thread(target=publish, daemon=True)
    t.start()
    try:
        for n in (5, 6, 10, 11):
            gap_at(grasping, fakes, n, 0.066)                # the gap reads held after every lift and show
        r = send(node, PickObject, '/grasp/pick', yawed_goal(45))
    finally:
        stop.set()
        t.join()
    if tol_m == 0.05:
        assert not r.success and r.message.startswith('relook empty (117.'), r.message
        assert len(fakes.arm_goals) == 13                   # up, 2 x (above .. show), then the recovery up, rest
        return
    assert r.success, r.message
    assert ('(relook 117.' in r.message) == (tol_m is None), r.message
    assert len(fakes.arm_goals) == 6


@pytest.mark.parametrize('on', [False, True])
def test_physics_step0_reports_an_empty_pick_as_missed(physics_system, on):
    """c_all (physics.report_miss): step 0 has no miss check; with it on, a finger gap under miss_gap_m at the
    end of the pick fails the pick and opens the jaws (off: ok, the empty jaws are stored and marked collected)."""
    grasping, node, fakes = physics_system
    grasping.physics['report_miss'] = on
    set_safety(grasping, fakes, 'ok')
    gap_at(grasping, fakes, 5, 0.020)                       # fully closed: nothing between the jaws
    r = send(node, PickObject, '/grasp/pick', yawed_goal(45))
    assert r.success != on, r.message
    assert r.message.startswith('missed (finger gap 20.0 mm)' if on else 'ok (finger gap 20.0 mm)'), r.message
    if on:
        assert not grasping.runner.gripped
    fakes.arm_goals.clear()
    gap_at(grasping, fakes, 5, 0.066)                       # the can between the jaws
    r = send(node, PickObject, '/grasp/pick', yawed_goal(45))
    assert r.success and r.message.startswith('ok (finger gap 66.0 mm)'), r.message


@pytest.mark.parametrize('on', [False, True])
def test_item_without_scene_id_is_placed_as_the_object_its_pick_took(physics_system, on):
    """c_all (object_from_pick): a far_classical candidate has no scene id; its store, put-back and unload use
    the sim object its pick resolved (off: '' -> refused no_sim_object)."""
    grasping, node, fakes = physics_system
    grasping.cfg['object_from_pick'] = on
    set_safety(grasping, fakes, 'ok')
    r = send(node, PickObject, '/grasp/pick', pick_goal())
    assert r.success, r.message
    assert grasping.pick_objects['wm_000'] == 'trash_03'
    grasping.pick_objects['wm_007'] = 'trash_05'            # a candidate picked before: no scene id
    assert grasping.sim_object('wm_007') == ('trash_05' if on else '')
    assert grasping.sim_object('wm_000') == 'trash_03'      # a scene id still wins
    r = send(node, PlaceObject, '/grasp/place',
             PlaceObject.Goal(target=PlaceObject.Goal.COMPARTMENT, item_id='wm_008', bin_id='recyclable'))
    assert not r.success and r.message == 'no_sim_object'   # never picked: nothing to place
