"""Task node smoke test against fakes (own ROS domain): it plans the search for scene 3, sends
the first waypoints to a fake /nav/goal server only while safety is ok, and writes the event
log. Needs a sourced ROS environment (skipped otherwise)."""

import dataclasses
import json
import os
import threading
import time
from pathlib import Path

import pytest

rclpy = pytest.importorskip('rclpy')
pytest.importorskip('nav2_msgs')
pytest.importorskip('beach_interfaces')
os.environ.setdefault('ROS_DOMAIN_ID', '66')
os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'

from beach_interfaces.action import PickObject, PlaceObject  # noqa: E402
from beach_interfaces.msg import WorldModel  # noqa: E402
from beach_interfaces.srv import ClassifyItem, UpdateItem  # noqa: E402
from nav2_msgs.action import NavigateToPose  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.action import ActionServer  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile  # noqa: E402
from std_msgs.msg import String  # noqa: E402

from task.node import TaskNode  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def test_task_node_searches_and_logs():
    rclpy.init()
    run_id = 'test_task_node'
    log = REPO / 'results' / 'runs' / f'{run_id}.jsonl'
    log.unlink(missing_ok=True)
    try:
        task = TaskNode(parameter_overrides=[Parameter('repo', value=str(REPO)), Parameter('seed', value=3),
                                             Parameter('run_id', value=run_id)])
        fake = rclpy.create_node('fakes')
        goals = []

        def execute(gh):
            goals.append((gh.request.pose.pose.position.x, gh.request.pose.pose.position.y))
            time.sleep(0.2)
            gh.succeed()
            return NavigateToPose.Result()
        ActionServer(fake, NavigateToPose, '/nav/goal', execute)
        # the node starts only once all its servers exist
        ActionServer(fake, PickObject, '/grasp/pick', lambda gh: PickObject.Result())
        ActionServer(fake, PlaceObject, '/grasp/place', lambda gh: PlaceObject.Result())
        fake.create_service(ClassifyItem, '/classify', lambda req, res: res)
        fake.create_service(UpdateItem, '/world_model/update_item', lambda req, res: res)
        odom_pub = fake.create_publisher(Odometry, '/odom/global', 10)
        wm_pub = fake.create_publisher(WorldModel, '/world_model', 10)
        safety_pub = fake.create_publisher(String, '/safety/state', LATCHED)
        states = []
        fake.create_subscription(String, '/task/state', lambda m: states.append(m.data), LATCHED)
        ex = MultiThreadedExecutor()
        ex.add_node(task)
        ex.add_node(fake)
        threading.Thread(target=ex.spin, daemon=True).start()

        def feed(seconds):
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                o = Odometry()
                o.pose.pose.position.x, o.pose.pose.position.y = 4.0, 13.946
                o.pose.pose.orientation.w = 1.0
                odom_pub.publish(o)
                wm_pub.publish(WorldModel())
                time.sleep(0.05)

        safety_pub.publish(String(data='stop'))
        feed(1.5)
        assert goals == []                                      # nothing starts while not ok
        safety_pub.publish(String(data='ok'))
        feed(2.5)
        assert len(goals) >= 2 and states and states[-1] == 'SEARCH'
        wp = task.task.waypoints
        assert goals[0] == pytest.approx(wp[0], abs=1e-6) and goals[1] == pytest.approx(wp[1], abs=1e-6)
        ex.shutdown()
        task.log_file.close()
        records = [json.loads(line) for line in log.read_text().splitlines()]
        assert records[0]['event'] == 'run_start' and records[0]['seed'] == 3
    finally:
        log.unlink(missing_ok=True)
        rclpy.try_shutdown()


def test_bin_rim_from_the_ground_under_the_bin():
    """B1: a bin on flat sand 0.20 m above map z 0 has its rim at 0.70; `fixed` (baseline A3) keeps 0.50."""
    import copy

    import yaml

    from task.node import bin_rims
    scene = copy.deepcopy(next(s for s in yaml.safe_load(open(REPO / 'bench' / 'scenes.yaml'))['scenes']
                               if s['seed'] == 3))
    t = scene['terrain']
    y = scene['bins'][0]['pose'][1]
    # the whole bin footprint in the flat wet zone, no roughness or dunes
    t.update(waterline_y=y - 1.0, wet_zone_width=2.0, wet_zone_height=0.20, roughness=[], dunes=[],
             z_min=-1.0, z_max=5.0)
    objects = yaml.safe_load(open(REPO / 'sim' / 'common' / 'objects.yaml'))
    fsm = yaml.safe_load(open(REPO / 'config' / 'task.yaml'))['task']['fsm']
    assert fsm['bin_rim'] == 'terrain'
    b = scene['bins'][0]
    x, by, rim, yaw = bin_rims(REPO, scene, objects, fsm)[b['bin_id']]
    assert (x, by, yaw) == tuple(b['pose'])
    assert rim == pytest.approx(0.70, abs=1e-6)
    assert bin_rims(REPO, scene, objects, dict(fsm, bin_rim='fixed'))[b['bin_id']][2] == pytest.approx(0.50)
    with pytest.raises(ValueError):
        bin_rims(REPO, scene, objects, dict(fsm, bin_rim='flat'))


def test_detection_matched_to_world_model_item():
    """Close range (B4): a detection belongs to the item with its scene id, else to the nearest SEEN item
    of its class within the radius."""
    from task.fsm import ItemView
    from task.node import match_item
    items = {'wm_000': ItemView('wm_000', 'trash', 1.0, 1.0, 0.0),
             'wm_001': ItemView('wm_001', 'trash', 1.2, 1.0, 0.0),
             'wm_002': ItemView('wm_002', 'distractor', 1.05, 1.0, 0.0),
             'wm_003': ItemView('wm_003', 'trash', 1.04, 1.0, 0.0, status=1)}     # collected
    assert match_item(items, {'wm_001': 'trash_07'}, 'trash', 1.0, 1.0, 'trash_07', 0.3) == 'wm_001'
    assert match_item(items, {}, 'trash', 1.03, 1.0, '', 0.3) == 'wm_000'
    assert match_item(items, {}, 'distractor', 1.0, 1.0, '', 0.3) == 'wm_002'
    assert match_item(items, {}, 'trash', 3.0, 3.0, '', 0.3) is None
    cand = {'wm_009': dataclasses.replace(items['wm_000'], id='wm_009', object_class='candidate')}
    assert match_item(cand, {}, 'trash', 1.03, 1.0, '', 0.3) == 'wm_009'           # C3/C4: candidate matches any
    assert match_item(cand, {}, 'distractor', 1.03, 1.0, '', 0.3) == 'wm_009'


@pytest.mark.parametrize('depth', [1, 100])
def test_tf_static_from_two_latched_publishers(monkeypatch, depth):
    """C1 (H1): with ground-truth localization two nodes latch /tf_static (map -> odom and
    robot_state_publisher's mount). Depth 1 (off) keeps only one of them, so the camera mount
    can be lost; task.yaml tf_static_depth 100 keeps both."""
    import yaml

    from geometry_msgs.msg import TransformStamped
    from tf2_msgs.msg import TFMessage

    import task.node as task_node
    load = yaml.safe_load

    def with_depth(f):
        d = load(f)
        if isinstance(d, dict) and 'task' in d:
            d['task']['fsm']['tf_static_depth'] = depth
        return d
    monkeypatch.setattr(task_node.yaml, 'safe_load', with_depth)
    rclpy.init()
    try:
        task = TaskNode(parameter_overrides=[Parameter('repo', value=str(REPO)), Parameter('seed', value=3),
                                             Parameter('run_id', value=f'test_tf_static_{depth}')])
        static = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        pubs = []
        for parent, child in (('map', 'odom'), ('base_link', 'camera_link')):
            node = rclpy.create_node(f'static_{child}')
            tf = TransformStamped()
            tf.header.frame_id, tf.child_frame_id = parent, child
            tf.transform.rotation.w = 1.0
            pub = node.create_publisher(TFMessage, '/tf_static', static)
            pub.publish(TFMessage(transforms=[tf]))
            pubs.append(node)
        # both latched samples reach the reader's history before the task node runs a callback
        time.sleep(1.5)
        ex = MultiThreadedExecutor()
        ex.add_node(task)
        end = time.time() + 2.0
        while time.time() < end:
            ex.spin_once(timeout_sec=0.1)
        frames = set(task.tf_buffer.all_frames_as_string().split())
        have = {f for f in ('odom', 'camera_link') if f'Frame {f}' in task.tf_buffer.all_frames_as_string()}
        if depth == 1:
            assert len(have) == 1, frames
        else:
            assert have == {'odom', 'camera_link'}, frames
    finally:
        rclpy.shutdown()
        (REPO / 'results' / 'runs' / f'test_tf_static_{depth}.jsonl').unlink(missing_ok=True)


@pytest.mark.parametrize('on', [False, True])
@pytest.mark.parametrize('localization', ['planar', 'ground_truth'])
def test_map_bin_goal_z_under_a_planar_map_pose(monkeypatch, on, localization):
    """C1 (H13): a bin goal in `map` carries the scene's rim over the true ground. Under a planar
    localization (z, roll, pitch exactly 0) base_link sits at map z 0, so the rim must come down by
    the base's true height (terrain + planar_base_height_m) to be right in base_link; with the
    switch off (or ground-truth localization) the goal keeps the scene's rim."""
    import sys

    import yaml

    import task.node as task_node
    load = yaml.safe_load

    def with_switch(f):
        d = load(f)
        if isinstance(d, dict) and 'task' in d:
            d['task']['fsm']['map_goal_planar_z'] = on
        return d
    monkeypatch.setattr(task_node.yaml, 'safe_load', with_switch)
    sent = []
    monkeypatch.setattr(task_node, 'ActionHandle', lambda client, goal, convert, feedback=None: sent.append(goal))
    rclpy.init()
    try:
        task = TaskNode(parameter_overrides=[Parameter('repo', value=str(REPO)), Parameter('seed', value=3),
                                             Parameter('run_id', value='test_map_goal_z')])
        bin_id, (bx, by, rim, byaw) = next(iter(task.task.bins.items()))
        x, y = bx - 0.9, by
        base_z = 0.0 if localization == 'planar' else 0.33   # ground truth: the trunk's real height
        msg = Odometry()
        msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z = x, y, base_z
        msg.pose.pose.orientation.w = 1.0
        task.on_odom(msg)
        task.place('bin', 'it', bin_id, (bx, by, rim, byaw), frame='map')
        task.place('bin', 'it', bin_id, (bx, by, rim, byaw), frame='odom')
        z_map, z_odom = (g.pose.pose.position.z for g in sent)
        sys.path.insert(0, str(REPO / 'sim' / 'common'))
        from terrain import height_at
        true_base = float(height_at(task.terrain, x, y)) + task.planar_base_height
        assert z_odom == pytest.approx(rim)                 # odom goals are consistent already
        if on and localization == 'planar':
            assert z_map == pytest.approx(rim - true_base)  # = the rim's height over the base
            assert 0.1 < z_map < 0.5
        else:
            assert z_map == pytest.approx(rim)
    finally:
        rclpy.shutdown()
        (REPO / 'results' / 'runs' / 'test_map_goal_z.jsonl').unlink(missing_ok=True)


@pytest.mark.parametrize('profile', ['', 'c_all'])
def test_row_profile_reaches_the_task(monkeypatch, profile):
    """c_all: PROFILE=c_all (BEACH_PROFILE) sets the escape trail in odom; without a profile it is task.yaml's map."""
    monkeypatch.setenv('BEACH_PROFILE', profile)
    rclpy.init()
    try:
        task = TaskNode(parameter_overrides=[Parameter('repo', value=str(REPO)), Parameter('seed', value=3),
                                             Parameter('run_id', value='test_row_profile')])
        assert task.task.cfg['escape']['trail_frame'] == ('odom' if profile else 'map')
        task.destroy_node()
    finally:
        rclpy.shutdown()
        (REPO / 'results' / 'runs' / 'test_row_profile.jsonl').unlink(missing_ok=True)
