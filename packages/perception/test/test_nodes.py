"""Detector and classifier nodes against fake ground truth and fake TFs (own ROS domain).
Needs a sourced ROS environment with beach_interfaces built (skipped otherwise)."""

import os
import time
from pathlib import Path

import numpy as np
import pytest

rclpy = pytest.importorskip('rclpy')
pytest.importorskip('beach_interfaces')
os.environ.setdefault('ROS_DOMAIN_ID', '63')
os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'

from geometry_msgs.msg import TransformStamped  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from tf2_ros import StaticTransformBroadcaster  # noqa: E402
from sensor_msgs.msg import Image  # noqa: E402
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose  # noqa: E402

from beach_interfaces.srv import ClassifyItem  # noqa: E402
from perception.ground_truth_classifier import GroundTruthClassifier  # noqa: E402
from perception.ground_truth_detector import GroundTruthDetector  # noqa: E402
from perception import config as perception_config  # noqa: E402
from perception.material_classifier import MaterialClassifier  # noqa: E402
from perception.material_logic import NearestCentroids, color_features  # noqa: E402

REPO = str(Path(__file__).resolve().parents[3])


def gt(objs):
    arr = Detection3DArray()
    arr.header.frame_id = 'map'
    for oid, cls, (x, y, z) in objs:
        d = Detection3D()
        d.id = oid
        d.bbox.center.position.x, d.bbox.center.position.y, d.bbox.center.position.z = x, y, z
        d.bbox.center.orientation.w = 1.0
        h = ObjectHypothesisWithPose()
        h.hypothesis.class_id = cls
        d.results.append(h)
        arr.detections.append(d)
    return arr


def static_tf(node, child, xyz, parent='base_link'):
    tf = TransformStamped()
    tf.header.frame_id, tf.child_frame_id = parent, child
    tf.header.stamp = node.get_clock().now().to_msg()
    tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = xyz
    tf.transform.rotation.w = 1.0
    return tf


def true_pose(xyz=(0.0, 0.0, 0.0)):
    """/sim/ground_truth/pose: the true base_link in the map (stamp 0, like the objects)."""
    o = Odometry()
    o.header.frame_id, o.child_frame_id = 'map', 'base_link'
    o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = xyz
    o.pose.pose.orientation.w = 1.0
    return o


@pytest.fixture
def ros():
    rclpy.init()
    yield
    rclpy.try_shutdown()


def spin_until(ex, cond, seconds=3.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end and not cond():
        ex.spin_once(timeout_sec=0.05)
    return cond()


def test_detector_reports_only_what_the_camera_sees(ros):
    det = GroundTruthDetector(parameter_overrides=[Parameter('repo', value=REPO)])
    fake = rclpy.create_node('fake')
    # the robot's own TF (base_link -> camera_link) and a WRONG localization estimate (map -> base_link
    # 2 m off): B4, the detector must place objects relative to the true pose (/sim/ground_truth/pose)
    StaticTransformBroadcaster(fake).sendTransform([static_tf(fake, 'camera_link', (1.0, 0.0, 0.5)),
                                                    static_tf(fake, 'base_link', (2.0, -2.0, 0.0), parent='map')])
    pose_pub = fake.create_publisher(Odometry, '/sim/ground_truth/pose', 10)
    pub = fake.create_publisher(Detection3DArray, '/sim/ground_truth/objects', 10)
    got = []
    fake.create_subscription(Detection3DArray, '/detections', got.append, 10)
    ex = SingleThreadedExecutor()
    ex.add_node(det)
    ex.add_node(fake)
    objs = gt([('trash_00', 'pet', (4.0, 0.0, 0.0)),        # 3 m ahead, below the camera: seen
               ('distractor_00', 'shell', (3.0, 0.6, 0.0)),  # ahead, to the left: seen
               ('trash_01', 'metal', (-2.0, 0.0, 0.0)),      # behind: not seen
               ('trash_02', 'glass', (20.0, 0.0, 0.0)),      # beyond depth_max: not seen
               ('trash_03', 'residual', (2.0, 5.0, 0.0))])   # far outside the horizontal FOV
    assert spin_until(ex, lambda: (pose_pub.publish(true_pose()), pub.publish(objs),
                                   bool(got) and got[-1].detections)[2])
    last = got[-1]
    assert last.header.frame_id == 'camera_link'
    found = {d.id: d for d in last.detections}
    assert set(found) == {'trash_00', 'distractor_00'}
    assert found['trash_00'].results[0].hypothesis.class_id == 'trash'
    assert found['distractor_00'].results[0].hypothesis.class_id == 'distractor'
    p = found['trash_00'].bbox.center.position
    assert (p.x, p.y, p.z) == pytest.approx((3.0, 0.0, -0.5))       # relative to the camera


def test_classifier_uses_the_object_at_the_gripper(ros):
    cls = GroundTruthClassifier(parameter_overrides=[Parameter('repo', value=REPO)])
    fake = rclpy.create_node('fake')
    StaticTransformBroadcaster(fake).sendTransform([static_tf(fake, 'arm_ee_gripper_link', (1.0, 1.0, 0.3)),
                                                    static_tf(fake, 'base_link', (5.0, 0.0, 0.0), parent='map')])
    pose_pub = fake.create_publisher(Odometry, '/sim/ground_truth/pose', 10)
    pub = fake.create_publisher(Detection3DArray, '/sim/ground_truth/objects', 10)
    client = fake.create_client(ClassifyItem, '/classify')
    ex = SingleThreadedExecutor()
    ex.add_node(cls)
    ex.add_node(fake)
    assert client.wait_for_service(timeout_sec=3.0)

    def classify(objs):
        want = [d.id for d in objs.detections]

        def delivered():
            pose_pub.publish(true_pose())
            pub.publish(objs)
            return cls.objects is not None and [d.id for d in cls.objects.detections] == want
        assert spin_until(ex, delivered)
        fut = client.call_async(ClassifyItem.Request())
        assert spin_until(ex, fut.done)
        return fut.result()

    r = classify(gt([('trash_05', 'pet', (1.0, 1.0, 0.22)), ('trash_06', 'glass', (1.5, 1.0, 0.0))]))
    assert (r.material, r.recyclable, r.bin_id, r.confidence) == ('pet', True, 'recyclable', 1.0)
    r = classify(gt([('trash_06', 'glass', (1.5, 1.0, 0.0))]))           # nothing within the radius
    assert (r.bin_id, r.confidence) == ('residual', 0.0)
    r = classify(gt([('distractor_02', 'shell', (1.0, 1.05, 0.25))]))
    assert (r.material, r.bin_id) == ('distractor', '')


def rgb_image(rgb):
    msg = Image(width=8, height=8, encoding='rgb8', step=24)
    msg.data = bytes(rgb) * 64
    return msg


def test_own_material_classifier_sorts_the_camera_image(ros, tmp_path, monkeypatch):
    colours = {'pet': (40, 90, 230), 'metal': (230, 40, 40), 'glass': (40, 230, 60), 'residual': (90, 80, 70)}
    X, y = [], []
    for m, c in colours.items():
        for shift in (-8, 0, 8):
            X.append(color_features(np.full((8, 8, 3), np.clip(np.array(c) + shift, 0, 255), np.uint8)))
            y.append(m)
    path = tmp_path / 'own.npz'
    NearestCentroids.fit(X, y, sorted(colours)).save(path)
    real_load = perception_config.load

    def load(repo):
        cfg = real_load(repo)
        cfg['perception']['material_classifier']['own']['model'] = str(path)
        return cfg
    monkeypatch.setattr(perception_config, 'load', load)
    cls = MaterialClassifier(parameter_overrides=[Parameter('repo', value=REPO), Parameter('mode', value='own')])
    fake = rclpy.create_node('fake')
    client = fake.create_client(ClassifyItem, '/classify')
    ex = SingleThreadedExecutor()
    ex.add_node(cls)
    ex.add_node(fake)
    assert client.wait_for_service(timeout_sec=3.0)

    def classify(image):
        fut = client.call_async(ClassifyItem.Request(image=image))
        assert spin_until(ex, fut.done)
        return fut.result()

    r = classify(rgb_image(colours['metal']))
    assert (r.material, r.recyclable, r.bin_id) == ('metal', True, 'recyclable') and r.confidence > 0.6
    r = classify(rgb_image(colours['residual']))
    assert (r.material, r.recyclable, r.bin_id) == ('residual', False, 'residual')
    r = classify(Image())                                                  # no camera image yet
    assert (r.material, r.bin_id, r.confidence) == ('', 'residual', 0.0)
