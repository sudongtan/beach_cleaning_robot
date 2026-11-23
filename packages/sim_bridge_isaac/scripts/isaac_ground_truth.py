#!/usr/bin/env python3
"""Ground truth for Isaac: Gazebo's ground_truth.py node, fed from the Isaac app's ROS topics.

Same outputs as sim_bridge_gazebo (notes/architecture.md): /sim/ground_truth/objects (map frame),
/people (base_link frame, relative to the robot's true pose), /sim/ground_truth/people (map frame).
The code that makes them is Gazebo's: this node loads sim_bridge_gazebo's ground_truth.py (with stub
gz modules, which only its constructor uses), subclasses GroundTruth, and replaces the two gz
subscriptions with ROS ones:
  /sim/ground_truth/pose   nav_msgs/Odometry (the Isaac app)  -> GroundTruth.on_robot
  /sim/isaac/item_poses    tf2_msgs/TFMessage, one transform per object, child_frame_id = object id,
                           stamped with the sim time (the Isaac app) -> GroundTruth.on_poses
Like Gazebo's, it doesn't use the 1 kHz /clock: stamps come from the messages.

Arguments: --gazebo-ground-truth PATH  sim_bridge_gazebo's ground_truth.py (default: its install path;
           a plain argument, read before the node exists: the module defines the node class)
Parameters (Gazebo's, plus): robot_pose_topic, item_poses_topic (str)  bridge.yaml ground_truth.*
"""

import importlib.util
import os
import sys
import types
from types import SimpleNamespace

import rclpy
import rclpy.utilities
from nav_msgs.msg import Odometry
from rclpy.node import Node
from tf2_msgs.msg import TFMessage

GZ_MODULES = ('gz', 'gz.msgs10', 'gz.msgs10.odometry_pb2', 'gz.msgs10.pose_v_pb2', 'gz.transport13')


def gazebo_ground_truth_path():
    from ament_index_python.packages import get_package_prefix
    return os.path.join(get_package_prefix('sim_bridge_gazebo'), 'lib', 'sim_bridge_gazebo', 'ground_truth.py')


def load_gazebo_module(path):
    """Import Gazebo's ground_truth.py without gz: stub modules for its gz imports (never called here)."""
    for name in GZ_MODULES:
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.Odometry = m.Pose_V = m.Node = type('GzStub', (), {})
            sys.modules[name] = m
    spec = importlib.util.spec_from_file_location('gazebo_ground_truth', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def as_gz_poses(msg):
    """TFMessage -> the fields of a gz Pose_V that GroundTruth.on_poses reads (header.stamp.sec/nsec,
    pose[].name / position / orientation)."""
    if not msg.transforms:
        return None
    st = msg.transforms[0].header.stamp
    poses = [SimpleNamespace(name=t.child_frame_id, position=t.transform.translation,
                             orientation=t.transform.rotation) for t in msg.transforms]
    return SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=st.sec, nsec=st.nanosec)), pose=poses)


def make_node_class(gt):
    class IsaacGroundTruth(gt.GroundTruth):
        def __init__(self, path):
            Node.__init__(self, 'ground_truth')          # Gazebo's node name
            self.gazebo_module_path = path
            import yaml
            with open(self.declare_parameter('manifest', '').value) as f:
                m = yaml.safe_load(f)
            # --- as GroundTruth.__init__ (sim_bridge_gazebo), without the gz subscriptions
            self.objects = {o['id']: o for o in m['objects']}
            self.person = m['person']
            if self.person:
                tl = self.person['timeline']
                self.times = [s[0] for s in tl]
                self.period = self.times[-1]
            self.obj_period = 1.0 / self.declare_parameter('objects_rate_hz', 10.0).value
            self.people_period = 1.0 / self.declare_parameter('people_rate_hz', 20.0).value
            self.next_obj = self.next_people = 0.0
            self.pub_obj = self.create_publisher(gt.Detection3DArray, '/sim/ground_truth/objects', 10)
            self.pub_people = self.create_publisher(gt.Detection3DArray, '/people', 10)
            self.pub_people_map = self.create_publisher(gt.Detection3DArray, '/sim/ground_truth/people', 10)
            self.robot = None
            # --- Isaac: ROS subscriptions in place of gz
            self.create_subscription(
                Odometry, self.declare_parameter('robot_pose_topic', '/sim/ground_truth/pose').value,
                lambda msg: self.on_robot(msg.pose), 10)
            self.create_subscription(
                TFMessage, self.declare_parameter('item_poses_topic', '/sim/isaac/item_poses').value,
                self.on_item_poses, 10)

        def on_item_poses(self, msg):
            p = as_gz_poses(msg)
            if p is not None:
                self.on_poses(p)
    return IsaacGroundTruth


def main():
    rclpy.init()
    args = rclpy.utilities.remove_ros_args(sys.argv)
    path = args[args.index('--gazebo-ground-truth') + 1] if '--gazebo-ground-truth' in args else None
    path = path or gazebo_ground_truth_path()
    node = make_node_class(load_gazebo_module(path))(path)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
