"""Ground-truth close look (inspect:=ground_truth, C4 interface).

  /inspect (beach_interfaces/InspectItem): rough pose of a candidate (odom or map) ->
      object_class trash | distractor | none, its pose (same frame) and size

The answer is the true object nearest the rough pose within search_radius_m (the close look's
search cylinder, notes/logs/C3-C4.md), class trash / distractor by material (as the ground-truth
detector), confidence 1.0. Its pose is the true pose relative to the robot's true pose, put into
the request's frame with the robot's estimated pose there (TF frame <- base_link), so localization
errors show up like with a real close look (perception.true_pose, as ground_truth_detector).
"""

import math

import numpy as np
import rclpy
from beach_interfaces.srv import InspectItem
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection3DArray

from perception import config
from perception.logic import inspect_truth
from perception.true_pose import pose_matrix, transform_matrix, TruePose

class GroundTruthInspector(Node):

    def __init__(self, **kwargs):
        super().__init__('inspector', **kwargs)
        cfg = config.load(self.declare_parameter('repo', '').value)
        self.radius = cfg['perception']['inspect']['search_radius_m']
        self.materials = cfg['materials']
        self.base_frame = 'base_link'
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.truth = TruePose(self, self.tf_buffer)
        self.objects = []
        cb = ReentrantCallbackGroup()
        self.create_subscription(Detection3DArray, '/sim/ground_truth/objects', self.on_objects, 10,
                                 callback_group=cb)
        self.create_service(InspectItem, '/inspect', self.on_inspect, callback_group=cb)

    def on_objects(self, msg):
        self.objects = [(d.id, d.results[0].hypothesis.class_id,
                         pose_matrix(d.bbox.center.position, d.bbox.center.orientation),
                         (d.bbox.size.x, d.bbox.size.y, d.bbox.size.z)) for d in msg.detections if d.results]

    def on_inspect(self, req, res):
        frame = req.pose.header.frame_id or 'map'
        res.pose.header.frame_id = frame
        res.pose.header.stamp = self.get_clock().now().to_msg()
        try:
            T_frame_base = transform_matrix(self.tf_buffer.lookup_transform(frame, self.base_frame, Time()).transform)
            T_map_base = self.truth.map_from(self.base_frame)
        except TransformException as e:
            res.object_class, res.message = 'error', f'no robot pose: {e}'
            return res
        p = req.pose.pose.position
        cls, pose, size, sid = inspect_truth(self.objects, T_frame_base @ np.linalg.inv(T_map_base), (p.x, p.y),
                                             self.radius, self.materials)
        res.object_class = cls
        if pose is None:
            res.pose.pose = req.pose.pose
            res.message = f'nothing within {self.radius} m'
            return res
        x, y, z, yaw = pose
        res.pose.pose.position.x, res.pose.pose.position.y, res.pose.pose.position.z = x, y, z
        res.pose.pose.orientation.z, res.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        res.size.x, res.size.y, res.size.z = (float(v) for v in size)
        res.confidence, res.message = 1.0, sid
        return res


def main():
    rclpy.init()
    node = GroundTruthInspector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
