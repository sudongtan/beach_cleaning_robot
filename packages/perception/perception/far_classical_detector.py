"""Depth-only far detector (perception:=far_classical, C3): perception.far_classical on the depth image.

  /camera/depth + /camera/info -> /detections (camera_link frame, class `candidate`, 3D bbox centre + size +
  coarse yaw, score = top height / 0.1 m, no id)

Class-agnostic: the close look (/inspect, C4) decides trash or distractor. Only the newest frame is
processed, at most rate_hz (sim time). No model, no venv. Parameters: repo, rate_hz (0 = config).
"""

import time

import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose

from perception import config
from perception.far_classical import FarClassical, max_extent
from perception.yoloe_detector import OPT_TO_LINK, yaw_quat


def detections(cands, header):
    """FarClassical candidates (optical frame) -> Detection3DArray in camera_link."""
    out = Detection3DArray()
    out.header = header
    out.header.frame_id = 'camera_link'
    for c in cands:
        det = Detection3D()
        det.header = out.header
        p = OPT_TO_LINK @ np.asarray(c['centre'])
        det.bbox.center.position.x, det.bbox.center.position.y, det.bbox.center.position.z = (float(v) for v in p)
        # yaw about "up" from the sand plane's own axis: coarse (the close look measures it)
        (det.bbox.center.orientation.x, det.bbox.center.orientation.y, det.bbox.center.orientation.z,
         det.bbox.center.orientation.w) = yaw_quat(c['yaw'])
        det.bbox.size.x, det.bbox.size.y, det.bbox.size.z = (float(v) for v in c['size'])
        hyp = ObjectHypothesisWithPose()
        hyp.hypothesis.class_id, hyp.hypothesis.score = 'candidate', c['score']
        hyp.pose.pose = det.bbox.center
        det.results.append(hyp)
        out.detections.append(det)
    return out


class FarClassicalDetector(Node):

    def __init__(self, **kwargs):
        super().__init__('perception', **kwargs)
        cfg = config.load(self.declare_parameter('repo', '').value)
        self.cam, self.cfg = cfg['camera'], cfg['perception']['far_classical']
        self.ccfg, self.objects = cfg['perception']['classical'], cfg['objects']
        self.det = None
        self.bridge = CvBridge()
        self.pub = self.create_publisher(Detection3DArray, '/detections', 10)
        self.create_subscription(CameraInfo, '/camera/info', self.on_info, 1)
        self.create_subscription(Image, '/camera/depth', self.on_depth, 1)
        rate = self.declare_parameter('rate_hz', 0.0).value or self.cfg['rate_hz']   # 0 = config
        self.period, self.next_t = 1.0 / rate, 0.0
        self.ms = []
        self.create_timer(30.0, self.report)

    def on_info(self, msg):
        if self.det is None:
            c, cc = self.cfg, self.ccfg
            self.det = FarClassical((msg.k[0], msg.k[4], msg.k[2], msg.k[5]), self.cam['depth_min_m'],
                                    self.cam['depth_max_m'], c['min_height_m'], cc['ransac_iterations'],
                                    cc['ransac_tol_m'], max_extent(self.objects), c['min_px'], c['jump_m'],
                                    c['max_range_m'], c['box3d'])

    def on_depth(self, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.det is None or t < self.next_t:
            return
        self.next_t = t + self.period
        d = self.bridge.imgmsg_to_cv2(msg).astype(np.float32)
        t0 = time.perf_counter()
        cands = [c for c in self.det(d) if c['score'] >= self.cfg['min_score']]
        self.ms.append((time.perf_counter() - t0) * 1000)
        self.pub.publish(detections(cands, msg.header))

    def report(self):
        if self.ms:
            self.get_logger().info(f'far_classical: {len(self.ms)} frames, median {np.median(self.ms):.0f} ms, '
                                   f'p95 {np.percentile(self.ms, 95):.0f} ms')
            self.ms = []


def main():
    rclpy.init()
    node = FarClassicalDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
