"""Camera detector (perception:=yoloe | classical, B6): YOLOE-26 prompted with text, depth for 3D.

  /camera/rgb + /camera/depth + /camera/info -> /detections (camera_link frame, like the ground-truth
  detector: class trash / distractor / bin_recyclable / bin_residual, 3D bbox centre + size + yaw,
  score = confidence, no id)

The prompts are baked into an OpenVINO export (perception/tools/export_yoloe.py); each output class is a
prompt phrase, mapped to a /detections class by config/perception.yaml `yoloe.prompts`. Only the newest
frame is processed, at most rate_hz (sim time). 3D (perception.depth_geometry):
  yoloe:     the depth pixels under the segmentation mask
  classical: the sand plane around the box (RANSAC) and the blob above it (no mask)
"Up" for the yaw / height is the body's z axis in the optical frame (/tf_static: the camera is fixed
to the body). Runs in the perception venv (~/venvs/beach_perception, `ultralytics`, `openvino`; launch
prefix BEACH_PERCEPTION_PYTHON). Parameters: repo, mode (yoloe | classical).
"""

import math
import time
from pathlib import Path

import numpy as np
import rclpy
import yaml
from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformException
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose

from perception.depth_geometry import from_box_classical, from_mask, quaternion_matrix

LATCHED = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
# optical (x right, y down, z forward) -> camera_link (x forward, y left, z up), REP 103
OPT_TO_LINK = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)


def yaw_quat(yaw):
    return 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)


class YoloeDetector(Node):

    def __init__(self, **kwargs):
        super().__init__('perception', **kwargs)
        repo = Path(self.declare_parameter('repo', '').value)
        self.mode = self.declare_parameter('mode', 'yoloe').value
        pcfg = yaml.safe_load(open(repo / 'config' / 'perception.yaml'))['perception']
        cam = yaml.safe_load(open(repo / 'config' / 'sensors.yaml'))['camera']
        self.cfg, self.ccfg = pcfg['yoloe'], pcfg['classical']
        self.near, self.far = cam['depth_min_m'], cam['depth_max_m']
        self.classes = list(self.cfg['prompts'].values())          # model class index -> /detections class
        stem = Path(self.cfg['model']).stem
        path = repo / self.cfg['export_dir'] / f'{stem}_openvino_model'
        from ultralytics import YOLO                                 # the venv's ultralytics
        self.model = YOLO(str(path), task='segment')
        self.bridge = CvBridge()
        self.tf_buffer = Buffer()
        self.create_subscription(TFMessage, '/tf_static', self.on_tf_static, LATCHED)
        self.K = None
        self.create_subscription(CameraInfo, '/camera/info', self.on_info, 1)
        self.pub = self.create_publisher(Detection3DArray, '/detections', 10)
        sync = ApproximateTimeSynchronizer([Subscriber(self, Image, '/camera/rgb'),
                                            Subscriber(self, Image, '/camera/depth')], 2, 0.05)
        sync.registerCallback(self.on_frame)
        self.period, self.next_t = 1.0 / self.cfg['rate_hz'], 0.0
        self.ms = []
        self.create_timer(30.0, self.report)

    def on_tf_static(self, msg):
        for tf in msg.transforms:
            self.tf_buffer.set_transform_static(tf, 'tf_static')

    def on_info(self, msg):
        self.K = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])
        self.optical = msg.header.frame_id or 'camera_optical_frame'

    def up_optical(self):
        """The body's z axis in the optical frame (level body assumed between the static mount and here)."""
        tf = self.tf_buffer.lookup_transform(self.optical, 'base_link', Time()).transform
        q = tf.rotation
        return quaternion_matrix(q.x, q.y, q.z, q.w) @ np.array([0.0, 0.0, 1.0])

    def on_frame(self, rgb, depth):
        t = rgb.header.stamp.sec + rgb.header.stamp.nanosec * 1e-9
        if self.K is None or t < self.next_t:
            return
        self.next_t = t + self.period
        try:
            up = self.up_optical()
        except TransformException:
            return
        img = self.bridge.imgmsg_to_cv2(rgb, 'bgr8')
        d = self.bridge.imgmsg_to_cv2(depth).astype(float)
        t0 = time.perf_counter()
        r = self.model.predict(img, imgsz=self.cfg['imgsz'], conf=self.cfg['min_confidence'],
                               retina_masks=True, verbose=False)[0]
        self.ms.append((time.perf_counter() - t0) * 1000)
        out = Detection3DArray()
        out.header.stamp, out.header.frame_id = rgb.header.stamp, 'camera_link'
        masks = r.masks.data.cpu().numpy() > 0.5 if r.masks is not None else None
        for k, (cls, score, box) in enumerate(zip(r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                                  r.boxes.xyxy.cpu().numpy())):
            if self.mode == 'classical' or masks is None:
                c = self.ccfg
                geo = from_box_classical(box, d, self.K, self.near, self.far, up, c['ring_px'], c['min_height_m'],
                                         self.cfg['min_depth_points'], c['ransac_iterations'], c['ransac_tol_m'])
            else:
                geo = from_mask(masks[k], d, self.K, self.near, self.far, up, self.cfg['mask_erode_px'],
                                self.cfg['min_depth_points'])
            if geo is None:
                continue
            centre, size, yaw = geo
            p = OPT_TO_LINK @ centre
            det = Detection3D()
            det.header = out.header
            det.bbox.center.position.x, det.bbox.center.position.y, det.bbox.center.position.z = (float(v) for v in p)
            # yaw measured about "up" from an arbitrary in-plane axis: coarse (B8 refines it close up)
            q = yaw_quat(yaw)
            (det.bbox.center.orientation.x, det.bbox.center.orientation.y, det.bbox.center.orientation.z,
             det.bbox.center.orientation.w) = q
            det.bbox.size.x, det.bbox.size.y, det.bbox.size.z = (float(v) for v in size)
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id, hyp.hypothesis.score = self.classes[int(cls)], float(score)
            hyp.pose.pose = det.bbox.center
            det.results.append(hyp)
            out.detections.append(det)
        self.pub.publish(out)

    def report(self):
        if self.ms:
            self.get_logger().info(f'{self.mode}: {len(self.ms)} frames, inference median '
                                   f'{np.median(self.ms):.0f} ms, p95 {np.percentile(self.ms, 95):.0f} ms')
            self.ms = []


def main():
    rclpy.init()
    node = YoloeDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
