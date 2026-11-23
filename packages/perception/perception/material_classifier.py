"""Camera material classifier (classifier:=clip | own, C4): serves /classify.

Crops the close-up image of the held item (config/perception.yaml material_classifier.crop), gets
one probability per material from CLIP text prompts (clip, OpenCLIP in the perception venv) or from
colour features with a nearest-centroid classifier (own, trained by training/material_eval.py),
and sorts the best one with config/sorting_rules.yaml: below the confidence threshold it goes to
residual. Parameters: repo, mode (clip | own).
"""

import time

from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.node import Node

from beach_interfaces.srv import ClassifyItem
from perception import config
from perception.logic import sort
from perception.material_backends import ClipBackend, OwnBackend
from perception.material_logic import best, crop


class MaterialClassifier(Node):

    def __init__(self, **kwargs):
        super().__init__('classifier', **kwargs)
        repo = self.declare_parameter('repo', '').value
        self.mode = self.declare_parameter('mode', 'clip').value
        cfg = config.load(repo)
        self.cfg = cfg['perception']['material_classifier']
        self.sorting, self.materials = cfg['sorting'], cfg['materials']
        self.classes = sorted(self.materials)
        self.backend = (ClipBackend(self.cfg['clip'], self.classes) if self.mode == 'clip'
                        else OwnBackend(self.cfg['own'], self.classes, repo))
        self.bridge = CvBridge()
        self.create_service(ClassifyItem, '/classify', self.on_classify)

    def on_classify(self, request, response):
        material, confidence = '', 0.0
        if request.image.width and request.image.height:
            t0 = time.perf_counter()
            rgb = np.asarray(self.bridge.imgmsg_to_cv2(request.image, 'rgb8'))
            material, confidence = best(self.backend.probs(crop(rgb, self.cfg['crop'])), self.classes)
            self.get_logger().info(f'classify: {material} {confidence:.2f} in {(time.perf_counter() - t0) * 1e3:.0f} ms')
        else:
            self.get_logger().warn('classify: no image yet')
        response.material, response.recyclable, response.bin_id = sort(material, confidence, self.sorting, self.materials)
        response.confidence = confidence
        return response


def main():
    rclpy.init()
    node = MaterialClassifier()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
