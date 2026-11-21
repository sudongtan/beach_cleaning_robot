"""Leg odometry scale for localization:=ekf (C1, notes/briefs/C1_questions.md item 5).

  /leg_odom -> /localization/leg_odom, the linear twist times `leg_odom_scale` from config/localization.yaml
  (robot_localization has no scale state; own_ekf estimates its own, `odom_scale`). The leg odometry reads
  0.930 of the true speed (b6_moveit sensor replays, notes/logs/C1.md "Phase 2"). The launch starts this
  relay only when the scale is not 1.0 (1.0 = off: both EKFs read /leg_odom as before). Parameter: repo.
"""

from pathlib import Path

import rclpy
import yaml
from nav_msgs.msg import Odometry
from rclpy.node import Node


def scale_of(repo):
    return float(yaml.safe_load(open(Path(repo) / 'config' / 'localization.yaml'))['localization']['ekf']
                 ['leg_odom_scale'])


def scaled(msg, k):
    """The linear twist times k, its covariance times k^2 (a scaled measurement); angular rate unchanged."""
    v = msg.twist.twist.linear
    v.x, v.y, v.z = k * v.x, k * v.y, k * v.z
    c = list(msg.twist.covariance)
    for i in range(6):
        for j in range(6):
            c[6 * i + j] *= (k if i < 3 else 1.0) * (k if j < 3 else 1.0)
    msg.twist.covariance = c
    return msg


class LegOdomScale(Node):

    def __init__(self, **kwargs):
        super().__init__('leg_odom_scale', **kwargs)
        self.k = scale_of(self.declare_parameter('repo', '').value)
        self.pub = self.create_publisher(Odometry, '/localization/leg_odom', 20)
        self.create_subscription(Odometry, '/leg_odom', lambda m: self.pub.publish(scaled(m, self.k)), 20)


def main():
    rclpy.init()
    node = LegOdomScale()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
