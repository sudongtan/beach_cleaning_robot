#!/usr/bin/env python3
"""/gnss/fix for Isaac: the true position of gnss_link + Gazebo's NavSat noise (Isaac has no GNSS).

Gazebo: a NavSat sensor on gnss_link (noise from config/sensors.yaml, horizontal in degrees) and
gnss_relay.py, which fills the covariance. Here: /sim/ground_truth/pose (base_link in map) + the fixed
base_link -> gnss_link offset -> ENU -> lat/lon/alt at the scene's geo origin (bench/scenes.yaml `geo`,
Gazebo's spherical_coordinates), noise and covariance as there (sim_bridge_isaac/noise.py). Stamped with
the pose's sim time, so it needs no /clock. Not used by the ground-truth row (the EKF is Part C).

Parameters: sensors_file, scenes_file (str), seed (int), gnss_offset_xyz ([x, y, z] of gnss_link in
base_link, from the URDF), frame (str), topic (str), noise_seed (int, -1 = random).
"""

import os
import sys

import numpy as np
import rclpy
import yaml
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import NavSatFix, NavSatStatus

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim_bridge_isaac import kinematics as kin  # noqa: E402
from sim_bridge_isaac import noise  # noqa: E402


class IsaacGnss(Node):
    def __init__(self):
        super().__init__('gnss_relay')                  # Gazebo's node name
        with open(self.declare_parameter('sensors_file', '').value) as f:
            g = yaml.safe_load(f)['gnss']
        seed = self.declare_parameter('seed', 0).value
        with open(self.declare_parameter('scenes_file', '').value) as f:
            scene = next(s for s in yaml.safe_load(f)['scenes'] if s['seed'] == seed)
        self.geo = scene['geo']
        self.offset = np.asarray(self.declare_parameter('gnss_offset_xyz', [0.0, 0.0, 0.0]).value, float)
        self.frame = self.declare_parameter('frame', 'gnss_link').value
        ns = self.declare_parameter('noise_seed', -1).value
        self.noise = noise.GnssNoise(g, None if ns < 0 else ns)
        self.period = 1.0 / float(g['rate_hz'])
        self.next_t = 0.0
        self.pub = self.create_publisher(NavSatFix, self.declare_parameter('topic', '/gnss/fix').value, 10)
        self.create_subscription(Odometry, '/sim/ground_truth/pose', self.on_pose, 10)

    def on_pose(self, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if t < self.next_t:
            return
        self.next_t = t + self.period
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        r = kin.quat_matrix((q.w, q.x, q.y, q.z))
        e, n, u = np.array([p.x, p.y, p.z]) + r @ self.offset          # map = ENU (world_frame_orientation ENU)
        fix = NavSatFix()
        fix.header.stamp, fix.header.frame_id = msg.header.stamp, self.frame
        fix.status.status, fix.status.service = NavSatStatus.STATUS_FIX, NavSatStatus.SERVICE_GPS
        fix.latitude, fix.longitude, fix.altitude = self.noise.fix(e, n, u, self.geo)
        fix.position_covariance = self.noise.covariance(fix.latitude)
        fix.position_covariance_type = self.noise.cov_type
        self.pub.publish(fix)


def main():
    rclpy.init()
    node = IsaacGnss()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
