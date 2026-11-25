#!/usr/bin/env python3
"""run_probe_test.sh: publishes /sim/ground_truth/pose (a 0.6 deg roll sway) and /imu, the IMU either following
it or frozen at identity (the 2026-11-25 defect), so health_check.py can be shown to pass and to fail."""
import math
import sys

import rclpy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu

frozen = sys.argv[1] == 'frozen'
rclpy.init()
n = rclpy.create_node('fake_imu_gt')
pg, pi = n.create_publisher(Odometry, '/sim/ground_truth/pose', 10), n.create_publisher(Imu, '/imu', 10)
k = [0]


def tick():
    k[0] += 1
    h = math.radians(0.6 * math.sin(k[0] / 10.0)) / 2
    o = Odometry()
    o.pose.pose.orientation.w, o.pose.pose.orientation.x = math.cos(h), math.sin(h)
    pg.publish(o)
    m = Imu()
    m.orientation.w, m.orientation.x = (1.0, 0.0) if frozen else (math.cos(h), math.sin(h))
    pi.publish(m)


n.create_timer(0.02, tick)
rclpy.spin(n)
