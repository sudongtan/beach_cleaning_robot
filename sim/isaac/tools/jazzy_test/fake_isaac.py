#!/usr/bin/env python3
"""A fake Isaac app for the ROS-side tests (D1 brief §7): the real BridgeLoop (sim/isaac/bridge_loop.py)
driven by a scripted world instead of PhysX. Steps 1 ms of sim time per step, paced to ~real time.

The robot walks a 2 m circle at 0.3 m/s; objects rest at the manifest's poses (an attached one follows a
point 0.3 m ahead of the robot); the IMU reads gravity and the turn rate. Publishes /clock itself
(clock_backend rclpy: the real app's OmniGraph clock is not available here).

    python3 fake_isaac.py --manifest M.yaml --bridge bridge.yaml --sensors sensors.yaml [--rtf 1.0]
"""
import argparse
import math
import os
import sys
import time

import rclpy
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
import bridge_loop  # noqa: E402


class FakeWorld:
    def __init__(self, manifest):
        self.t = 0.0
        self.objects = {o['id']: o for o in manifest['objects']}
        # the manifest has no poses (Gazebo streams them): spread the objects along a line
        self.poses = {oid: ((0.5 * k, 5.0, 0.05), (1.0, 0.0, 0.0, 0.0)) for k, oid in enumerate(self.objects)}
        self.held = set()
        self.person = None
        self.radius, self.speed = 2.0, 0.3

    def robot(self):
        a = self.speed * self.t / self.radius
        x, y, yaw = self.radius * math.cos(a), self.radius * math.sin(a), a + math.pi / 2
        return x, y, yaw

    def base_odometry(self):
        x, y, yaw = self.robot()
        q = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
        return (x, y, 0.30), q, (self.speed, 0.0, 0.0), (0.0, 0.0, self.speed / self.radius)

    def item_poses(self):
        return dict(self.poses)

    def imu(self):
        _, _, yaw = self.robot()
        q = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
        return q, (0.0, 0.0, self.speed / self.radius), (0.0, self.speed ** 2 / self.radius, 9.81)

    def set_person(self, x, y, ground_z, yaw):
        self.person = (x, y, ground_z, yaw)

    def attach(self, oid):
        self.held.add(oid)

    def detach(self, oid):
        self.held.discard(oid)

    def follow(self):
        x, y, yaw = self.robot()
        for oid in self.held:
            self.poses[oid] = ((x + 0.3 * math.cos(yaw), y + 0.3 * math.sin(yaw), 0.5), (1.0, 0.0, 0.0, 0.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--bridge', required=True)
    ap.add_argument('--sensors', required=True)
    ap.add_argument('--rtf', type=float, default=1.0)
    ap.add_argument('--seconds', type=float, default=1e9)
    a = ap.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    rclpy.init()
    node = rclpy.create_node('isaac_app')
    manifest = yaml.safe_load(open(a.manifest))
    world = FakeWorld(manifest)
    loop = bridge_loop.BridgeLoop(node, world, yaml.safe_load(open(a.bridge)), manifest,
                                  yaml.safe_load(open(a.sensors)), clock_backend='rclpy', noise_seed=0)
    dt = 1.0 / yaml.safe_load(open(a.bridge))['physics_hz']
    node.get_logger().info('fake isaac: waiting for the attach server ("states") before stepping')
    while rclpy.ok() and not loop.ready:
        rclpy.spin_once(node, timeout_sec=0.05)
    node.get_logger().info('fake isaac: stepping')
    w0 = time.monotonic()
    while rclpy.ok() and world.t < a.seconds:
        rclpy.spin_once(node, timeout_sec=0.0)
        world.t += dt
        loop.step(world.t)
        ahead = world.t / a.rtf - (time.monotonic() - w0)
        if ahead > 0.002:
            time.sleep(ahead)
    node.get_logger().info(f'fake isaac: done {loop.counts}')
    rclpy.shutdown()


if __name__ == '__main__':
    main()
