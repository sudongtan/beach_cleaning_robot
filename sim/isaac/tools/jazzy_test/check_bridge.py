#!/usr/bin/env python3
"""Contract test of the Isaac bridge's ROS side against the fake Isaac (D1 brief §7).

The reference is what the stack gets from sim_bridge_gazebo (notes/architecture.md topics, bridge.yaml,
Gazebo's ground_truth.py / attach_server.py / gnss_relay.py): topic names, types, frames, QoS, sim-time
rates, the objects and people, and the attach services. Exit 0 = pass.

    python3 check_bridge.py --manifest M --bridge bridge.yaml --sensors sensors.yaml --attach-log LOG
"""
import argparse
import sys
import time

import rclpy
import yaml
from beach_interfaces.srv import SimAttach
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, NavSatFix
from vision_msgs.msg import Detection3DArray


def reference(bridge, sensors, manifest):
    """(topic, msg class, frame or None, expected sim-time rate Hz or None)."""
    gt = bridge['ground_truth']
    return [
        (bridge['clock']['topic'], Clock, None, bridge['physics_hz']),
        (bridge['clock']['throttled_topic'], Clock, None, bridge['clock']['throttled_hz']),
        (gt['pose_topic'], Odometry, gt['pose_frame'], gt['pose_hz']),
        ('/sim/ground_truth/objects', Detection3DArray, 'map', gt['objects_hz']),
        ('/people', Detection3DArray, 'base_link', gt['people_hz']),
        ('/sim/ground_truth/people', Detection3DArray, 'map', gt['people_hz']),
        (bridge['imu']['topic'], Imu, bridge['imu']['frame'], sensors['imu']['rate_hz']),
        (bridge['gnss']['raw_topic'], NavSatFix, bridge['gnss']['frame'], sensors['gnss']['rate_hz']),
    ]


class Checker(Node):
    def __init__(self, ref):
        super().__init__('bridge_test')
        self.ref = ref
        self.msgs = {t: [] for t, *_ in ref}
        for topic, cls, _, _ in ref:
            self.create_subscription(cls, topic, lambda m, t=topic: self.msgs[t].append(m), 50)
        self.attach = self.create_client(SimAttach, '/sim/attach')
        self.detach = self.create_client(SimAttach, '/sim/detach')

    def spin_for(self, s):
        end = time.time() + s
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.02)

    def call(self, client, oid):
        client.wait_for_service(10.0)
        f = client.call_async(SimAttach.Request(object_id=oid))
        rclpy.spin_until_future_complete(self, f, timeout_sec=10.0)
        return f.result()


def stamp_s(m):
    h = m.header if hasattr(m, 'header') else None
    st = h.stamp if h is not None else m.clock
    return st.sec + st.nanosec * 1e-9


def main():
    ap = argparse.ArgumentParser()
    for k in ('manifest', 'bridge', 'sensors', 'attach_log'):
        ap.add_argument('--' + k.replace('_', '-'), required=True)
    ap.add_argument('--follow-z', type=float, default=0.5,
                    help="the held item's z in the fake world; < 0 skips the check (stub Isaac: nothing moves)")
    a = ap.parse_args()
    bridge, sensors = yaml.safe_load(open(a.bridge)), yaml.safe_load(open(a.sensors))
    manifest = yaml.safe_load(open(a.manifest))
    rclpy.init()
    ref = reference(bridge, sensors, manifest)
    n = Checker(ref)
    fails = []

    def check(name, ok, detail=''):
        print(('PASS ' if ok else 'FAIL ') + name + (f': {detail}' if detail else ''), flush=True)
        if not ok:
            fails.append(name)

    n.spin_for(6.0)
    for topic, cls, frame, hz in ref:
        ms = n.msgs[topic]
        check(f'{topic} received', len(ms) > 0, f'{len(ms)} msgs')
        if not ms:
            continue
        types = dict(n.get_topic_names_and_types()).get(topic, [])
        want = f'{cls.__module__.split(".")[0]}/msg/{cls.__name__}'
        check(f'{topic} type', types == [want], f'{types} vs {want}')
        if frame is not None:
            check(f'{topic} frame', ms[-1].header.frame_id == frame, ms[-1].header.frame_id)
        for info in n.get_publishers_info_by_topic(topic):
            q = info.qos_profile
            check(f'{topic} QoS reliable/volatile ({info.node_name})',
                  q.reliability == ReliabilityPolicy.RELIABLE and q.durability == DurabilityPolicy.VOLATILE,
                  f'{q.reliability.name}/{q.durability.name}')
        t = [stamp_s(m) for m in ms]
        check(f'{topic} stamps monotonic', all(b >= a_ for a_, b in zip(t, t[1:])))
        span = t[-1] - t[0]
        if span > 1.0 and hz:
            rate = (len(t) - 1) / span
            check(f'{topic} rate', abs(rate - hz) / hz < 0.1, f'{rate:.1f} Hz sim vs {hz}')

    odom = n.msgs[bridge['ground_truth']['pose_topic']][-1]
    check('pose child frame', odom.child_frame_id == bridge['ground_truth']['pose_child_frame'], odom.child_frame_id)
    objs = n.msgs['/sim/ground_truth/objects'][-1]
    ids = sorted(d.id for d in objs.detections)
    check('objects = manifest objects', ids == sorted(o['id'] for o in manifest['objects']),
          f'{len(ids)} vs {len(manifest["objects"])}')
    cls = {d.id: d.results[0].hypothesis.class_id for d in objs.detections}
    check('object classes = manifest', all(cls[o['id']] == o['class'] for o in manifest['objects']))
    people = n.msgs['/people'][-1]
    want_people = 1 if manifest.get('person') else 0
    check('/people count', len(people.detections) == want_people, str(len(people.detections)))
    fix = n.msgs[bridge['gnss']['raw_topic']][-1]
    check('gnss covariance known', fix.position_covariance_type == sensors['gnss']['covariance_type']
          and fix.position_covariance[0] > 0)

    log = open(a.attach_log).read()
    check('attach server startup line', f'detached all {len(manifest["attach_items"])} items after startup' in log)
    item = manifest['attach_items'][0]

    def obj_pos(oid):
        d = next(d for d in n.msgs['/sim/ground_truth/objects'][-1].detections if d.id == oid)
        return d.results[0].pose.pose.position
    before = obj_pos(item)
    r = n.call(n.attach, item)
    check('attach', r.success and r.message == f'{item} attached', r.message)
    r = n.call(n.attach, item)
    check('attach again', r.success and r.message == f'{item} already attached', r.message)
    n.spin_for(1.0)
    after = obj_pos(item)
    if a.follow_z >= 0:
        check('held item follows the robot', abs(after.z - a.follow_z) < 1e-6 and (after.x, after.y) != (before.x, before.y),
              f'{after.x:.2f} {after.y:.2f} {after.z:.2f}')
    r = n.call(n.detach, item)
    check('detach', r.success and r.message == f'{item} detached', r.message)
    r = n.call(n.attach, 'not_an_item')
    check('unknown item', (not r.success) and 'unknown or not attachable' in r.message, r.message)
    n.destroy_node()
    rclpy.shutdown()
    print('BRIDGE TEST: ' + ('PASS' if not fails else 'FAIL ' + ', '.join(fails)), flush=True)
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
