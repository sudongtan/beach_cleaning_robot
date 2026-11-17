#!/usr/bin/env python3
"""Benchmark metrics recorder: one per run, started by bench/runner.py after the stand-up.
Subscribes to the frozen topics (notes/architecture.md), feeds bench/recording.py and writes its
snapshot to <out> every `flush_s` (atomic rename), and once more on SIGINT / SIGTERM.

  recorder.py <out.json> <seed> --ros-args -p use_sim_time:=true -r /clock:=/sim/clock_throttled
"""
import json
import os
import sys
import threading
import time
from pathlib import Path

import rclpy
import yaml
from rclpy.clock import Clock
from geometry_msgs.msg import PolygonStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.experimental import EventsExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from vision_msgs.msg import Detection3DArray

from control_msgs.msg import JointTrajectoryControllerState

from beach_interfaces.msg import WorldModel

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from recording import Recording, yaw_of  # noqa: E402

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
# /task/state: keep every change (CLASSIFY -> STORE comes ~0.2 s sim apart; each one is a snapshot edge)
LATCHED_QUEUE = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def stamp(h):
    return h.stamp.sec + h.stamp.nanosec * 1e-9


class Recorder(Node):
    def __init__(self, out, seed):
        super().__init__('bench_recorder')
        bench = yaml.safe_load(open(REPO / 'bench' / 'bench.yaml'))
        cfg = dict(bench['recorder'], stall_move_m=bench['bench']['limits']['stall_move_m'])
        safety = yaml.safe_load(open(REPO / 'config' / 'safety.yaml'))['safety_supervisor']['ros__parameters']
        scene = next(s for s in yaml.safe_load(open(REPO / 'bench' / 'scenes.yaml'))['scenes'] if s['seed'] == seed)
        self.rec = Recording(cfg, safety['stop_distance_m'], scene['geofence']['polygon'])
        self.out = Path(out)
        self.lock = threading.Lock()
        sub = self.create_subscription
        sub(Odometry, '/sim/ground_truth/pose', self.on_pose, 50)
        sub(Odometry, '/odom/global', self.on_odom_global, 10)
        sub(Twist, '/cmd_vel', lambda m: self.rec.on_cmd(m.linear.x, m.linear.y, m.angular.z), 10)
        sub(Detection3DArray, '/sim/ground_truth/people', self.on_people, 10)   # map frame (B4)
        sub(String, '/safety/state', lambda m: self.rec.on_safety(m.data), LATCHED)
        sub(String, '/task/state', lambda m: self.rec.on_task(m.data, time.time()), LATCHED_QUEUE)
        # /joint_states comes at the controller rate (~470 Hz wall): take it raw and decode every
        # joints_every-th message (the arm rule compares with the pose when the state left ok)
        self.joints_every, self.joints_n = bench['recorder']['joints_every'], 0
        sub(JointState, '/joint_states', self.on_joints, 50, raw=True)
        self.ref_n = 0                                 # the controller state comes at its update rate too
        sub(JointTrajectoryControllerState, '/arm_controller/controller_state', self.on_arm_state, 50, raw=True)
        self.traces_out = self.out.with_name(self.out.stem + '_arm_traces.jsonl')
        self.traces_written = 0
        self.poses_out = self.out.with_name(self.out.stem + '_poses.jsonl')
        self.poses_written = 0
        self.snaps_out = self.out.with_name(self.out.stem + '_snapshots.jsonl')
        self.snaps_written = 0
        sub(PolygonStamped, '/geofence', lambda m: self.rec.on_geofence([[p.x, p.y] for p in m.polygon.points]),
            LATCHED)
        sub(WorldModel, '/world_model', self.on_world_model, 5)
        sub(Detection3DArray, '/sim/ground_truth/objects', self.on_objects, 5)
        self.wm_next = 0.0
        self.create_timer(bench['recorder']['flush_s'], self.flush, clock=Clock())   # wall timer

    def on_pose(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        self.rec.on_pose(stamp(m.header), (p.x, p.y, p.z), (q.x, q.y, q.z, q.w), time.time())

    def on_odom_global(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        self.rec.on_odom_global(stamp(m.header), p.x, p.y, yaw_of((q.x, q.y, q.z, q.w)))

    def on_people(self, m):
        c = [d.bbox.center for d in m.detections]
        self.rec.on_people(stamp(m.header), [(b.position.x, b.position.y) for b in c],
                           [{'id': d.id, 'x': round(b.position.x, 4), 'y': round(b.position.y, 4),
                             'yaw': round(yaw_of((b.orientation.x, b.orientation.y, b.orientation.z,
                                                  b.orientation.w)), 4)} for d, b in zip(m.detections, c)])

    def on_joints(self, raw):
        self.joints_n += 1
        if self.joints_n % self.joints_every:
            return
        m = deserialize_message(raw, JointState)
        self.rec.on_joints(stamp(m.header), dict(zip(m.name, m.position)))

    def on_arm_state(self, raw):
        self.ref_n += 1
        if self.ref_n % self.joints_every:
            return
        m = deserialize_message(raw, JointTrajectoryControllerState)
        self.rec.on_arm_reference(dict(zip(m.joint_names, m.reference.positions)))

    def on_world_model(self, m):
        now = time.monotonic()
        if now < self.wm_next:                         # the coverage grid is big; 1 Hz is plenty
            return
        self.wm_next = now + 1.0
        items = [{'id': i.id, 'scene_id': i.scene_id, 'object_class': i.object_class, 'material': i.material,
                  'bin_id': i.bin_id, 'status': int(i.status), 'skip_reason': i.skip_reason} for i in m.items]
        self.rec.on_world_model(items, list(m.coverage.data))

    def on_objects(self, m):
        full = {}
        for d in m.detections:
            p, q, sz = d.bbox.center.position, d.bbox.center.orientation, d.bbox.size
            full[d.id] = {'pose': [round(v, 4) for v in (p.x, p.y, p.z)] + [round(v, 5) for v in (q.x, q.y, q.z, q.w)],
                          'size': [round(v, 4) for v in (sz.x, sz.y, sz.z)],
                          'class': d.results[0].hypothesis.class_id if d.results else None}
        self.rec.on_objects(stamp(m.header), {k: o['pose'][:3] for k, o in full.items()}, full)

    def flush(self, final=False):
        with self.lock:
            snap = self.rec.snapshot(time.time(), final)
            done = self.rec.traces_done[self.traces_written:]
            self.traces_written = len(self.rec.traces_done)
            if final and self.rec.trace is not None:      # the run ended inside a trace
                done.append(self.rec.trace)
            if done:
                with open(self.traces_out, 'a') as f:
                    f.writelines(json.dumps(tr) + '\n' for tr in done)
            poses = self.rec.pose_track[self.poses_written:]
            self.poses_written = len(self.rec.pose_track)
            if poses:
                with open(self.poses_out, 'a') as f:
                    f.writelines(json.dumps(p) + '\n' for p in poses)
            snaps = self.rec.snapshots[self.snaps_written:]
            self.snaps_written = len(self.rec.snapshots)
            if snaps:
                with open(self.snaps_out, 'a') as f:
                    f.writelines(json.dumps(s) + '\n' for s in snaps)
            tmp = self.out.with_suffix('.tmp')
            tmp.write_text(json.dumps(snap))
            os.replace(tmp, self.out)


def main():
    out, seed = sys.argv[1], int(sys.argv[2])
    rclpy.init(args=sys.argv)                      # SIGINT / SIGTERM shut the context down -> final flush
    node = Recorder(out, seed)
    # EventsExecutor: the default executor rebuilds its wait set per message (~70 % of a core at the
    # ~600 msg/s here, mostly /joint_states)
    executor = EventsExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.flush(final=True)
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
