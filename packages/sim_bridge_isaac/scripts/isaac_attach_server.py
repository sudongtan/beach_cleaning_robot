#!/usr/bin/env python3
"""Attach-on-contact plumbing for Isaac (grasp_mode:=attach): /sim/attach and /sim/detach.

Same services, replies and log lines as sim_bridge_gazebo's attach_server.py. The Isaac app does the
attaching (d0_runner.Attach: the item follows the TCP kinematically, colliders off while held, D0c);
this node talks to it over two std_msgs/String topics (sim_bridge_isaac/attach_protocol.py), so the
Isaac app needs no custom message types.

Startup, as Gazebo's: the Isaac app does not step physics until this node has asked for every item's
state ("states"), the way the Gazebo world stays paused until attach_server has detached every item.
Every item must report 'detached'; one that doesn't after timeout_s is logged with Gazebo's line
"items still attached after N s: [...]" (bench.yaml startup_fail matches "still attached").

Parameters:
  manifest (str)            scene manifest (attach_items)
  command_topic, state_topic (str), confirm_timeout_s (float)   bridge.yaml attach.*
  timeout_s (float)         startup handshake limit (default 60, as Gazebo's)
"""

import os
import sys
import threading
import time

import rclpy
import yaml
from beach_interfaces.srv import SimAttach
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # source tree (tests)
from sim_bridge_isaac import attach_protocol as ap  # noqa: E402

STATE_QOS = QoSProfile(depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class AttachServer(Node):
    def __init__(self):
        super().__init__('attach_server')
        with open(self.declare_parameter('manifest', '').value) as f:
            m = yaml.safe_load(f)
        self.items = list(m['attach_items'])
        self.timeout = self.declare_parameter('timeout_s', 60.0).value
        self.confirm_s = self.declare_parameter('confirm_timeout_s', 3.0).value
        cmd_topic = self.declare_parameter('command_topic', '/sim/isaac/attach_cmd').value
        state_topic = self.declare_parameter('state_topic', '/sim/isaac/attach_state').value
        self.state = {}
        self.cond = threading.Condition()
        group = ReentrantCallbackGroup()
        self.pub = self.create_publisher(String, cmd_topic, 10)
        self.create_subscription(String, state_topic, self.on_state, STATE_QOS, callback_group=group)
        self.create_service(SimAttach, '/sim/attach', self.on_attach, callback_group=group)
        self.create_service(SimAttach, '/sim/detach', self.on_detach, callback_group=group)
        threading.Thread(target=self.startup, daemon=True).start()

    def on_state(self, msg):
        s = ap.parse_state(msg.data)
        if s is None:
            return
        with self.cond:
            self.state[s[0]] = s[1]
            self.cond.notify_all()

    def startup(self):
        t0 = time.monotonic()
        pending = set(self.items)
        while pending and time.monotonic() - t0 < self.timeout:
            self.pub.publish(String(data='states'))       # also tells the app to start stepping
            time.sleep(0.2)
            with self.cond:
                pending = {i for i in pending if self.state.get(i) != ap.DETACHED}
        if pending:
            self.get_logger().error(f'items still attached after {self.timeout:.0f} s: {sorted(pending)}')
            return
        self.get_logger().info(f'detached all {len(self.items)} items after startup '
                               f'({time.monotonic() - t0:.1f} s)')

    def _switch(self, request, response, want):
        i = request.object_id
        if i not in self.items:
            response.success, response.message = False, f'unknown or not attachable: {i!r}'
            return response
        with self.cond:
            if self.state.get(i) == want:
                response.success, response.message = True, f'{i} already {want}'
                return response
            self.state.pop(i, None)                       # wait for a fresh confirmation
        self.pub.publish(String(data=ap.command('attach' if want == ap.ATTACHED else 'detach', i)))
        deadline = time.monotonic() + self.confirm_s
        with self.cond:
            while self.state.get(i) != want and time.monotonic() < deadline:
                self.cond.wait(0.1)
            ok = self.state.get(i) == want
        response.success = ok
        response.message = f'{i} {want}' if ok else f'{i}: no confirmation from Isaac'
        return response

    def on_attach(self, request, response):
        return self._switch(request, response, ap.ATTACHED)

    def on_detach(self, request, response):
        return self._switch(request, response, ap.DETACHED)


def main():
    rclpy.init()
    node = AttachServer()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
