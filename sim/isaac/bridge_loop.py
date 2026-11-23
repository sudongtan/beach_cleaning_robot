"""The Isaac app's ROS side (D1 §3), independent of Isaac: what to publish when, and the attach handling.

The app (isaac_app.py, # REQUIRES_GPU) implements a `world` with these methods and calls
`BridgeLoop.step(t)` after every physics step; the container test (sim/isaac/tools/jazzy_test/) runs the
same loop with a fake world. rclpy and standard messages only (rosgraph_msgs, nav_msgs, sensor_msgs,
std_msgs, tf2_msgs), so it runs on Isaac's bundled ROS 2 as well as on system Jazzy.

world:
  base_odometry()   -> (xyz, wxyz, lin, ang) of base_link: world pose, twist in base_link
  item_poses()      -> {object id: (xyz, wxyz)} world poses of the trash and distractors
  imu()             -> (wxyz, gyro, accel) of imu_link: world orientation, body rates, specific force
  set_person(x, y, ground_z, yaw)
  attach(id) / detach(id) / follow()      (d0_runner.Attach per item)

Outputs (bridge.yaml): /sim/clock_throttled (and /clock with clock_backend 'rclpy'; the real app uses the
OmniGraph ROS2PublishClock for /clock), /sim/ground_truth/pose, /sim/isaac/item_poses, /imu,
/sim/isaac/attach_state. Input: /sim/isaac/attach_cmd. Until the attach server's first "states"
request, `ready` is False and the app doesn't step physics (Gazebo: the world starts paused).
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'packages', 'sim_bridge_isaac'))
from sim_bridge_isaac import attach_protocol as ap  # noqa: E402
from sim_bridge_isaac.noise import ImuNoise  # noqa: E402
from sim_bridge_isaac.person import Timeline  # noqa: E402


class Schedule:
    """Fixed-rate events on sim time: due(t) is True once per period (on a fixed grid, no drift)."""

    def __init__(self, hz, start=0.0):
        self.period = 1.0 / float(hz)
        self.next = float(start)

    def due(self, t, eps=1e-9):
        if t + eps < self.next:
            return False
        self.next += self.period
        if self.next <= t:                      # fell behind (a long step): resync, don't burst
            self.next = t + self.period
        return True


def stamp(msg_time_cls, t):
    ns = int(round(t * 1e9))                    # round once, then split (no 0.9999999999 -> 0 s)
    return msg_time_cls(sec=ns // 1000000000, nanosec=ns % 1000000000)


class BridgeLoop:
    def __init__(self, node, world, bridge, manifest, sensors, clock_backend='omnigraph', noise_seed=None):
        from builtin_interfaces.msg import Time
        from nav_msgs.msg import Odometry
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import Imu
        from std_msgs.msg import String
        from tf2_msgs.msg import TFMessage
        self.M = dict(Time=Time, Odometry=Odometry, Clock=Clock, Imu=Imu, String=String, TFMessage=TFMessage)
        self.node, self.world, self.cfg = node, world, bridge
        gt, c = bridge['ground_truth'], bridge['clock']
        self.pub_clock = node.create_publisher(Clock, c['topic'], 10) if clock_backend == 'rclpy' else None
        self.pub_clock_thr = node.create_publisher(Clock, c['throttled_topic'], 10)
        self.pub_pose = node.create_publisher(Odometry, gt['pose_topic'], 10)
        self.pub_items = node.create_publisher(TFMessage, gt['item_poses_topic'], 10)
        self.pub_imu = node.create_publisher(Imu, bridge['imu']['topic'], 10)
        latched = QoSProfile(depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_state = node.create_publisher(String, bridge['attach']['state_topic'], latched)
        node.create_subscription(String, bridge['attach']['command_topic'], self.on_command, 10)
        self.sched = {'clock_thr': Schedule(c['throttled_hz']), 'pose': Schedule(gt['pose_hz']),
                      'items': Schedule(gt['item_poses_hz']), 'imu': Schedule(sensors['imu']['rate_hz']),
                      'person': Schedule(gt['people_hz'])}     # the stand-in is visual only: no 1 kHz USD writes
        self.imu_noise = ImuNoise(sensors['imu'], noise_seed)
        self.person = Timeline(manifest['person']) if manifest.get('person') else None
        self.states = ap.ItemStates(manifest['attach_items'])
        self.pending = []                       # commands received since the last step
        self.ready = False
        self.counts = {k: 0 for k in ('clock', 'clock_thr', 'pose', 'items', 'imu', 'attach', 'detach')}

    # --- attach -------------------------------------------------------------------------
    def on_command(self, msg):
        c = ap.parse_command(msg.data)
        if c is None:
            self.node.get_logger().warning(f'bad attach command {msg.data!r}')
            return
        if c[0] == 'states':
            self.ready = True
        self.pending.append(c)

    def handle_commands(self):
        while self.pending:
            verb, item = self.pending.pop(0)
            action, replies = self.states.decide(verb, item)
            if action is not None:
                (self.world.attach if action[0] == 'attach' else self.world.detach)(action[1])
                self.states.applied(action)
                self.counts[action[0]] += 1
            for r in replies:
                self.pub_state.publish(self.M['String'](data=r))

    # --- per physics step ---------------------------------------------------------------
    def step(self, t):
        """Call after each physics step with the sim time t (s). Returns nothing; publishes what's due."""
        M = self.M
        st = stamp(M['Time'], t)
        self.handle_commands()
        self.world.follow()
        if self.person is not None and self.sched['person'].due(t):
            self.world.set_person(*self.person.pose(t))
        if self.pub_clock is not None:
            self.pub_clock.publish(M['Clock'](clock=st))
            self.counts['clock'] += 1
        if self.sched['clock_thr'].due(t):
            self.pub_clock_thr.publish(M['Clock'](clock=st))
            self.counts['clock_thr'] += 1
        if self.sched['pose'].due(t):
            self.publish_pose(st)
        if self.sched['items'].due(t):
            self.publish_items(st)
        if self.sched['imu'].due(t):
            self.publish_imu(st)

    def publish_pose(self, st):
        gt = self.cfg['ground_truth']
        xyz, q, lin, ang = self.world.base_odometry()
        m = self.M['Odometry']()
        m.header.stamp, m.header.frame_id, m.child_frame_id = st, gt['pose_frame'], gt['pose_child_frame']
        p = m.pose.pose
        p.position.x, p.position.y, p.position.z = map(float, xyz)
        p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z = map(float, q)
        tw = m.twist.twist
        tw.linear.x, tw.linear.y, tw.linear.z = map(float, lin)
        tw.angular.x, tw.angular.y, tw.angular.z = map(float, ang)
        self.pub_pose.publish(m)
        self.counts['pose'] += 1

    def publish_items(self, st):
        from geometry_msgs.msg import TransformStamped
        msg = self.M['TFMessage']()
        frame = self.cfg['ground_truth']['pose_frame']
        for oid, (xyz, q) in self.world.item_poses().items():
            t = TransformStamped()
            t.header.stamp, t.header.frame_id, t.child_frame_id = st, frame, oid
            tr, r = t.transform.translation, t.transform.rotation
            tr.x, tr.y, tr.z = map(float, xyz)
            r.w, r.x, r.y, r.z = map(float, q)
            msg.transforms.append(t)
        self.pub_items.publish(msg)
        self.counts['items'] += 1

    def publish_imu(self, st):
        q, gyro, accel = self.world.imu()
        gyro, accel = self.imu_noise.apply(gyro, accel)
        m = self.M['Imu']()
        m.header.stamp, m.header.frame_id = st, self.cfg['imu']['frame']
        m.orientation.w, m.orientation.x, m.orientation.y, m.orientation.z = map(float, q)
        m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = map(float, gyro)
        m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = map(float, accel)
        self.pub_imu.publish(m)
        self.counts['imu'] += 1
