"""Task node: runs task.fsm on ROS (notes/architecture.md).

  in:  /odom/global (robot pose), /world_model, /safety/state, /camera/rgb (for /classify),
       /detections + /odom + /tf_static (close range, B4), /imu (body tilt, B4)
  out: /nav/goal (NavigateToPose), /grasp/pick, /grasp/place, /classify,
       /world_model/update_item, /cmd_vel_nav (final approach), /task/state
  log: results/runs/<run_id>.jsonl, one JSON object per line (first line: run metadata)

The search path comes from the scene's geofence and the same /map grid the mapping node
publishes (mapping.ground_truth.load). Bin positions come from bench/scenes.yaml (bins are
static map features, like the obstacles in /map). Parameters: repo, seed, run_id.

Close range (B4, task.yaml close_range: odom): the final approaches, picks and placements work on
the latest detection of the item / bin in the smooth odom frame, not on the map: the map estimate
can move between seeing an item and reaching it (GNSS), odom doesn't (architecture.md
"Localization"). A detection's pose in odom / map = the /odom / /odom/global pose at its stamp
times the camera's fixed mount (/tf_static only: a full TF listener in Python costs ~1/3 of a
core for the arm and leg transforms). Detections are matched to world-model items as the world model does (scene id,
else the nearest item of the class within dedup_radius_m in the map). Tilt for the fall check
comes from /imu (task.yaml tilt_source): a planar EKF publishes roll = pitch = 0.
"""

import json
import math
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import rclpy
import yaml
from beach_interfaces.action import PickObject, PlaceObject
from beach_interfaces.msg import WorldModel
from beach_interfaces.srv import ClassifyItem, InspectItem, UpdateItem
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from sensor_msgs.msg import Image, Imu
from std_msgs.msg import String
from tf2_geometry_msgs import do_transform_pose
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformException
from vision_msgs.msg import Detection3DArray

from mapping.ground_truth import load as load_map
from mapping.grid import lethal_at
from perception import config as perception_config
from perception.logic import BIN_CLASSES
from perception.true_pose import PoseHistory, pose_matrix, to_transform_stamped, transform_matrix
from task.fsm import Capacity, ItemView, Snapshot, Task
from world_model.model import same_object
from task.search import lane_spacing, plan

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
SUCCEEDED = 4                                     # action_msgs/GoalStatus.STATUS_SUCCEEDED
TARGETS = {'compartment': PlaceObject.Goal.COMPARTMENT, 'bin': PlaceObject.Goal.BIN,
           'ground': PlaceObject.Goal.GROUND}


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def pose_stamped(frame, x, y, z=0.0, yaw=0.0):
    p = PoseStamped()
    p.header.frame_id = frame
    p.pose.position.x, p.pose.position.y, p.pose.position.z = float(x), float(y), float(z)
    p.pose.orientation.z, p.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    return p


def stamp_s(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def tilt_deg(q):
    """Angle between the body's z axis and the vertical."""
    return math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (q.x * q.x + q.y * q.y)))))


def match_item(items, scene_of, object_class, x, y, scene_id, radius):
    """World-model item id a detection belongs to: the one with its scene id (ground truth), else the
    nearest SEEN item of its class within radius in the map (as world_model.model: a candidate matches any
    class, C3/C4), else None."""
    if scene_id:
        for iid, sid in scene_of.items():
            if sid == scene_id and iid in items:
                return iid
    best, best_d = None, radius
    for it in items.values():
        if it.status == 0 and same_object(it.object_class, object_class):
            d = math.hypot(it.x - x, it.y - y)
            if d <= best_d:
                best, best_d = it.id, d
    return best


def planar(position, q):
    """Is this map pose from a planar (2D) localization: z, roll and pitch exactly zero (the world model's rule)?"""
    return position.z == 0.0 and q.x == 0.0 and q.y == 0.0


def bin_rims(repo, scene, objects, fsm):
    """{bin id: (x, y, rim_z, yaw)} in the map frame. b['pose'] is [x, y, yaw]; the rim is the top
    of the model's collision boxes, raised by the ground under the bin unless bin_rim is `fixed`."""
    sys.path.insert(0, str(Path(repo) / 'sim' / 'common'))
    from terrain import ground_z
    bins = {}
    for b in scene['bins']:
        x, y, yaw = b['pose']
        rim = max(p['pose'][2] + p['size'][2] / 2 for p in objects['bins'][b['model']]['collision'])
        if fsm['bin_rim'] == 'terrain':
            rim += ground_z(scene['terrain'], x, y, fsm['bin_ground_radius_m'], 'min')
        elif fsm['bin_rim'] != 'fixed':
            raise ValueError(f"task.yaml bin_rim: {fsm['bin_rim']!r} (terrain | fixed)")
        bins[b['bin_id']] = (x, y, rim, yaw)
    return bins


def nav_footprint(repo):
    """Nav2's robot footprint [(x, y)] (base_link), from the local costmap's parameters."""
    p = yaml.safe_load(open(Path(repo) / 'packages' / 'navigation' / 'config' / 'nav2_params.yaml'))
    return [tuple(v) for v in yaml.safe_load(p['local_costmap']['local_costmap']['ros__parameters']['footprint'])]


class ActionHandle:
    """A goal sent to an action server; done() once its result is in, result() mapped by `convert`."""

    def __init__(self, client, goal, convert, feedback=None):
        self.convert, self.value, self.goal_handle = convert, None, None
        self.event = threading.Event()
        if not client.wait_for_server(timeout_sec=2.0):
            self.value = convert(None)
            self.event.set()
            return
        client.send_goal_async(goal, feedback_callback=feedback).add_done_callback(self.on_sent)

    def on_sent(self, fut):
        self.goal_handle = fut.result()
        if not self.goal_handle.accepted:
            self.value = self.convert(None)
            self.event.set()
            return
        self.goal_handle.get_result_async().add_done_callback(self.on_result)

    def on_result(self, fut):
        self.value = self.convert(fut.result())
        self.event.set()

    def done(self):
        return self.event.is_set()

    def result(self):
        return self.value

    def cancel(self):
        if self.goal_handle is not None and not self.done():
            self.goal_handle.cancel_goal_async()


class ServiceHandle:

    def __init__(self, client, request, convert):
        self.convert, self.value, self.event = convert, None, threading.Event()
        if not client.wait_for_service(timeout_sec=2.0):
            self.value = convert(None)
            self.event.set()
            return
        client.call_async(request).add_done_callback(self.on_done)

    def on_done(self, fut):
        self.value = self.convert(fut.result())
        self.event.set()

    def done(self):
        return self.event.is_set()

    def result(self):
        return self.value


class TaskNode(Node):

    def __init__(self, **kwargs):
        super().__init__('task', **kwargs)
        repo = self.declare_parameter('repo', '').value
        if not repo:
            raise RuntimeError('parameter repo (repository root) is required')
        repo = Path(repo)
        self.seed = self.declare_parameter('seed', 0).value
        run_id = self.declare_parameter('run_id', '').value or datetime.now(timezone.utc).strftime(
            f'%Y%m%dT%H%M%SZ_seed{self.seed}')
        cfg = perception_config.read(repo, 'task.yaml')['task']
        locomotion = self.declare_parameter('locomotion', 'legubiao_robot_lab').value
        inspect = self.declare_parameter('inspect', '').value     # launch arg inspect:= (C4); '' = task.yaml
        if inspect:
            cfg['fsm']['inspect']['mode'] = inspect
        fa = cfg['fsm']['final_approach']
        fa['min_speed_mps'] = fa.get('min_speed_by_locomotion_mps', {}).get(locomotion, 0.0)
        self.get_logger().info(f"locomotion {locomotion}: own moves at least {fa['min_speed_mps']} m/s (0 = off)")
        grasp = perception_config.read(repo, 'grasping.yaml')['grasping']
        wmc = yaml.safe_load(open(repo / 'config' / 'world_model.yaml'))['world_model']
        limits = yaml.safe_load(open(repo / 'config' / 'robot_limits.yaml'))['robot_limits']
        sorting = yaml.safe_load(open(repo / 'config' / 'sorting_rules.yaml'))['sorting']
        camera = yaml.safe_load(open(repo / 'config' / 'sensors.yaml'))['camera']
        objects = yaml.safe_load(open(repo / 'sim' / 'common' / 'objects.yaml'))
        scene, occ, res = load_map(str(repo), self.seed)
        s = cfg['search']
        spacing = lane_spacing(camera['horizontal_fov_rad'], s['view_distance_m'], s['overlap'])
        waypoints = plan(scene['geofence']['polygon'], scene['robot_start']['pose'][:2], spacing,
                         s['edge_margin_m'], s['waypoint_spacing_m'], lambda x, y: lethal_at(occ, res, x, y))
        bins = bin_rims(repo, scene, objects, cfg['fsm'])
        self.task = Task(self, cfg['fsm'], grasp,
                         Capacity(wmc['max_items_per_compartment'], limits['basket_load_max_kg'],
                                  wmc['default_item_mass_kg']),
                         waypoints, bins, sorting['fallback_bin'], sorting['confidence_threshold'],
                         allowed=lambda x, y: self.free_cell(occ, res, x, y), footprint=nav_footprint(repo))

        self.robot = None
        self.robot_planar = False                   # latest /odom/global from a planar localization (H13)
        self.terrain, self.planar_base_height = scene['terrain'], wmc['planar_base_height_m']
        self.tilt = 0.0
        self.fsm_cfg, self.dedup_radius = cfg['fsm'], wmc['dedup_radius_m']
        self.scene_of = {}                          # world-model item id -> scene id (ground truth only)
        self.local_items, self.local_bins = {}, {}  # id -> (sim t, (x, y, z, yaw)) in odom
        self.tf_buffer = Buffer()                   # static transforms only (camera mount)
        self.odom_hist, self.map_hist = PoseHistory(), PoseHistory()
        self.items, self.compartments, self.load = {}, {}, 0.0
        self.safety = 'stop'
        self.image = Image()
        self.nav_handle = None
        self.lock = threading.Lock()
        self.log_path = repo / 'results' / 'runs' / f'{run_id}.jsonl'
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_file = open(self.log_path, 'a')
        self.log({'event': 'run_start', 'run_id': run_id, 'seed': self.seed, 'waypoints': len(waypoints),
                  'wall_time': datetime.now(timezone.utc).isoformat()})

        io = ReentrantCallbackGroup()
        self.nav = ActionClient(self, NavigateToPose, '/nav/goal', callback_group=io)
        self.pick_client = ActionClient(self, PickObject, '/grasp/pick', callback_group=io)
        self.place_client = ActionClient(self, PlaceObject, '/grasp/place', callback_group=io)
        self.classify_client = self.create_client(ClassifyItem, '/classify', callback_group=io)
        self.update_client = self.create_client(UpdateItem, '/world_model/update_item', callback_group=io)
        self.inspect_client = (self.create_client(InspectItem, '/inspect', callback_group=io)
                               if self.task.inspecting() else None)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel_nav', 10)
        self.state_pub = self.create_publisher(String, '/task/state', LATCHED)
        self.create_subscription(Odometry, '/odom/global', self.on_odom, 10, callback_group=io)
        self.create_subscription(WorldModel, '/world_model', self.on_world_model, 10, callback_group=io)
        self.create_subscription(String, '/safety/state', self.on_safety, LATCHED, callback_group=io)
        self.create_subscription(Image, '/camera/rgb', self.on_image, 1, callback_group=io)
        self.create_subscription(Detection3DArray, '/detections', self.on_detections, 10, callback_group=io)
        self.create_subscription(Odometry, '/odom', self.on_local_odom, 20, callback_group=io)
        static_qos = QoSProfile(depth=cfg['fsm'].get('tf_static_depth', 1),
                                durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(TFMessage, '/tf_static', self.on_tf_static, static_qos, callback_group=io)
        if cfg['fsm']['tilt_source'] == 'imu':
            self.create_subscription(Imu, '/imu', self.on_imu, 10, callback_group=io)
        elif cfg['fsm']['tilt_source'] != 'odom':
            raise ValueError(f"task.yaml tilt_source: {cfg['fsm']['tilt_source']!r} (imu | odom)")
        self.create_timer(1.0 / cfg['fsm']['rate_hz'], self.tick, callback_group=MutuallyExclusiveCallbackGroup())
        self.last_state = None
        self.started = False

    @staticmethod
    def free_cell(occ, res, x, y):
        """Inside the map and not lethal (/map marks everything outside the geofence lethal)."""
        i, j = int(y // res), int(x // res)
        return 0 <= i < occ.shape[0] and 0 <= j < occ.shape[1] and not lethal_at(occ, res, x, y)

    # --- inputs ---------------------------------------------------------------------------
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_odom(self, msg):
        p = msg.pose.pose
        q = p.orientation
        self.map_hist.add(stamp_s(msg.header.stamp), pose_matrix(p.position, q))
        self.robot = (p.position.x, p.position.y, yaw_of(q))
        self.robot_planar = planar(p.position, q)
        if self.fsm_cfg['tilt_source'] == 'odom':
            self.tilt = tilt_deg(q)

    def on_local_odom(self, msg):
        p = msg.pose.pose
        self.odom_hist.add(stamp_s(msg.header.stamp), pose_matrix(p.position, p.orientation))

    def on_tf_static(self, msg):
        for tf in msg.transforms:
            self.tf_buffer.set_transform_static(tf, 'tf_static')

    def on_imu(self, msg):
        self.tilt = tilt_deg(msg.orientation)

    def lookup(self, target, source, stamp):
        """target <- source at stamp for target odom / map: that frame's pose history (/odom, /odom/global)
        times the fixed base_link <- source (/tf_static); None if not available."""
        T_base = (self.odom_hist if target == 'odom' else self.map_hist).at(stamp_s(stamp))
        if T_base is None:
            return None
        try:
            mount = transform_matrix(self.tf_buffer.lookup_transform('base_link', source, Time()).transform)
        except TransformException:
            return None
        return to_transform_stamped(T_base @ mount, target, source, stamp)

    def on_detections(self, msg):
        """Latest detection of each world-model item and of each bin, in odom (close range, B4)."""
        if self.fsm_cfg['close_range'] != 'odom' or not msg.detections:
            return
        to_odom = self.lookup('odom', msg.header.frame_id, msg.header.stamp)
        to_map = self.lookup('map', msg.header.frame_id, msg.header.stamp)
        if to_odom is None or to_map is None:
            return
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        with self.lock:
            for d in msg.detections:
                cls = d.results[0].hypothesis.class_id if d.results else ''
                o = do_transform_pose(d.bbox.center, to_odom)
                yaw = yaw_of(o.orientation)
                if cls in BIN_CLASSES:
                    # rim = top of the box (bins stand upright)
                    self.local_bins[BIN_CLASSES[cls]] = (t, (o.position.x, o.position.y,
                                                             o.position.z + d.bbox.size.z / 2, yaw))
                    continue
                m = do_transform_pose(d.bbox.center, to_map).position
                iid = match_item(self.items, self.scene_of, cls, m.x, m.y, d.id, self.dedup_radius)
                if iid is not None:
                    self.local_items[iid] = (t, (o.position.x, o.position.y, o.position.z, yaw))

    def local_view(self, now):
        """(robot pose in odom, fresh item tracks, fresh bin tracks, their detection times) for the snapshot."""
        if self.fsm_cfg['close_range'] != 'odom':
            return None, {}, {}, {}
        T = self.odom_hist.at()
        if T is None:
            return None, {}, {}, {}
        age = self.fsm_cfg['close_range_max_age_s']
        items = {k: v for k, (t, v) in self.local_items.items() if now - t <= age['item']}
        bins = {k: v for k, (t, v) in self.local_bins.items() if now - t <= age['bin']}
        seen = {k: t for k, (t, _) in self.local_bins.items() if k in bins}
        return (float(T[0, 3]), float(T[1, 3]), math.atan2(T[1, 0], T[0, 0])), items, bins, seen

    def on_world_model(self, msg):
        with self.lock:
            fresh = {}
            for it in msg.items:
                p = it.pose.pose.position
                old = self.items.get(it.id)
                view = ItemView(it.id, it.object_class, p.x, p.y, p.z, it.status, it.bin_id,
                                yaw_of(it.pose.pose.orientation), (it.size.x, it.size.y, it.size.z))
                if old is not None and getattr(old, 'override_until', 0) > self.now() and old.status != it.status:
                    view = old                    # our own update hasn't reached /world_model yet
                fresh[it.id] = view
            self.items = fresh
            self.scene_of = {it.id: it.scene_id for it in msg.items if it.scene_id}
            self.compartments = {'recyclable': list(msg.compartment_recyclable),
                                 'residual': list(msg.compartment_residual)}
            self.load = msg.basket_load_kg

    def on_safety(self, msg):
        self.safety = msg.data

    def on_image(self, msg):
        self.image = msg

    # --- io for task.fsm --------------------------------------------------------------------
    def nav_to(self, x, y, yaw):
        goal = NavigateToPose.Goal(pose=pose_stamped('map', x, y, yaw=yaw))
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        self.nav_handle = ActionHandle(self.nav, goal, lambda r: r is not None and r.status == SUCCEEDED)
        return self.nav_handle

    def cancel_nav(self):
        if self.nav_handle is not None:
            self.nav_handle.cancel()

    def pick(self, item_id, pose, size, frame='map'):
        goal = PickObject.Goal(id=item_id, pose=pose_stamped(frame, *pose))
        goal.size.x, goal.size.y, goal.size.z = (float(v) for v in size)
        return ActionHandle(self.pick_client, goal,
                            lambda r: (False, 'no_server') if r is None else (r.result.success, r.result.message))

    def place(self, target, item_id, bin_id, pose, frame='map'):
        goal = PlaceObject.Goal(target=TARGETS[target], item_id=item_id, bin_id=bin_id)
        if pose is not None:
            x, y, z, yaw = pose
            if (target == 'bin' and frame == 'map' and self.fsm_cfg.get('map_goal_planar_z')
                    and self.robot_planar and self.robot is not None):
                # the scene's rim is over the true ground; a planar base_link sits at map z 0 (H13)
                from terrain import height_at
                z -= float(height_at(self.terrain, *self.robot[:2])) + self.planar_base_height
            goal.pose = pose_stamped(frame, x, y, z, yaw)
        return ActionHandle(self.place_client, goal,
                            lambda r: (False, 'no_server') if r is None else (r.result.success, r.result.message))

    def classify(self):
        return ServiceHandle(self.classify_client, ClassifyItem.Request(image=self.image),
                             lambda r: ('', '', 0.0) if r is None else (r.material, r.bin_id, r.confidence))

    def inspect(self, item_id, pose, frame='map'):
        req = InspectItem.Request(id=item_id, pose=pose_stamped(frame, *pose))

        def convert(r):
            if r is None:
                return 'error', tuple(pose), (0.0, 0.0, 0.0), 0.0, 'no_server'
            p, q = r.pose.pose.position, r.pose.pose.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            return r.object_class, (p.x, p.y, p.z, yaw), (r.size.x, r.size.y, r.size.z), r.confidence, r.message
        return ServiceHandle(self.inspect_client, req, convert)

    def update(self, item_id, status, material='', bin_id='', skip_reason='', object_class=''):
        req = UpdateItem.Request(id=item_id, status=status, material=material, bin_id=bin_id,
                                 skip_reason=skip_reason, object_class=object_class)
        h = ServiceHandle(self.update_client, req, lambda r: r is not None and r.success)
        end = time.monotonic() + 5.0
        while not h.done() and time.monotonic() < end:
            time.sleep(0.01)
        ok = bool(h.result())
        if ok:
            with self.lock:                       # apply locally until /world_model shows it
                it = self.items.get(item_id)
                if it is not None:
                    it.status, it.bin_id = status, bin_id
                    if object_class:
                        it.object_class = object_class
                    it.override_until = self.now() + 3.0
                    for c in self.compartments.values():
                        if item_id in c:
                            c.remove(item_id)
                    if status == 1 and bin_id in self.compartments:
                        self.compartments[bin_id].append(item_id)
        rec = {'event': 'update', 'item': item_id, 'status': status, 'ok': ok, 'material': material,
               'bin': bin_id, 'reason': skip_reason}
        if object_class:
            rec['class'] = object_class
        self.log(rec)
        return ok

    def cmd_vel(self, vx, vy, wz):
        cmd = Twist()
        cmd.linear.x, cmd.linear.y, cmd.angular.z = float(vx), float(vy), float(wz)
        self.cmd_pub.publish(cmd)

    def log(self, record):
        record = dict(record)
        record.setdefault('t', round(self.now(), 2))
        self.log_file.write(json.dumps(record) + '\n')
        self.log_file.flush()

    # --- loop -----------------------------------------------------------------------------
    def servers_ready(self):
        return (self.nav.server_is_ready() and self.pick_client.server_is_ready()
                and self.place_client.server_is_ready() and self.classify_client.service_is_ready()
                and self.update_client.service_is_ready()
                and (self.inspect_client is None or self.inspect_client.service_is_ready()))

    def tick(self):
        if self.robot is None or self.task.state in ('DONE', 'FELL'):
            return
        if not self.started:                      # a missing server would otherwise fail every goal
            if not self.servers_ready():
                return
            self.started = True
            self.log({'event': 'servers_ready'})
        with self.lock:
            local_robot, local_items, local_bins, local_bins_seen = self.local_view(self.now())
            snap = Snapshot(self.now(), self.robot, dict(self.items),
                            {k: list(v) for k, v in self.compartments.items()}, self.load, self.safety == 'ok',
                            self.tilt, local_robot, local_items, local_bins, local_bins_seen)
        self.task.tick(snap)
        state = f'{self.task.state} {self.task.item}'.strip()
        if state != self.last_state:
            self.state_pub.publish(String(data=state))
            self.last_state = state


def main():
    rclpy.init()
    node = TaskNode()
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.log_file.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
