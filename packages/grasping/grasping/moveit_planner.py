"""B6: MoveIt 2 plans the path of each arm step (planner:=b6, grasping.moveit_node); B5's check judges every path.

Only the path between two arm configurations changes: the targets (grasping.arm), the step lists
(grasping.sequence) and B5's check (grasping.collision) stay. Per arm move of a step list the pipeline
(config moveit.pipeline) is Pilz PTP (the straight joint line, timed), then OMPL (RRTConnect); a path
counts only if path_check.check_path accepts it; if no MoveIt path is accepted, the straight segment runs
if check_move accepts it (planner 'scripted', B6_questions 2), else the move fails with check_move's
failure: the same refusal as the scripted planner. Plan only: execute() is never called.

The planning scene mirrors B5's check (B6_questions 3, notes/logs/B6.md S2): MoveIt pads only robot links
against world objects (pad_self_collisions is false) and not attached bodies, so the robot model keeps
collision geometry only on the arm links B5's check moves, every body geometry (trunk, legs, plate, IMU,
basket walls) is a world object at the stand pose, the held item is attached at the jaw tips grown by
padding_m on every side, and group `arm` is the chain to the jaw tips (a group-restricted check skips
bodies attached outside the group). The allowed collision matrix is the complement of B5's pair set.

Pure functions (plan_paths, timed_points, path_key) need neither ROS nor MoveIt; MoveItPlanner imports
moveit_py on construction.
"""

import math
import time
import xml.etree.ElementTree as ET
from itertools import combinations
from pathlib import Path

import numpy as np

from grasping.arm import ARM, STAND, TIPS
from grasping.collision import link_of
from grasping.path_check import check_path

SPEED_TOL = 1e-3          # relative: a trajectory faster than the cap by more than this is refused
TOUCH = ['arm_left_finger_link', 'arm_right_finger_link', 'arm_fingers_link', TIPS]
PLANNER_NAMES = {'pilz_ptp': 'PTP', 'pilz_lin': 'LIN'}


def path_key(qa, qb):
    """Key of a move by its start and goal (0.1 mrad), as the node looks it up at execution."""
    return (tuple(np.round(np.asarray(qa, dtype=float) * 1e4).astype(int)),
            tuple(np.round(np.asarray(qb, dtype=float) * 1e4).astype(int)))


def path_length(points):
    p = np.asarray(points, dtype=float)
    return float(np.abs(np.diff(p, axis=0)).sum()) if len(p) > 1 else 0.0


def plan_move(col, planner, qa, qb, state, phase):
    """(record, None) or (None, check_move failure, tried). record: {'planner', 'points' (None: the straight
    segment), 'times', 'plan_s', 'tried', 'state'}; tried: what was refused before, as text."""
    qa, qb = np.asarray(qa, dtype=float), np.asarray(qb, dtype=float)
    tried, plan_s = [], 0.0
    if float(np.max(np.abs(qb - qa))) > 1e-6:
        for a in planner.plan(qa, qb, state, phase):
            plan_s += a['plan_s']
            if not a['ok']:
                tried.append(f"{a['planner']} {a['error']}")
                continue
            pts = [np.asarray(p, dtype=float) for p in a['points']]
            times = list(a['times'])
            if float(np.max(np.abs(pts[0] - qa))) > 1e-4:
                tried.append(f"{a['planner']} starts off the start")
                continue
            if float(np.max(np.abs(pts[-1] - qb))) > 1e-6:
                pts.append(qb)
                times.append(times[-1] + float(np.max(np.abs(qb - pts[-2]))) / max(planner.vmax, 1e-9))
            hit = check_path(col, pts, state)
            if hit is None:
                return {'planner': a['planner'], 'points': pts, 'times': times, 'plan_s': plan_s,
                        'tried': tried, 'state': state}, None, tried
            tried.append(f"{a['planner']} b5 {hit['pair'][0]}/{hit['pair'][1]} {hit['distance'] * 1000:.1f} mm "
                         f"at s {hit['s']:.2f}")
    hit = col.check_move(qa, qb, state)
    if hit is None:
        return {'planner': 'scripted', 'points': None, 'times': None, 'plan_s': plan_s, 'tried': tried,
                'state': state}, None, tried
    return None, hit, tried


def plan_paths(col, planner, steps, start_q, state):
    """Collision.check_steps with every arm move planned (plan_move). Returns (failure, end pose, end state,
    {path_key: record}, tried): failure None or check_steps' failure dict of the first move nothing passes."""
    q = np.asarray(start_q, dtype=float)
    paths = {}
    for i, step in enumerate(steps):
        if step.kind == 'arm':
            qb = np.asarray(step.value, dtype=float)
            rec, hit, tried = plan_move(col, planner, q, qb, state, step.phase)
            if rec is None:
                return dict(hit, phase=step.phase, index=i), q, state, paths, tried
            paths[path_key(q, qb)] = rec
            q = qb
        elif step.kind == 'fingers':
            fb = float(step.value)
            hit = col.check_move(q, q, state, fb)
            if hit is not None:
                return dict(hit, phase=step.phase, index=i), q, state, paths, []
            state = state.copy()
            state.fingers = fb
        elif step.kind == 'attach':
            state = col.attach(q, state, step.value)
        elif step.kind == 'detach':
            state = col.detach(q, state)
    return None, q, state, paths, []


def timed_points(path, q_goal, ref, secs, vmax, match, max_off):
    """The trajectory sent for a planned step: (points, times, None) or (None, None, refusal text).
    match (moveit.match_scripted_timing): times stretched so the step takes at least the scripted move's
    duration, max(secs, max |q_goal - start| / vmax). ref: the controller reference (None: unknown, the
    path's start): the trajectory goes on from the segment nearest to it (a move stopped for safety resumes
    on its path, not from the start); farther than max_off from the path is refused (an unchecked move).
    Any joint faster than vmax between two points (or from ref to the first) is refused, never just warned."""
    pts = np.asarray(path['points'], dtype=float)
    ts = np.asarray(path['times'], dtype=float)
    if len(pts) < 2:
        return None, None, 'path with fewer than 2 points'
    k = 1.0
    if match:
        scripted = max(secs, float(np.max(np.abs(np.asarray(q_goal, dtype=float) - pts[0]))) / vmax
                       if vmax > 0 else 0.0)
        k = max(1.0, scripted / ts[-1]) if ts[-1] > 0 else 1.0
    ts = ts * k
    r = pts[0] if ref is None else np.asarray(ref, dtype=float)
    seg, off = 0, math.inf
    for i in range(len(pts) - 1):
        a, d = pts[i], pts[i + 1] - pts[i]
        n = float(d @ d)
        u = 0.0 if n == 0 else min(1.0, max(0.0, float((r - a) @ d) / n))
        dist = float(np.linalg.norm(a + u * d - r))
        if dist <= off + 1e-9:                   # ties: the later segment (never back along the path)
            seg, off = i, dist
    if off > max_off:
        return None, None, f'controller reference {off:.3f} rad off the planned path'
    out_p, out_t = pts[seg + 1:], ts[seg + 1:] - ts[seg]
    prev, tp = r, 0.0
    for p, t in zip(out_p, out_t):
        dt = t - tp
        if dt <= 0:
            return None, None, f'time not increasing at {t:.3f} s'
        v = float(np.max(np.abs(p - prev))) / dt
        if vmax > 0 and v > vmax * (1 + SPEED_TOL):
            return None, None, f'joint speed {v:.3f} rad/s over the cap {vmax:.3f}'
        prev, tp = p, t
    return out_p, out_t, None


# --- MoveIt ----------------------------------------------------------------------------------------

def arm_only_urdf(urdf, col):
    """The URDF with <collision> removed from every link B5's check doesn't move (arm_base_link too: all its
    pairs are off in B5, and it would touch the plate's world box)."""
    keep = {link_of(col.base.geometryObjects[i].name) for i in col.moving}
    root = ET.fromstring(urdf)
    for link in root.findall('link'):
        if link.get('name') not in keep:
            for c in link.findall('collision'):
                link.remove(c)
    return ET.tostring(root, encoding='unicode'), keep


def disabled_pairs(col, keep):
    """Pairs of the kept links that B5's check doesn't test (the SRDF's disable_collisions)."""
    g = col.base.geometryObjects
    checked = {frozenset((link_of(g[p.first].name), link_of(g[p.second].name))) for p in col.base.collisionPairs}
    return [tuple(sorted(p)) for p in map(frozenset, combinations(sorted(keep), 2)) if p not in checked]


def quat_xyzw(R):
    import pinocchio as pin
    return [float(v) for v in pin.Quaternion(np.asarray(R, dtype=float)).coeffs()]


class MoveItPlanner:
    """moveit_py plan-only calls on a planning scene synced to B5's State (see the module docstring).

    plan(qa, qb, state, phase) yields one attempt per pipeline planner, in order (a generator: the caller
    stops at the first path it accepts): {'planner', 'ok', 'plan_s', 'points', 'times', 'error'}."""

    def __init__(self, arm, col, cfg, vmax, config_dir, node_name='grasping_moveit'):
        import pinocchio as pin
        import yaml
        from ament_index_python.packages import get_package_share_directory
        from moveit.planning import MoveItPy, PlanRequestParameters

        self.arm, self.col, self.cfg, self.vmax = arm, col, cfg, float(vmax)
        self.padding = float(cfg['padding_m'])
        config_dir = Path(config_dir)
        urdf, keep = arm_only_urdf(arm.urdf, col)
        srdf = (config_dir / 'beach_robot.srdf').read_text().replace('</robot>', ''.join(
            f'  <disable_collisions link1="{a}" link2="{b}" reason="B5"/>\n'
            for a, b in disabled_pairs(col, keep)) + '</robot>')
        acc = float(cfg['max_acceleration_radps2'])
        limits = {j: {'has_velocity_limits': True, 'max_velocity': self.vmax,
                      'has_acceleration_limits': True, 'max_acceleration': acc} for j in ARM}
        limits.update({j: {'has_velocity_limits': True, 'max_velocity': 1.0,
                           'has_acceleration_limits': True, 'max_acceleration': 1.0}
                       for j in ('arm_left_finger', 'arm_right_finger')})
        planning = {'default_velocity_scaling_factor': 1.0, 'default_acceleration_scaling_factor': 1.0,
                    'joint_limits': limits, 'default_robot_padding': self.padding,
                    'default_attached_padding': self.padding}
        planning.update(yaml.safe_load(open(config_dir / 'pilz_cartesian_limits.yaml')))
        defaults = Path(get_package_share_directory('moveit_configs_utils')) / 'default_configs'
        ompl = yaml.safe_load(open(defaults / 'ompl_planning.yaml'))
        ompl_id = f"{cfg['ompl_planner']}kConfigDefault"
        ompl['planner_configs'] = {ompl_id: {'type': f"geometric::{cfg['ompl_planner']}", 'range': 0.0}}
        ompl['arm'] = {'planner_configs': [ompl_id], 'default_planner_config': ompl_id,
                       'longest_valid_segment_fraction': float(cfg['ompl_segment_fraction'])}
        pilz = yaml.safe_load(open(defaults / 'pilz_industrial_motion_planner_planning.yaml'))

        def request(pipeline, planner_id):
            return {'plan_request_params': {
                'planning_attempts': int(cfg['attempts']), 'planning_pipeline': pipeline, 'planner_id': planner_id,
                'planning_time': float(cfg['planning_time_s']),
                'max_velocity_scaling_factor': 1.0, 'max_acceleration_scaling_factor': 1.0}}
        topics = f'/{node_name}'
        config = {
            'robot_description': urdf,
            'robot_description_semantic': srdf,
            'robot_description_planning': planning,
            # Pilz's command planner needs a kinematics solver for the group, also with joint goals (S2)
            'robot_description_kinematics': {'arm': {'kinematics_solver': 'kdl_kinematics_plugin/KDLKinematicsPlugin',
                                                     'kinematics_solver_search_resolution': 0.005,
                                                     'kinematics_solver_timeout': 0.05}},
            'planning_scene_monitor_options': {
                'name': 'planning_scene_monitor', 'robot_description': 'robot_description',
                'joint_state_topic': f'{topics}/joint_states', 'attached_collision_object_topic': f'{topics}/attached',
                'publish_planning_scene_topic': f'{topics}/publish_planning_scene',
                'monitored_planning_scene_topic': f'{topics}/monitored_planning_scene',
                'wait_for_initial_state_timeout': 0.0},
            'planning_pipelines': {'pipeline_names': ['pilz_industrial_motion_planner', 'ompl']},
            'plan_request_params': request('pilz_industrial_motion_planner', 'PTP')['plan_request_params'],
            'pilz_ptp': request('pilz_industrial_motion_planner', 'PTP'),
            'pilz_lin': request('pilz_industrial_motion_planner', 'LIN'),
            'ompl_plan': request('ompl', ompl_id),
            'ompl': ompl,
            'pilz_industrial_motion_planner': pilz,
            'use_sim_time': False,
        }
        self.mp = MoveItPy(node_name=node_name, config_dict=config)
        self.pc = self.mp.get_planning_component('arm')
        self.psm = self.mp.get_planning_scene_monitor()
        self.model = self.mp.get_robot_model()
        self.params = {name: PlanRequestParameters(self.mp, name) for name in ('pilz_ptp', 'pilz_lin', 'ompl_plan')}
        PLANNER_NAMES['ompl_plan'] = cfg['ompl_planner']
        if cfg['pipeline'] != 'pilz_then_ompl':
            raise ValueError(f"moveit.pipeline {cfg['pipeline']!r} unknown (pilz_then_ompl)")
        self.lin_steps = set(cfg.get('lin_steps') or ())
        # S4 (d): OMPL only for these steps (null: every step); elsewhere a refused PTP path goes to the straight line
        self.ompl_steps = None if cfg.get('ompl_steps') is None else set(cfg['ompl_steps'])
        self.body = self._body_objects(pin)
        self._synced = None

    def order(self, phase):
        ompl = ['ompl_plan'] if self.ompl_steps is None or phase in self.ompl_steps else []
        return (['pilz_lin'] if phase in self.lin_steps else []) + ['pilz_ptp'] + ompl

    def _primitive(self, geometry):
        from shape_msgs.msg import SolidPrimitive
        kind = type(geometry).__name__
        if kind == 'Box':
            return SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[float(v) for v in 2 * np.asarray(geometry.halfSide)])
        if kind == 'Cylinder':
            return SolidPrimitive(type=SolidPrimitive.CYLINDER,
                                  dimensions=[2 * float(geometry.halfLength), float(geometry.radius)])
        if kind == 'Sphere':
            return SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[float(geometry.radius)])
        raise ValueError(f'body geometry of type {kind}')

    def _object(self, oid, frame, prim, centre, R):
        from geometry_msgs.msg import Pose
        from moveit_msgs.msg import CollisionObject
        co = CollisionObject(id=oid, operation=CollisionObject.ADD)
        co.header.frame_id = frame
        p = Pose()
        p.position.x, p.position.y, p.position.z = map(float, centre)
        p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = quat_xyzw(R)
        co.primitives, co.primitive_poses = [prim], [p]
        return co

    def _body_objects(self, pin):
        """Every body geometry of B5's check at the stand pose, as world objects in base_link."""
        m, gm = self.arm.model, self.col.base
        d, gd = m.createData(), pin.GeometryData(gm)
        pin.forwardKinematics(m, d, self.arm.full(np.asarray(self.arm.poses['rest']['arm'], dtype=float)))
        pin.updateGeometryPlacements(m, d, gm, gd)
        return [self._object(f'body:{gm.geometryObjects[i].name}', 'base_link',
                             self._primitive(gm.geometryObjects[i].geometry), gd.oMg[i].translation, gd.oMg[i].rotation)
                for i in self.col.body if link_of(gm.geometryObjects[i].name) != 'arm_base_link']

    def _sync(self, state):
        """The planning scene = the state's obstacles (body, basket items not excluded, bins) and held item."""
        from moveit_msgs.msg import AttachedCollisionObject
        from shape_msgs.msg import SolidPrimitive
        key = (id(state.items), frozenset(state.items) - state.excluded, id(state.bins),
               None if state.held is None else (state.held['id'], id(state.held)))
        if self._synced is not None and self._synced[0] == key:
            return
        with self.psm.read_write() as scene:
            scene.remove_all_collision_objects()
            scene.current_state.clear_attached_bodies()
            for co in self.body:
                scene.apply_collision_object(co)
            for oid, it in state.items.items():
                if oid not in state.excluded:
                    scene.apply_collision_object(self._object(
                        f'item:{oid}', 'base_link',
                        SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[float(v) for v in it['size']]),
                        it['centre'], it['R']))
            for name, size, M in state.bins:
                scene.apply_collision_object(self._object(
                    name, 'base_link', SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[float(v) for v in size]),
                    M.translation, M.rotation))
            if state.held is not None:
                h = state.held
                aco = AttachedCollisionObject(link_name=TIPS, touch_links=TOUCH)
                aco.object = self._object(
                    'held', TIPS, SolidPrimitive(type=SolidPrimitive.BOX,
                                                 dimensions=[float(v) + 2 * self.padding for v in h['size']]),
                    h['p'], h['R'])
                scene.process_attached_collision_object(aco)
        self._synced = (key, state)              # keeps the keyed objects alive (ids not reused)

    def _robot_state(self, rs, q, fingers):
        for leg in ('FR', 'FL', 'RR', 'RL'):
            for part, v in STAND.items():
                rs.joint_positions = {f'{leg}_{part}_joint': v}
        f = self.arm.finger_closed if fingers is None else fingers
        rs.joint_positions = {'arm_left_finger': float(f), 'arm_right_finger': -float(f)}
        rs.set_joint_group_positions('arm', np.asarray(q, dtype=float))
        rs.update()

    def plan(self, qa, qb, state, phase):
        from moveit.core.robot_state import RobotState
        self._sync(state)
        with self.psm.read_write() as scene:
            self._robot_state(scene.current_state, qa, state.fingers)
        self.pc.set_start_state_to_current_state()
        goal = RobotState(self.model)
        goal.set_to_default_values()
        self._robot_state(goal, qb, state.fingers)
        self.pc.set_goal_state(robot_state=goal)
        for name in self.order(phase):
            t = time.monotonic()
            res = self.pc.plan(single_plan_parameters=self.params[name])
            dt = time.monotonic() - t
            if not res:
                yield {'planner': PLANNER_NAMES[name], 'ok': False, 'plan_s': dt, 'error': str(res.error_code.val)}
                continue
            jt = res.trajectory.get_robot_trajectory_msg().joint_trajectory
            idx = [jt.joint_names.index(j) for j in ARM]
            yield {'planner': PLANNER_NAMES[name], 'ok': True, 'plan_s': dt,
                   'points': [[p.positions[i] for i in idx] for p in jt.points],
                   'times': [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in jt.points]}

    def shutdown(self):
        self.mp.shutdown()
