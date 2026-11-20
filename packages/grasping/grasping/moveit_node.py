"""B6 grasping node: B5's node (grasping.node) with MoveIt 2 planning the path of each arm move.

Executable `grasping_moveit`, selected with planner:=b6 (b5 = `grasping`, B5's node unchanged). Everything
else is B5's: the targets, the step lists, the slot and unload choices, the refusals. Per checked plan
every arm move is planned (grasping.moveit_planner.plan_paths) and judged by B5's check
(grasping.path_check); a move no MoveIt path passes takes the straight line if B5's check accepts it. The
unload-at-store check (store.check_unload) plans no move it runs, so it stays straight.

The paths reach the arm through a queue: run() lines up, per arm step of the list it runs, the checked
path for that move (None: straight), and MoveItRosIo.move_arm takes the head of the queue when its target
is the step's. A move stopped for safety resumes on its path (timed_points); a failed step, the end of a
step list, or a move that is not the queued one (the recovery to rest) empties the queue, so those run
straight, as in B5.
"""

import time
from pathlib import Path

import numpy as np
import rclpy
from control_msgs.action import FollowJointTrajectory
from rclpy.executors import MultiThreadedExecutor
from trajectory_msgs.msg import JointTrajectoryPoint

from grasping.arm import ARM
from grasping.collision import describe, reason
from grasping.moveit_planner import path_length, plan_paths, timed_points
from grasping.node import GraspingNode, RosIo, duration
from grasping.path_check import min_path_distance
from grasping.sequence import Runner

STRAIGHT_ONLY = ('unload at store',)       # checks of moves that are never run (store.check_unload)


class MoveItRosIo(RosIo):
    """RosIo whose arm moves follow the queued planned path (B6)."""

    def move_arm(self, q, secs):
        rec = self.n.next_path(q)
        if rec is None:
            r = super().move_arm(q, secs)
        else:
            vmax = self.n.cfg['max_joint_speed_radps']
            ref, stamp = self.n.arm_reference
            fresh = time.monotonic() - stamp < 1.0 and all(j in ref for j in ARM)
            mc = self.n.cfg['moveit']
            pts, ts, why = timed_points(rec, q, np.array([ref[j] for j in ARM]) if fresh else None, secs, vmax,
                                        mc['match_scripted_timing'], mc['resume_max_off_rad'])
            if why is not None:
                self.n.get_logger().error(f'planned move refused: {why}')
                r = 'failed'
            else:
                r = self._path_trajectory(self.n.arm_client, ARM, pts, ts)
        self.n.path_done(r)
        return r

    def _path_trajectory(self, client, joints, points, times):
        """RosIo._trajectory with several points (positions only: the controller interpolates linearly
        between them, so no joint is faster than between two points); watches safety like an arm move."""
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = joints
        goal.trajectory.points = [JointTrajectoryPoint(positions=[float(v) for v in p],
                                                       time_from_start=duration(float(t)))
                                  for p, t in zip(points, times)]
        secs = float(times[-1])
        if not client.wait_for_server(timeout_sec=5.0):
            return 'failed'
        sent = client.send_goal_async(goal)
        if not self._wait(sent, 5.0) or not sent.result().accepted:
            return 'failed'
        handle = sent.result()
        result = handle.get_result_async()
        limit = secs + 10.0
        end, wall_end = self.now() + limit, time.monotonic() + self.WALL_CAP * limit
        while not result.done():
            if not self.safety_ok():
                self.stop(client, joints, handle)
                return 'interrupted'
            if self.now() > end or time.monotonic() > wall_end:
                self.n.get_logger().warn(f'{client._action_name}: no result after {limit:.1f} s sim time')
                return 'failed'
            time.sleep(0.02)
        return 'ok' if result.result().result.error_code == 0 else 'failed'


class PathRunner(Runner):
    """Runner that empties the node's path queue when a step list ends (ok or not)."""

    def run(self, *args, **kwargs):
        try:
            return super().run(*args, **kwargs)
        finally:
            self.io.n.queue = []


class MoveItGraspingNode(GraspingNode):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if not self.collision:
            raise RuntimeError('planner:=b6 needs the collision check (grasping.collision)')
        self.runner = PathRunner(MoveItRosIo(self), self.cfg['move_time_s'], self.cfg['finger_time_s'],
                                 self.cfg['safety_hold_timeout_s'])
        self.paths = []                            # [(start, goal, record)] of the checked plans of an action
        self.queue = []                            # [(goal, record or None)] per arm step of the running list
        self.planner = self.make_planner()
        self.get_logger().info(f"planner moveit: {self.cfg['moveit']}")

    def make_planner(self):
        from grasping.moveit_planner import MoveItPlanner
        repo = Path(self.get_parameter('repo').value)
        return MoveItPlanner(self.arm, self.collision, self.cfg['moveit'], self.cfg['max_joint_speed_radps'],
                             repo / 'packages' / 'beach_description' / 'moveit')

    def execute_pick(self, goal_handle):
        if not self.busy.locked():
            self.paths = []
        return super().execute_pick(goal_handle)

    def execute_place(self, goal_handle):
        if not self.busy.locked():
            self.paths = []
        return super().execute_place(goal_handle)

    def check(self, plan_name, steps, start, state, until=None):
        """GraspingNode.check with every arm move planned; the paths of a passing list are kept for run()."""
        if plan_name in STRAIGHT_ONLY:
            return super().check(plan_name, steps, start, state, until)
        if until is not None:
            steps = steps[:next(i for i, st in enumerate(steps) if st.phase == until)]
        t = time.monotonic()
        failure, q, end, paths, tried = plan_paths(self.collision, self.planner, steps, start, state)
        if failure is not None:
            if tried:
                self.get_logger().info(f"moveit reject {plan_name} {failure['phase']}: {'; '.join(tried)}")
            self.get_logger().info(f'collision reject {plan_name}: {describe(failure)} '
                                   f'({(time.monotonic() - t) * 1000:.0f} ms)')
            return reason(failure), q, end
        self.paths += [(np.asarray(k[0]) * 1e-4, np.asarray(k[1]) * 1e-4, r) for k, r in paths.items()]
        return None, q, end

    def run(self, goal_handle, steps, result, then=None):
        self.queue, q = self.with_paths(steps, self.start_q())
        if then is None:
            return super().run(goal_handle, steps, result)

        def planned_then():
            more, failure = then()
            if more is not None:
                self.queue, _ = self.with_paths(more, q)
            return more, failure
        return super().run(goal_handle, steps, result, planned_then)

    def with_paths(self, steps, q):
        """([(goal, record or None)] per arm step, end pose). The path of a move from q to a step's goal is
        the latest checked one with that start (1 mrad) and goal (0.1 mrad); a move without one (unchecked)
        runs straight. Every arm step is logged with its planner and B5's minimum distance (B6 rule (h))."""
        q = np.asarray(q, dtype=float)
        out = []
        for st in steps:
            if st.kind != 'arm':
                continue
            qb = np.asarray(st.value, dtype=float)
            rec = next((r for a, b, r in reversed(self.paths)
                        if np.max(np.abs(a - q)) < 1e-3 and np.max(np.abs(b - qb)) < 2e-4), None)
            if rec is None:
                self.get_logger().info(f'path {st.phase}: unplanned (straight)')
            elif rec['points'] is None:
                d, pair, _ = self.collision.min_move_distance(q, qb, rec['state'])
                self.get_logger().info(f"path {st.phase}: scripted, min {d * 1000:.1f} mm ({pair[0]}/{pair[1]}) "
                                       f"(no MoveIt path passed: {'; '.join(rec['tried'])})")
                rec = None
            else:
                d, pair = min_path_distance(self.collision, rec['points'], rec['state'])
                self.get_logger().info(
                    f"path {st.phase}: {rec['planner']} {len(rec['points'])} points, plan {rec['plan_s']:.3f} s, "
                    f"length {path_length(rec['points']):.3f} rad (straight {float(np.abs(qb - q).sum()):.3f}), "
                    f"{rec['times'][-1]:.2f} s, min {d * 1000:.1f} mm ({pair[0]}/{pair[1]})")
            out.append((qb, rec))
            q = qb
        return out, q

    def next_path(self, q):
        """The queued path of the arm move to q (None: straight). A move that is not the head of the queue
        empties it (after a failure the recovery runs straight)."""
        if self.queue and np.max(np.abs(self.queue[0][0] - np.asarray(q, dtype=float))) < 2e-4:
            return self.queue[0][1]
        if self.queue:
            self.get_logger().info('path: not the queued move (straight); queue emptied')
            self.queue = []
        return None

    def path_done(self, r):
        """After a move: ok -> next queued move; failed -> queue emptied; interrupted -> resumes on its path."""
        if r == 'ok':
            self.queue = self.queue[1:]
        elif r != 'interrupted':
            self.queue = []


def main():
    rclpy.init()
    node = MoveItGraspingNode()
    ex = MultiThreadedExecutor()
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
