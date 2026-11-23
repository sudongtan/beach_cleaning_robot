#!/usr/bin/env python3
"""ROS-side check of isaac_pd_chain in a real Jazzy controller manager (D1 §7, decisions 2026-11-23).

Mock hardware mirrors each effort command into the effort state, so /joint_states effort = the torque
the chain wrote. Checks: (1) everything activates in chained mode; (2) arm hold at activation:
effort 0; (3) the legubiao stand-in's five values give Gazebo's formula; (4) a JTC goal through
command_joints makes the arm torque kp (q* - q) + kd (dq* - dq) with the arm's initial gains.
Run by run_tests.sh after ros2_control_node + spawners are up. Exit 0 = pass.
"""
import sys
import time

import rclpy
from builtin_interfaces.msg import Duration
from controller_manager_msgs.srv import ListControllers
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


class Check(Node):
    def __init__(self):
        super().__init__('chain_check')
        self.js = None
        self.create_subscription(JointState, '/joint_states', self.on_js, 10)
        self.pub_leg = self.create_publisher(Float64MultiArray, '/leg_standin/commands', 10)
        self.pub_arm = self.create_publisher(JointTrajectory, '/arm_controller/joint_trajectory', 10)
        self.cli = self.create_client(ListControllers, '/controller_manager/list_controllers')

    def on_js(self, m):
        self.js = dict(zip(m.name, m.effort))

    def spin_for(self, s):
        end = time.time() + s
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def controllers(self):
        self.cli.wait_for_service(10.0)
        f = self.cli.call_async(ListControllers.Request())
        rclpy.spin_until_future_complete(self, f, timeout_sec=10.0)
        return {c.name: (c.state, c.is_chained) for c in f.result().controller}


def main():
    rclpy.init()
    n = Check()
    fails = []

    def check(name, ok, detail=''):
        print(('PASS ' if ok else 'FAIL ') + name + (f': {detail}' if detail else ''), flush=True)
        if not ok:
            fails.append(name)

    n.spin_for(2.0)
    c = n.controllers()
    check('all active', all(c.get(k, ('', 0))[0] == 'active' for k in
                            ('joint_state_broadcaster', 'isaac_pd_chain', 'leg_standin', 'arm_controller')), str(c))
    check('chain in chained mode', c.get('isaac_pd_chain', ('', False))[1] is True, str(c.get('isaac_pd_chain')))
    check('arm holds at activation', n.js is not None and abs(n.js['arm_waist']) < 1e-6, str(n.js))

    # legubiao StateRL writes [tau, q, dq, kp, kd] = [0, q*, 0, 20, 0.5]; the stand-in's order is the yaml's
    # interface_names: effort, position, velocity, kp, kd. q = 0.3 (mock), dq = 0.
    n.pub_leg.publish(Float64MultiArray(data=[1.0, 0.5, 0.2, 20.0, 0.5]))
    n.spin_for(1.0)
    want = 1.0 + 20.0 * (0.5 - 0.3) + 0.5 * (0.2 - 0.0)
    check('leg torque = Gazebo formula', n.js is not None and abs(n.js['FR_hip_joint'] - want) < 1e-9,
          f"{n.js and n.js['FR_hip_joint']} vs {want}")

    # JTC through command_joints: goal 0.6 at t = 1 s from q = 0.1 (the mock doesn't move); after the
    # end the reference is 0.6, velocity 0 -> 300 * 0.5 = 150
    t = JointTrajectory(joint_names=['arm_waist'])
    t.points = [JointTrajectoryPoint(positions=[0.6], velocities=[0.0], time_from_start=Duration(sec=1))]
    n.pub_arm.publish(t)
    n.spin_for(2.0)
    check('arm torque through JTC chain', n.js is not None and abs(n.js['arm_waist'] - 150.0) < 1e-6,
          f"{n.js and n.js['arm_waist']} vs 150.0")
    n.destroy_node()
    rclpy.shutdown()
    print('CHAIN TEST: ' + ('PASS' if not fails else 'FAIL ' + ', '.join(fails)), flush=True)
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
