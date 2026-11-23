// Chainable joint-PD controller for Isaac Sim's in-process ros2_control (D1, decisions 2026-11-23).
//
// Isaac 6.2's injected hardware (isaacsim.ros2.control IsaacSimSystem) exports position / velocity /
// effort and allows ONE command interface per joint. Our controllers need more: legubiao's
// rl_quadruped_controller writes effort, position, velocity, kp and kd for every leg joint, and the
// arm / gripper JTCs write position and velocity. This controller exports those five per joint as
// reference interfaces (<controller>/<joint>/<type>) and writes only <joint>/effort to the hardware,
// with Gazebo's hybrid formula (gz_quadruped_hardware gz_system.cpp write(), quadruped_ros2_control
// 4dfc15e), no clamp:
//
//     tau = effort + kp * (position - q) + kd * (velocity - dq)
//
// Parameters:
//   joints      [string]  joints handled (each needs <joint>/effort command, position + velocity states)
//   kp_initial  [double]  per joint, the reference kp until an upstream controller writes one
//   kd_initial  [double]  per joint (Gazebo: the URDF's kp/kd initial_value; legs 0, arm arm_gains.yaml)
// A position reference that is NaN (none written yet) holds the joint where it is at activation.
#pragma once

#include <string>
#include <vector>

#include "controller_interface/chainable_controller_interface.hpp"

namespace sim_bridge_isaac
{

// One joint's torque (testable without ros2_control).
double hybrid_torque(double effort, double kp, double kd, double q_ref, double dq_ref, double q, double dq);
// What Gazebo's physics does with that torque (D1-2, gz-physics 7 dartsim + DART 6.13 source): clip to
// +-effort_limit (none if negative), then add joint damping -damping*dq and Coulomb friction (DART: a
// constraint of at most `friction` against the motion; here explicit, smoothed over |dq| < friction_eps).
double gazebo_joint_torque(double tau, double dq, double effort_limit, double damping, double friction,
                           double friction_eps);

class IsaacPdChain : public controller_interface::ChainableControllerInterface
{
public:
  static constexpr const char * kTypes[5] = {"position", "velocity", "effort", "kp", "kd"};
  enum Ref { kPos = 0, kVel = 1, kEff = 2, kKp = 3, kKd = 4, kNumRefs = 5 };

  controller_interface::CallbackReturn on_init() override;
  controller_interface::InterfaceConfiguration command_interface_configuration() const override;
  controller_interface::InterfaceConfiguration state_interface_configuration() const override;
  controller_interface::CallbackReturn on_configure(const rclcpp_lifecycle::State & previous_state) override;
  controller_interface::CallbackReturn on_activate(const rclcpp_lifecycle::State & previous_state) override;
  controller_interface::CallbackReturn on_deactivate(const rclcpp_lifecycle::State & previous_state) override;

protected:
  std::vector<hardware_interface::CommandInterface> on_export_reference_interfaces() override;
  bool on_set_chained_mode(bool chained_mode) override;
  controller_interface::return_type update_reference_from_subscribers(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;
  controller_interface::return_type update_and_write_commands(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;

private:
  double & ref(size_t joint, Ref r) { return reference_interfaces_[joint * kNumRefs + r]; }
  void reset_references();

  std::vector<std::string> joints_;
  std::vector<double> kp_initial_, kd_initial_;
  std::vector<double> effort_limits_, damping_, friction_;   // empty = off (D1-2)
  double friction_eps_ = 0.01;
};

}  // namespace sim_bridge_isaac
