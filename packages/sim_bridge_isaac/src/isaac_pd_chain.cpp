#include "sim_bridge_isaac/isaac_pd_chain.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "pluginlib/class_list_macros.hpp"

namespace sim_bridge_isaac
{

double hybrid_torque(double effort, double kp, double kd, double q_ref, double dq_ref, double q, double dq)
{
  // gz_quadruped_hardware gz_system.cpp write(): effort + kp (q* - q) + kd (dq* - dq), no clamp
  return effort + kp * (q_ref - q) + kd * (dq_ref - dq);
}

double gazebo_joint_torque(double tau, double dq, double effort_limit, double damping, double friction,
                           double friction_eps)
{
  if (effort_limit >= 0.0) tau = std::clamp(tau, -effort_limit, effort_limit);   // gz-physics infIfNeg
  tau -= damping * dq;
  if (friction > 0.0 && dq != 0.0) {
    const double s = friction_eps > 0.0 ? std::clamp(dq / friction_eps, -1.0, 1.0) : (dq > 0.0 ? 1.0 : -1.0);
    tau -= friction * s;
  }
  return tau;
}

controller_interface::CallbackReturn IsaacPdChain::on_init()
{
  try {
    auto_declare<std::vector<std::string>>("joints", {});
    auto_declare<std::vector<double>>("kp_initial", {});
    auto_declare<std::vector<double>>("kd_initial", {});
    auto_declare<std::vector<double>>("effort_limits", {});   // Gazebo's joint model (D1-2); empty = off
    auto_declare<std::vector<double>>("damping", {});
    auto_declare<std::vector<double>>("friction", {});
    auto_declare<double>("friction_eps", 0.01);
  } catch (const std::exception & e) {
    RCLCPP_ERROR(get_node()->get_logger(), "on_init: %s", e.what());
    return controller_interface::CallbackReturn::ERROR;
  }
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn IsaacPdChain::on_configure(const rclcpp_lifecycle::State &)
{
  joints_ = get_node()->get_parameter("joints").as_string_array();
  kp_initial_ = get_node()->get_parameter("kp_initial").as_double_array();
  kd_initial_ = get_node()->get_parameter("kd_initial").as_double_array();
  if (joints_.empty()) {
    RCLCPP_ERROR(get_node()->get_logger(), "parameter 'joints' is empty");
    return controller_interface::CallbackReturn::ERROR;
  }
  if (kp_initial_.empty()) kp_initial_.assign(joints_.size(), 0.0);
  if (kd_initial_.empty()) kd_initial_.assign(joints_.size(), 0.0);
  if (kp_initial_.size() != joints_.size() || kd_initial_.size() != joints_.size()) {
    RCLCPP_ERROR(get_node()->get_logger(), "kp_initial / kd_initial must have one value per joint (%zu)",
                 joints_.size());
    return controller_interface::CallbackReturn::ERROR;
  }
  effort_limits_ = get_node()->get_parameter("effort_limits").as_double_array();
  damping_ = get_node()->get_parameter("damping").as_double_array();
  friction_ = get_node()->get_parameter("friction").as_double_array();
  friction_eps_ = get_node()->get_parameter("friction_eps").as_double();
  if (effort_limits_.empty()) effort_limits_.assign(joints_.size(), -1.0);
  if (damping_.empty()) damping_.assign(joints_.size(), 0.0);
  if (friction_.empty()) friction_.assign(joints_.size(), 0.0);
  if (effort_limits_.size() != joints_.size() || damping_.size() != joints_.size() ||
      friction_.size() != joints_.size()) {
    RCLCPP_ERROR(get_node()->get_logger(), "effort_limits / damping / friction must have one value per joint (%zu)",
                 joints_.size());
    return controller_interface::CallbackReturn::ERROR;
  }
  reference_interfaces_.assign(joints_.size() * kNumRefs, std::numeric_limits<double>::quiet_NaN());
  reset_references();
  RCLCPP_INFO(get_node()->get_logger(), "configured for %zu joints", joints_.size());
  return controller_interface::CallbackReturn::SUCCESS;
}

void IsaacPdChain::reset_references()
{
  for (size_t i = 0; i < joints_.size(); ++i) {
    ref(i, kPos) = std::numeric_limits<double>::quiet_NaN();   // = hold at activation
    ref(i, kVel) = 0.0;
    ref(i, kEff) = 0.0;
    ref(i, kKp) = kp_initial_[i];
    ref(i, kKd) = kd_initial_[i];
  }
}

controller_interface::InterfaceConfiguration IsaacPdChain::command_interface_configuration() const
{
  controller_interface::InterfaceConfiguration c;
  c.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  for (const auto & j : joints_) c.names.push_back(j + "/effort");
  return c;
}

controller_interface::InterfaceConfiguration IsaacPdChain::state_interface_configuration() const
{
  controller_interface::InterfaceConfiguration c;
  c.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  for (const auto & j : joints_) {               // order: position, velocity per joint
    c.names.push_back(j + "/position");
    c.names.push_back(j + "/velocity");
  }
  return c;
}

std::vector<hardware_interface::CommandInterface> IsaacPdChain::on_export_reference_interfaces()
{
  std::vector<hardware_interface::CommandInterface> out;
  for (size_t i = 0; i < joints_.size(); ++i) {
    for (int r = 0; r < kNumRefs; ++r) {
      out.emplace_back(std::string(get_node()->get_name()) + "/" + joints_[i], kTypes[r],
                       &reference_interfaces_[i * kNumRefs + r]);
    }
  }
  return out;
}

bool IsaacPdChain::on_set_chained_mode(bool) { return true; }

controller_interface::CallbackReturn IsaacPdChain::on_activate(const rclcpp_lifecycle::State &)
{
  reset_references();
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn IsaacPdChain::on_deactivate(const rclcpp_lifecycle::State &)
{
  for (auto & c : command_interfaces_) (void)c.set_value(0.0);
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::return_type IsaacPdChain::update_reference_from_subscribers(
  const rclcpp::Time &, const rclcpp::Duration &)
{
  return controller_interface::return_type::OK;   // references come only from chained controllers
}

controller_interface::return_type IsaacPdChain::update_and_write_commands(
  const rclcpp::Time &, const rclcpp::Duration &)
{
  for (size_t i = 0; i < joints_.size(); ++i) {
    const double q = state_interfaces_[2 * i].get_value();
    const double dq = state_interfaces_[2 * i + 1].get_value();
    if (std::isnan(ref(i, kPos))) ref(i, kPos) = q;   // first cycle without an upstream: hold here
    double tau = hybrid_torque(ref(i, kEff), ref(i, kKp), ref(i, kKd), ref(i, kPos), ref(i, kVel), q, dq);
    tau = gazebo_joint_torque(tau, dq, effort_limits_[i], damping_[i], friction_[i], friction_eps_);
    if (!std::isfinite(tau)) tau = 0.0;
    (void)command_interfaces_[i].set_value(tau);
  }
  return controller_interface::return_type::OK;
}

}  // namespace sim_bridge_isaac

PLUGINLIB_EXPORT_CLASS(sim_bridge_isaac::IsaacPdChain, controller_interface::ChainableControllerInterface)
