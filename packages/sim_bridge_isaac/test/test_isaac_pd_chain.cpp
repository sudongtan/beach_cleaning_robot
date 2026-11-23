// isaac_pd_chain: the torque formula equals Gazebo's (gz_quadruped_hardware gz_system.cpp write()).
// Chaining with the real controller manager is tested in sim/isaac/tools/jazzy_test/check_chain.py.
#include <gtest/gtest.h>

#include <cmath>

#include "sim_bridge_isaac/isaac_pd_chain.hpp"

using sim_bridge_isaac::hybrid_torque;

TEST(HybridTorque, GazeboFormula)
{
  // tau = effort + kp (q* - q) + kd (dq* - dq)
  EXPECT_NEAR(hybrid_torque(0.0, 20.0, 0.5, 0.5, 0.0, 0.3, 0.0), 20.0 * 0.2, 1e-12);
  EXPECT_DOUBLE_EQ(hybrid_torque(1.5, 0.0, 0.0, 9.0, 9.0, 0.0, 0.0), 1.5);           // pure effort
  EXPECT_DOUBLE_EQ(hybrid_torque(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -2.0), 2.0);          // StatePassive: kd 1
  EXPECT_NEAR(hybrid_torque(0.2, 80.0, 3.5, 1.0, 0.1, 1.1, -0.3), 0.2 - 8.0 + 3.5 * 0.4, 1e-12);
}

TEST(HybridTorque, NoClamp)
{
  // Gazebo applies no torque limit in the hardware (the policy config's torque_limits are unused)
  EXPECT_DOUBLE_EQ(hybrid_torque(0.0, 1000.0, 0.0, 1.0, 0.0, 0.0, 0.0), 1000.0);
}

TEST(IsaacPdChain, ReferenceNamesAndOrder)
{
  // legubiao's controller and JTC look the reference up by <chain>/<joint>/<type>
  const char * const * t = sim_bridge_isaac::IsaacPdChain::kTypes;
  EXPECT_STREQ(t[sim_bridge_isaac::IsaacPdChain::kPos], "position");
  EXPECT_STREQ(t[sim_bridge_isaac::IsaacPdChain::kVel], "velocity");
  EXPECT_STREQ(t[sim_bridge_isaac::IsaacPdChain::kEff], "effort");
  EXPECT_STREQ(t[sim_bridge_isaac::IsaacPdChain::kKp], "kp");
  EXPECT_STREQ(t[sim_bridge_isaac::IsaacPdChain::kKd], "kd");
}
