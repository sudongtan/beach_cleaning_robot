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
  // gz_quadruped_hardware applies no limit itself (the physics does: GazeboJointTorque below)
  EXPECT_DOUBLE_EQ(hybrid_torque(0.0, 1000.0, 0.0, 1.0, 0.0, 0.0, 0.0), 1000.0);
}

// D1-2: what Gazebo (gz-physics 7 + DART 6.13) does with the PD torque: DART setCommand clips a FORCE
// command to the URDF effort limit (infinite if negative), then adds joint damping (-d dq) and Coulomb
// friction (a constraint of at most f against the motion) on top, unclipped.
TEST(GazeboJointTorque, ClipThenDampingAndFriction)
{
  using sim_bridge_isaac::gazebo_joint_torque;
  EXPECT_DOUBLE_EQ(gazebo_joint_torque(54.0, 0.0, 35.55, 0.0, 0.0, 0.01), 35.55);     // clip
  EXPECT_DOUBLE_EQ(gazebo_joint_torque(-54.0, 0.0, 35.55, 0.0, 0.0, 0.01), -35.55);
  EXPECT_DOUBLE_EQ(gazebo_joint_torque(54.0, 0.0, -1.0, 0.0, 0.0, 0.01), 54.0);       // negative limit: none
  EXPECT_DOUBLE_EQ(gazebo_joint_torque(10.0, 2.0, 23.7, 0.1, 0.0, 0.01), 10.0 - 0.2); // damping after clip
  EXPECT_DOUBLE_EQ(gazebo_joint_torque(30.0, 2.0, 23.7, 0.1, 0.2, 0.01), 23.7 - 0.2 - 0.2);   // not re-clipped
  EXPECT_DOUBLE_EQ(gazebo_joint_torque(0.0, -5.0, 23.7, 0.0, 0.2, 0.01), 0.2);        // friction opposes motion
  EXPECT_NEAR(gazebo_joint_torque(0.0, 0.005, 23.7, 0.0, 0.2, 0.01), -0.1, 1e-12);    // smooth near 0 (explicit step)
  EXPECT_DOUBLE_EQ(gazebo_joint_torque(0.0, 0.0, 23.7, 0.0, 0.2, 0.01), 0.0);         // none at rest (as DART)
  EXPECT_DOUBLE_EQ(gazebo_joint_torque(7.0, 3.0, 23.7, 0.0, 0.0, 0.01), 7.0);         // all off = unchanged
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
