#!/bin/bash
# Inside beach-jazzy-test: copy the repo (no .git, no results) from the read-only /src mount and the pinned
# description repos (/deps, baked into the image) into a workspace, then build what the bridge needs:
# beach_interfaces, sim_bridge_isaac, and for the launch test beach_description + sim_bridge_gazebo (its
# CMake installs files from sim/gazebo/ and config/: it needs the whole tree). Rebuilt from scratch each time.
set -eo pipefail   # no -u: ROS setup files read unset variables
source /opt/ros/jazzy/setup.bash
WS=/ws
rm -rf "$WS" && mkdir -p "$WS/src/beach"
tar -C /src --exclude=./.git --exclude=./.git-private --exclude=./results --exclude='*/__pycache__' -cf - . \
  | tar -C "$WS/src/beach" -xf -
cp -r /deps/quadruped_ros2_control/go2_description "$WS/src/"
cp -r /deps/interbotix_ros_manipulators/interbotix_ros_xsarms/interbotix_xsarm_descriptions "$WS/src/"
cd "$WS"
colcon build --event-handlers console_direct- --cmake-args -DBUILD_TESTING=ON \
  --packages-up-to beach_interfaces sim_bridge_isaac beach_description sim_bridge_gazebo 2>&1 | tail -25
