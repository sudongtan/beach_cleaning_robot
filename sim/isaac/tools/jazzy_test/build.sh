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
cp -r /deps/quadruped_ros2_control/commands/control_input_msgs "$WS/src/" 2>/dev/null || true   # locomotion adapter
cd "$WS"
# --symlink-install like the GPU host (setup_ros_host.sh): D1-1 bug 4 (scripts without +x) only shows with it.
# bringup + locomotion + safety + localization + mapping: the D1-2 walk stack for the host rehearsal.
colcon build --symlink-install --event-handlers console_direct- --cmake-args -DBUILD_TESTING=ON \
  --packages-up-to beach_interfaces sim_bridge_isaac beach_description sim_bridge_gazebo \
  control_input_msgs locomotion bringup safety localization mapping 2>&1 | tail -25
