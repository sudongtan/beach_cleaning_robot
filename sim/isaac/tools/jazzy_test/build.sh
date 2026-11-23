#!/bin/bash
# Inside beach-jazzy-test: copy the needed packages from the read-only /src mount into a workspace and
# build them (beach_interfaces, sim_bridge_isaac). Restartable: the workspace is rebuilt from scratch.
set -eo pipefail   # no -u: ROS setup files read unset variables
source /opt/ros/jazzy/setup.bash
WS=/ws
rm -rf "$WS" && mkdir -p "$WS/src"
for p in beach_interfaces sim_bridge_isaac; do cp -r "/src/packages/$p" "$WS/src/"; done
cd "$WS"
colcon build --event-handlers console_direct- --cmake-args -DBUILD_TESTING=ON 2>&1 | tail -25
