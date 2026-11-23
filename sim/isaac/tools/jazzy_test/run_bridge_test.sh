#!/bin/bash
# Inside beach-jazzy-test, after build.sh: the bridge's ROS-side nodes against the fake Isaac.
# Needs sim/gazebo/worlds/generated/scene_3.manifest.yaml (python sim/gazebo/load_scene.py --seed 3).
set -eo pipefail
source /ws/install/setup.bash
S=/src
D=$S/sim/isaac/tools/jazzy_test
M=$S/sim/gazebo/worlds/generated/scene_3.manifest.yaml
B=$S/packages/sim_bridge_isaac/config/bridge.yaml
SEN=$S/config/sensors.yaml
cd /tmp
python3 $D/fake_isaac.py --manifest $M --bridge $B --sensors $SEN > /tmp/fake.log 2>&1 & P1=$!
ros2 run sim_bridge_isaac isaac_ground_truth.py --gazebo-ground-truth $S/packages/sim_bridge_gazebo/scripts/ground_truth.py \
  --ros-args -p manifest:=$M > /tmp/gt.log 2>&1 & P2=$!
ros2 run sim_bridge_isaac isaac_attach_server.py --ros-args -p manifest:=$M > /tmp/attach.log 2>&1 & P3=$!
ros2 run sim_bridge_isaac isaac_gnss.py --ros-args -p sensors_file:=$SEN -p scenes_file:=$S/bench/scenes.yaml \
  -p seed:=3 -p "gnss_offset_xyz:=[0.0,0.0,0.1]" > /tmp/gnss.log 2>&1 & P4=$!
sleep 4
timeout 120 python3 $D/check_bridge.py --manifest $M --bridge $B --sensors $SEN --attach-log /tmp/attach.log; rc=$?
if [ $rc -ne 0 ]; then for f in fake gt attach gnss; do echo "--- $f.log"; tail -15 /tmp/$f.log; done; fi
kill $P1 $P2 $P3 $P4 2>/dev/null || true
exit $rc
