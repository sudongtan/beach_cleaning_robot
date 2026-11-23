#!/bin/bash
# Inside beach-jazzy-test, after build.sh: ros2_control_node on mock hardware + the chain test.
set -eo pipefail
source /ws/install/setup.bash
D=/src/sim/isaac/tools/jazzy_test
# the manager reads /robot_description from robot_state_publisher (Jazzy; as the real launch)
python3 -c "import yaml,sys; yaml.safe_dump({'robot_state_publisher': {'ros__parameters': {'robot_description': open('$D/check_chain.urdf').read()}}}, open('/tmp/rsp.yaml','w'))"
ros2 run robot_state_publisher robot_state_publisher --ros-args --params-file /tmp/rsp.yaml > /tmp/rsp.log 2>&1 &
RSP=$!
ros2 run controller_manager ros2_control_node --ros-args --params-file $D/check_chain.yaml > /tmp/cm.log 2>&1 &
CM=$!
sleep 3
sp() { timeout 60 ros2 run controller_manager spawner "$@" -c /controller_manager --switch-timeout 20 \
         --controller-manager-timeout 20 >> /tmp/spawn.log 2>&1; }
sp joint_state_broadcaster
sp isaac_pd_chain            # a chained controller first, then its users
sp leg_standin arm_controller
timeout 120 python3 $D/check_chain.py; rc=$?
[ $rc -ne 0 ] && { echo '--- cm.log'; tail -30 /tmp/cm.log; echo '--- spawn.log'; tail -20 /tmp/spawn.log; }
kill $CM $RSP 2>/dev/null || true
exit $rc
