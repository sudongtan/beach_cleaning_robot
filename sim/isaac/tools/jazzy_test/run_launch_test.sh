#!/bin/bash
# Inside beach-jazzy-test, after build.sh: `ros2 launch sim_bridge_isaac isaac.launch.py` for seed 3 with the
# stub Isaac app (fake_isaac_python.sh) and a stand-in robot, then the bridge contract test against it.
set -eo pipefail
source /ws/install/setup.bash
S=/ws/src/beach
D=$S/sim/isaac/tools/jazzy_test
M=$S/sim/gazebo/worlds/generated/scene_3.manifest.yaml
export BEACH_REPO=$S BEACH_D0_LAPTOP_DIR=/laptop ISAAC_PYTHON=$D/fake_isaac_python.sh
python3 -c "
import sys; sys.path.insert(0, '$S/sim/isaac'); sys.path.insert(0, '$D')
import robot_model, check_app_stub
c = robot_model.load_robot_cfg(); u = robot_model.Urdf(robot_model.laptop_dir(c) / c['urdf_import']['urdf'])
check_app_stub.standin_robot('/tmp/robot.usda', u)"
cd /tmp
ros2 launch sim_bridge_isaac isaac.launch.py scene:=$M robot_usd:=/tmp/robot.usda run_dir:=/tmp/run > /tmp/launch.log 2>&1 &
L=$!
for _ in $(seq 120); do grep -q 'detached all' /tmp/launch.log && break; sleep 1; done
sleep 3
timeout 120 python3 $D/check_bridge.py --manifest $M --bridge $S/packages/sim_bridge_isaac/config/bridge.yaml \
  --sensors $S/config/sensors.yaml --attach-log /tmp/launch.log --follow-z -1; rc=$?
for n in robot_state_publisher isaac_ground_truth isaac_attach_server isaac_gnss spawner_joint_state_broadcaster; do
  if grep -q "\[$n" /tmp/launch.log; then echo "PASS launched $n"; else echo "FAIL launched $n"; rc=1; fi
done
if grep -q Traceback /tmp/launch.log; then echo 'FAIL traceback in the launch log'; rc=1; else echo 'PASS no traceback'; fi
[ $rc -ne 0 ] && tail -40 /tmp/launch.log
kill -INT $L 2>/dev/null; sleep 3; kill -9 $L 2>/dev/null || true
echo "LAUNCH TEST: $([ $rc -eq 0 ] && echo PASS || echo FAIL)"
exit $rc
