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
# system: the stub has no bundled ROS (on the GPU host D1-1 tries both)
ros2 launch sim_bridge_isaac isaac.launch.py scene:=$M robot_usd:=/tmp/robot.usda run_dir:=/tmp/run isaac_ros_env:=system \
  > /tmp/launch.log 2>&1 &
L=$!
for _ in $(seq 120); do grep -q 'detached all' /tmp/launch.log && break; sleep 1; done
sleep 3
timeout 120 python3 $D/check_bridge.py --manifest $M --bridge $S/packages/sim_bridge_isaac/config/bridge.yaml \
  --sensors $S/config/sensors.yaml --attach-log /tmp/launch.log --follow-z -1; rc=$?
for n in robot_state_publisher isaac_ground_truth isaac_attach_server isaac_gnss spawner_joint_state_broadcaster; do
  if grep -q "\[$n" /tmp/launch.log; then echo "PASS launched $n"; else echo "FAIL launched $n"; rc=1; fi
done
if grep -q Traceback /tmp/launch.log; then echo 'FAIL traceback in the launch log'; rc=1; else echo 'PASS no traceback'; fi
# stop as the bench's stop_sim.sh does: TERM to every process by PID, the app first (`ros2 launch` itself
# dies on TERM without forwarding it: seen here); the app must still write result.json
A=$(ps -eo pid=,args= | awk '$2 ~ /python3$/ && $3 ~ /app_stub_runner\.py$/ {print $1}' | head -1)
[ -n "$A" ] && kill -TERM "$A" || true
for _ in $(seq 30); do [ -n "$A" ] && kill -0 "$A" 2>/dev/null || break; sleep 1; done
kill -TERM $L 2>/dev/null || true
if python3 -c "import json,sys; d=json.load(open('/tmp/run/app/result.json')); sys.exit(0 if d['ok'] and d['stopped_by'] in ('signal 2', 'signal 15', 'KeyboardInterrupt') else 1)" 2>/dev/null; then
  echo 'PASS app wrote result.json on shutdown'
else
  echo 'FAIL app wrote no result.json on shutdown'; rc=1
fi
[ $rc -ne 0 ] && tail -40 /tmp/launch.log
kill -9 $L 2>/dev/null || true
echo "LAUNCH TEST: $([ $rc -eq 0 ] && echo PASS || echo FAIL)"
exit $rc
