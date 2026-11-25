#!/bin/bash
# Inside beach-jazzy-test, after build.sh: the P3 arm probe (sim/isaac/probes/arm_probe.py) against a real JTC on
# mock hardware that tracks perfectly: it must print P3 ARM PASS (the probe's ROS plumbing: action goals, results,
# /joint_states recording, the judge). Mock hardware has no /clock: --wall-time.
set -o pipefail
source /ws/install/setup.bash
D=/src/sim/isaac/tools/jazzy_test
python3 -c "import yaml; yaml.safe_dump({'robot_state_publisher': {'ros__parameters': {'robot_description': open('$D/probe_arm.urdf').read()}}}, open('/tmp/rsp_p.yaml','w'))"
ros2 run robot_state_publisher robot_state_publisher --ros-args --params-file /tmp/rsp_p.yaml > /tmp/rsp_p.log 2>&1 &
RSP=$!
ros2 run controller_manager ros2_control_node --ros-args --params-file $D/probe_arm.yaml > /tmp/cm_p.log 2>&1 &
CM=$!
sleep 3
timeout 60 ros2 run controller_manager spawner joint_state_broadcaster arm_controller -c /controller_manager \
  --switch-timeout 20 --controller-manager-timeout 20 > /tmp/spawn_p.log 2>&1
timeout 180 python3 /src/sim/isaac/probes/arm_probe.py --out /tmp/p3 --joints arm_waist,arm_shoulder --wall-time \
  > /tmp/p3.log 2>&1
rc=$?
cat /tmp/p3.log
python3 -c "import json,sys; d=json.load(open('/tmp/p3/arm_probe.json')); sys.exit(0 if all(v['ok'] for v in d.values()) and len(d)==2 else 1)" \
  && grep -q 'P3 ARM PASS' /tmp/p3.log && [ $rc -eq 0 ] && echo 'PROBE ARM TEST: PASS' || { echo 'PROBE ARM TEST: FAIL'; tail -20 /tmp/cm_p.log; }
# P2 timing probe on the same manager: /joint_states every 1 ms, the 200 Hz controller read as 200 Hz from the
# statistics ratio; and it must FAIL when told to expect 1 kHz
timeout 90 python3 /src/sim/isaac/probes/timing_probe.py --out /tmp/p2 --secs 5 --leg arm_controller --leg-hz 200 \
  --wall-time > /tmp/p2.log 2>&1; rc2=$?
timeout 90 python3 /src/sim/isaac/probes/timing_probe.py --out /tmp/p2b --secs 3 --leg arm_controller --leg-hz 1000 \
  --wall-time > /tmp/p2b.log 2>&1; rc3=$?
tail -2 /tmp/p2.log
[ $rc2 -eq 0 ] && [ $rc3 -ne 0 ] && grep -q '"leg_period_ms": 5' /tmp/p2/timing_probe.json \
  && echo 'PROBE TIMING TEST: PASS' || { echo 'PROBE TIMING TEST: FAIL'; cat /tmp/p2.log /tmp/p2b.log | tail -6; }
# health check: healthy IMU passes, frozen IMU fails (same manager for /joint_states)
for mode in live frozen; do
  python3 $D/fake_imu_gt.py $mode > /dev/null 2>&1 & F=$!
  timeout 90 python3 /src/sim/isaac/tools/health_check.py --secs 4 --wall-time > /tmp/h_$mode.log 2>&1; echo $? > /tmp/h_$mode.rc
  kill $F 2>/dev/null; wait $F 2>/dev/null
done
[ "$(cat /tmp/h_live.rc)" = 0 ] && [ "$(cat /tmp/h_frozen.rc)" = 1 ] && grep -q '"imu_frozen": true' /tmp/h_frozen.log \
  && echo 'HEALTH CHECK TEST: PASS' || { echo 'HEALTH CHECK TEST: FAIL'; cat /tmp/h_live.log /tmp/h_frozen.log; }
kill $CM $RSP 2>/dev/null || true
