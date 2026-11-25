#!/bin/bash
# All ROS-side tests of sim_bridge_isaac in the Jazzy container (D1 brief §7). From the repo root:
#   docker build -t beach-jazzy-test sim/isaac/tools/jazzy_test
#   docker run --rm -v "$PWD":/src:ro -v ~/d0_from_laptop:/laptop:ro beach-jazzy-test \
#     bash /src/sim/isaac/tools/jazzy_test/run_all.sh
# Each test runs in its own ROS domain: `ros2 run` leaves its child nodes behind when killed.
set -o pipefail
D=/src/sim/isaac/tools/jazzy_test
bash $D/build.sh > /tmp/build.log 2>&1 || { tail -30 /tmp/build.log; exit 1; }
source /ws/install/setup.bash
(cd /ws && colcon test --packages-select sim_bridge_isaac > /dev/null 2>&1; colcon test-result --verbose | tail -1)
ROS_DOMAIN_ID=11 bash $D/run_chain_test.sh | grep -E 'TEST|FAIL'
ROS_DOMAIN_ID=12 bash $D/run_bridge_test.sh | grep -E 'TEST|FAIL'
ROS_DOMAIN_ID=15 bash $D/run_probe_test.sh | grep -E 'TEST'
if [ -d /laptop ]; then
  rm -rf /tmp/repo && cp -r /src /tmp/repo
  (cd /tmp/repo && ROS_DOMAIN_ID=13 python3 sim/isaac/tools/jazzy_test/check_app_stub.py --laptop /laptop | grep -E 'TEST|FAIL')
  ROS_DOMAIN_ID=14 bash /ws/src/beach/sim/isaac/tools/jazzy_test/run_launch_test.sh | grep -E 'TEST|FAIL'
  bash /ws/src/beach/sim/isaac/tools/jazzy_test/run_rehearsal_test.sh | grep -E 'TEST|FAIL'   # ~10 min: the host rehearsal (D1-2)
else
  echo 'APP STUB TEST, LAUNCH TEST, REHEARSAL TEST: SKIPPED (mount ~/d0_from_laptop at /laptop)'
fi
