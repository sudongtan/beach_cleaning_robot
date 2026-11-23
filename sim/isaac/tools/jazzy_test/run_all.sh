#!/bin/bash
# All ROS-side tests of sim_bridge_isaac in the Jazzy container (D1 brief §7). From the repo root:
#   docker build -t beach-jazzy-test sim/isaac/tools/jazzy_test
#   docker run --rm -v "$PWD":/src:ro -v ~/d0_from_laptop:/laptop:ro beach-jazzy-test \
#     bash /src/sim/isaac/tools/jazzy_test/run_all.sh
set -eo pipefail
D=/src/sim/isaac/tools/jazzy_test
bash $D/build.sh > /tmp/build.log 2>&1 || { tail -30 /tmp/build.log; exit 1; }
source /ws/install/setup.bash
(cd /ws && colcon test --packages-select sim_bridge_isaac > /dev/null 2>&1; colcon test-result --verbose | tail -3)
bash $D/run_chain_test.sh | grep -E 'TEST|FAIL'
bash $D/run_bridge_test.sh | grep -E 'TEST|FAIL'
# the app on stub Isaac (needs ~/d0_from_laptop mounted at /laptop: -v ~/d0_from_laptop:/laptop:ro)
if [ -d /laptop ]; then
  rm -rf /tmp/repo && cp -r /src /tmp/repo
  (cd /tmp/repo && python3 sim/isaac/tools/jazzy_test/check_app_stub.py --laptop /laptop | grep -E 'TEST|FAIL')
else
  echo 'APP STUB TEST: SKIPPED (mount ~/d0_from_laptop at /laptop)'
fi
