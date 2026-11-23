#!/bin/bash
# All ROS-side tests of sim_bridge_isaac in the Jazzy container (D1 brief §7). From the repo root:
#   docker build -t beach-jazzy-test sim/isaac/tools/jazzy_test
#   docker run --rm -v "$PWD":/src:ro beach-jazzy-test bash /src/sim/isaac/tools/jazzy_test/run_all.sh
set -eo pipefail
D=/src/sim/isaac/tools/jazzy_test
bash $D/build.sh > /tmp/build.log 2>&1 || { tail -30 /tmp/build.log; exit 1; }
source /ws/install/setup.bash
(cd /ws && colcon test --packages-select sim_bridge_isaac > /dev/null 2>&1; colcon test-result --verbose | tail -3)
bash $D/run_chain_test.sh | grep -E 'TEST|FAIL'
bash $D/run_bridge_test.sh | grep -E 'TEST|FAIL'
