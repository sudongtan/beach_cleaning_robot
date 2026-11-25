#!/bin/bash
# Inside beach-jazzy-test, after build.sh (--symlink-install, like the host): a rehearsal of the GPU host for
# D1-2. Runs the real sim/isaac/tools/gpu_session_d1_2.sh (set -u, variants loop, BEACH_BRIDGE_OVERRIDES,
# sim.launch.py sim:=isaac with the adapter, GT localization + mapping, supervisor, stop_sim.sh) against the
# fake Isaac app with Kit-like start-up delays, isaac_ros_env:=bundled (the default) and the robot USD behind
# an extensionless link, as on the host. The fake has no controller manager, so the robot never stands up:
# the walks end with "no stand-up" by design. Checks what broke on the GPU in D1-1 (bugs 3-6, 8): the app runs
# and gets the attach handshake for every run, every variant's overrides reach the app, nothing dies.
set -eo pipefail
source /opt/ros/jazzy/setup.bash; source /ws/install/setup.bash
S=/ws/src/beach
D=$S/sim/isaac/tools/jazzy_test
OUT=/tmp/d1_2; rm -rf $OUT /tmp/d1; mkdir -p $OUT/.done /tmp/d1
export BEACH_REPO=$S BEACH_D0_LAPTOP_DIR=/laptop ISAAC_PYTHON=$D/fake_isaac_python.sh STUB_START_DELAY=40
F=/tmp/isaac-sim; mkdir -p $F/kit/python/bin $F/stub          # a fake Isaac root stop_sim.sh can match
ln -sfn "$(command -v python3)" $F/kit/python/bin/python3; ln -sfn $D/app_stub_runner.py $F/stub/isaac_app.py
export FAKE_ISAAC_ROOT=$F STOP_SIM_ISAAC=$F STOP_SIM_WS=/ws/install
date -u +%FT%TZ > $OUT/.done/build                       # the workspace is built by build.sh
python3 -c "
import sys; sys.path.insert(0, '$S/sim/isaac'); sys.path.insert(0, '$D')
import robot_model, check_app_stub
c = robot_model.load_robot_cfg(); u = robot_model.Urdf(robot_model.laptop_dir(c) / c['urdf_import']['urdf'])
check_app_stub.standin_robot('/tmp/d1/robot.usda', u)"
ln -sfn /tmp/d1/robot.usda /tmp/d1/robot_usd              # as gpu_session_d1.sh links it (D1-1 bug 5)
# (the fake stack never stands up, so no tool and no health check run here; the health check itself is tested
#  against a real ros2_control manager in run_probe_test.sh)
REPO=$S WS=/ws ROBOT_USD=/tmp/d1/robot_usd STANDUP_WAIT_S=90 SEED=3 HEALTH_MAX_WALL=20 \
  VARIANTS='default={}|no_joint_model={"controllers":{"gazebo_joint_model":false}}' \
  timeout 1500 bash $S/sim/isaac/tools/gpu_session_d1_2.sh $OUT > /tmp/rehearsal.log 2>&1 || true
rc=0
chk() { if eval "$2"; then echo "PASS $1"; else echo "FAIL $1"; rc=1; fi; }
for run in walk_seed3_default walk_seed3_no_joint_model attach_seed3_chain; do
  d=$OUT/$run
  chk "$run: step ran" "grep -q 'step: $run' $OUT/session.log"
  chk "$run: app started and stepped" "grep -q 'isaac_app: stepping' $d/launch.log"
  chk "$run: attach handshake (Kit-like start-up)" "grep -q 'detached all' $d/launch.log"
  chk "$run: adapter started" "grep -q 'legubiao_adapter' $d/launch.log"
  chk "$run: supervisor started" "grep -q 'safety_supervisor' $d/launch.log"
  chk "$run: no traceback before the stop" "awk '/^=== stop_sim/{exit} /Traceback/{f=1} END{exit f}' $d/launch.log"
  chk "$run: app stopped and wrote result.json" "python3 -c \"import json; json.load(open('$d/run/app/result.json'))\""
done
chk "overrides reached the app" "python3 -c \"import json,sys; d=json.load(open('$OUT/walk_seed3_no_joint_model/run/app/result.json')); sys.exit(0 if d.get('bridge_overrides') == {'controllers': {'gazebo_joint_model': False}} else 1)\""
chk "default run without overrides" "python3 -c \"import json,sys; d=json.load(open('$OUT/walk_seed3_default/run/app/result.json')); sys.exit(0 if d.get('bridge_overrides') is None else 1)\""
chk "no unbound variable" "! grep -q 'unbound variable' /tmp/rehearsal.log $OUT/*/launch.log"
chk "session finished" "grep -q '=== .* done' $OUT/session.log"
# D1-3: two stacks in parallel, each stopped on its own domain (parallel_rtf.sh)
REPO=$S WS=/ws ROBOT_USD=/tmp/d1/robot_usd STUB_START_DELAY=10 START_WAIT_S=240 \
  timeout 600 bash $S/sim/isaac/tools/parallel_rtf.sh 2 /tmp/par2 20 > /tmp/par2.log 2>&1 || true
chk "parallel: both stacks stepping" "grep -q 'stacks stepping: 2 / 2' /tmp/par2.log"
chk "parallel: an RTF per stack" "[ \$(grep -c 'RTF over the window 0\\.[5-9]\\|RTF over the window 1' /tmp/par2.log) -eq 2 ]"
chk "parallel: each stop leaves nothing" "[ \$(grep -c '^remaining: 0' /tmp/par2.log) -eq 2 ]"
chk "parallel: own domains" "grep -q 'domain 81' /tmp/par2.log && grep -q 'domain 82' /tmp/par2.log"
[ $rc -ne 0 ] && { cat /tmp/par2.log; tail -30 /tmp/rehearsal.log; for f in $OUT/*/launch.log; do echo "== $f"; grep -E 'ERROR|Error|Traceback' $f | head -8; done; }
echo "REHEARSAL TEST: $([ $rc -eq 0 ] && echo PASS || echo FAIL)"
exit $rc
