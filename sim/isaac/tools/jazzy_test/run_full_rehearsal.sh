#!/bin/bash
# Mac, repo root (after make_full_image.sh): the D1-3 session script (gpu_session_d1_3.sh) in beach-jazzy-full,
# against the fake Isaac: the bench runner with `make run SIM=isaac` (the whole skeleton: Nav2, task, world
# model, grasping, recorder) on dev scene 101, then 2 stacks in parallel. The fake has no controller manager,
# so the robot never stands up and the runner ends the run with startup_failed after bench.yaml startup_s:
# by design. What this checks is everything up to that: the skeleton starts under sim:=isaac without errors.
#   docker run --rm -v "$PWD":/src:ro -v ~/d0_from_laptop:/laptop:ro beach-jazzy-full \
#     bash /src/sim/isaac/tools/jazzy_test/run_full_rehearsal.sh            (~15 min)
# PATCH=notes/briefs/D1_q10.patch: applied to the container's copy only (a patch the user hasn't approved yet);
# STARTUP_S=N: bench.yaml limits_by_sim.isaac.startup_s in the copy (the fake never stands up: every run waits the full
# startup_s, twice with the infra retry; the patch's 900 s would not fit the rehearsal's timeout). Both logged.
set -eo pipefail
tar -C /src --exclude=./.git --exclude=./.git-private --exclude=./results --exclude='*/__pycache__' -cf - . \
  | tar -C /workspace/beach -xf -                                # the current code (the image has an older copy)
if [ -n "${PATCH:-}" ]; then
  (cd /workspace/beach && patch -p1 --forward < "/src/$PATCH") || { echo "FULL REHEARSAL: FAIL (patch $PATCH)"; exit 1; }
  echo "rehearsal: $PATCH applied to the container copy"
fi
if [ -n "${STARTUP_S:-}" ]; then
  sed -i "/^    isaac:/,/^  [a-z]/ s/^\(      startup_s:\) *[0-9]*/\1 $STARTUP_S/" /workspace/beach/bench/bench.yaml
  grep -q "startup_s: $STARTUP_S" /workspace/beach/bench/bench.yaml || { echo "FULL REHEARSAL: FAIL (STARTUP_S)"; exit 1; }
  echo "rehearsal: bench.yaml limits_by_sim.isaac.startup_s = $STARTUP_S in the container copy"
fi
source /opt/ros/jazzy/setup.bash
(cd /workspace/ros2_ws && colcon build --symlink-install --event-handlers console_direct- > /tmp/build.log 2>&1) \
  || { tail -20 /tmp/build.log; echo 'FULL REHEARSAL: FAIL (build)'; exit 1; }
source /workspace/ros2_ws/install/setup.bash
S=/workspace/beach
D=$S/sim/isaac/tools/jazzy_test
export BEACH_REPO=$S BEACH_D0_LAPTOP_DIR=/laptop ISAAC_PYTHON=$D/fake_isaac_python.sh STUB_START_DELAY=30
F=/tmp/isaac-sim; mkdir -p $F/kit/python/bin $F/stub /workspace/d1
ln -sfn "$(command -v python3)" $F/kit/python/bin/python3; ln -sfn $D/app_stub_runner.py $F/stub/isaac_app.py
export FAKE_ISAAC_ROOT=$F STOP_SIM_ISAAC=$F                    # STOP_SIM_WS: the host default /workspace/ros2_ws
python3 -c "
import sys; sys.path.insert(0, '$S/sim/isaac'); sys.path.insert(0, '$D')
import robot_model, check_app_stub
c = robot_model.load_robot_cfg(); u = robot_model.Urdf(robot_model.laptop_dir(c) / c['urdf_import']['urdf'])
check_app_stub.standin_robot('/workspace/d1/robot.usda', u)"
ln -sfn /workspace/d1/robot.usda /workspace/d1/robot_usd
OUT=/workspace/d1_3; rm -rf $OUT; mkdir -p $OUT/.done; date -u +%FT%TZ > $OUT/.done/build
REPO=$S WS=/workspace/ros2_ws SEEDS=101 SIM_CAP=60 PAR=2 WINDOW_S=20 \
  timeout 2400 bash $S/sim/isaac/tools/gpu_session_d1_3.sh $OUT > /tmp/full.log 2>&1 || true
rc=0
chk() { if eval "$2"; then echo "PASS $1"; else echo "FAIL $1"; rc=1; fi; }
J=$S/results/runs/d1_3_dev_s101.json
chk "runner wrote the run JSON" "[ -f $J ]"
chk "ended at the stand-up wait (no controller manager in the fake)" \
  "python3 -c \"import json,sys; d=json.load(open('$J')); sys.exit(0 if d['end_reason']=='startup_failed' and 'stand-up done' in d['end_detail'] else 1)\""
L=$S/$(python3 -c "import json; print(json.load(open('$J'))['log_dir'])" 2>/dev/null)/launch.log   # the last attempt
echo "launch log: $L"
for n in isaac_app isaac_ground_truth isaac_attach_server legubiao_adapter safety_supervisor controller_server \
         planner_server bt_navigator task world_model grasping; do
  chk "skeleton: $n started" "grep -q '\[$n' $L || grep -q '$n' $L"
done
chk "attach handshake" "grep -q 'detached all' $L"
chk "no traceback / Error 1 / died before the stop" "! grep -E 'Traceback|Error 1|process has died' $L | grep -v -E 'spawner|ros2 control' | grep -q ."
chk "parallel: 2 stacks stepping" "grep -q 'stacks stepping: 2 / 2' /tmp/full.log"
chk "session finished" "grep -q '=== .* done' $OUT/session.log"
[ $rc -ne 0 ] && { tail -25 /tmp/full.log; grep -E 'Traceback|Error|died' "$L" | head -20; }
if [ $rc -ne 0 ]; then    # self-documenting (debug_notes.md "Full rehearsal intermittently loses ..."): 2 of 6 runs failed
  echo "--- evidence: the failing attempt ($L) and the run's attempts"
  python3 -c "import json; d=json.load(open('$J')); print('attempts', d.get('infra_attempts'), 'end', d.get('end_reason'), d.get('wall_s'))" 2>/dev/null
  grep -nE "process started|process has died|supervisor|attach_server|Traceback|Error|exit code" "$L" 2>/dev/null | grep -v OmniHub | head -60
  echo "--- previous attempt"
  for P in $(ls -d $S/results/bench/d1_3_dev/*/ 2>/dev/null | head -n -1); do
    grep -nE "process has died|supervisor.*started|detached all|Traceback" "$P/launch.log" | head -15; done
fi
echo "FULL REHEARSAL: $([ $rc -eq 0 ] && echo PASS || echo FAIL)"
exit $rc
