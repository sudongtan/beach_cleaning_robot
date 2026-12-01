#!/bin/bash
# Mac, repo root (after make_full_image.sh): the D1 demo session script (gpu_session_demo.sh, D1_demo.md §3.5) in
# beach-jazzy-full against the fake Isaac, as run_full_rehearsal.sh does for gpu_session_d1_3.sh: P0 pre-marked (it
# needs a GPU), then the measured run (seed 3) and the video run through the bench runner with `make run SIM=isaac`.
# The fake never stands up, so every run ends startup_failed after startup_s: by design. What this checks: the demo
# script's calls, question 10's limits reaching the runner (run JSON `limits`), the frames overrides reaching the app's
# launch, the skeleton starting, the tarball.
#   docker run --rm -v "$PWD":/src:ro -v ~/d0_from_laptop:/laptop:ro beach-jazzy-full \
#     bash /src/sim/isaac/tools/jazzy_test/run_demo_rehearsal.sh              (~15 min)
# The q10 patch is applied to the container copy only, Isaac's startup_s set to STARTUP_S (120) there (logged).
set -eo pipefail
tar -C /src --exclude=./.git --exclude=./.git-private --exclude=./results --exclude='*/__pycache__' -cf - . \
  | tar -C /workspace/beach -xf -
S=/workspace/beach
if ! grep -q '^ *limits_by_sim:' $S/bench/bench.yaml; then
  (cd $S && patch -p1 --forward < /src/notes/briefs/D1_q10.patch) || { echo "DEMO REHEARSAL: FAIL (patch)"; exit 1; }
  echo "rehearsal: notes/briefs/D1_q10.patch applied to the container copy"
fi
STARTUP_S=${STARTUP_S:-120}
sed -i "/^    isaac:/,/^  [a-z]/ s/^\(      startup_s:\) *[0-9]*/\1 $STARTUP_S/" $S/bench/bench.yaml
echo "rehearsal: bench.yaml limits_by_sim.isaac.startup_s = $STARTUP_S in the container copy"
source /opt/ros/jazzy/setup.bash
(cd /workspace/ros2_ws && colcon build --symlink-install --event-handlers console_direct- > /tmp/build.log 2>&1) \
  || { tail -20 /tmp/build.log; echo 'DEMO REHEARSAL: FAIL (build)'; exit 1; }
source /workspace/ros2_ws/install/setup.bash
D=$S/sim/isaac/tools/jazzy_test
export BEACH_REPO=$S BEACH_D0_LAPTOP_DIR=/laptop ISAAC_PYTHON=$D/fake_isaac_python.sh STUB_START_DELAY=30
F=/tmp/isaac-sim; mkdir -p $F/kit/python/bin $F/stub /workspace/d1/.done
ln -sfn "$(command -v python3)" $F/kit/python/bin/python3; ln -sfn $D/app_stub_runner.py $F/stub/isaac_app.py
export FAKE_ISAAC_ROOT=$F STOP_SIM_ISAAC=$F
python3 -c "
import sys; sys.path.insert(0, '$S/sim/isaac'); sys.path.insert(0, '$D')
import robot_model, check_app_stub
c = robot_model.load_robot_cfg(); u = robot_model.Urdf(robot_model.laptop_dir(c) / c['urdf_import']['urdf'])
check_app_stub.standin_robot('/workspace/d1/robot.usda', u)"
ln -sfn /workspace/d1/robot.usda /workspace/d1/robot_usd
OUT=/workspace/demo; rm -rf $OUT $OUT.tgz; mkdir -p $OUT/.done
date -u +%FT%TZ > $OUT/.done/p0                                   # P0 needs the GPU: pre-marked
date -u +%FT%TZ > /workspace/d1/.done/ros                         # the workspace is built (above)
REPO=$S WS=/workspace/ros2_ws D1=/workspace/d1 SIM_CAP=60 SEEDS=3 VIDEO_SIM_S=60 RTF_EVERY_S=60 \
  timeout 3000 bash $S/sim/isaac/tools/gpu_session_demo.sh $OUT > /tmp/demo.log 2>&1 || true
rc=0
chk() { if eval "$2"; then echo "PASS $1"; else echo "FAIL $1"; rc=1; fi; }
J=$S/results/runs/d1_demo_isaac_s3.json
V=$S/results/runs/d1_demo_isaac_video_s3.json
chk "measured run JSON" "[ -f $J ]"
chk "video run JSON" "[ -f $V ]"
chk "ended at the stand-up wait (fake: no controller manager)" \
  "python3 -c \"import json,sys; d=json.load(open('$J')); sys.exit(0 if d['end_reason']=='startup_failed' and 'stand-up done' in d['end_detail'] else 1)\""
chk "question 10's Isaac limits in the run JSON (stall 1200, wall 550)" \
  "python3 -c \"import json,sys; l=json.load(open('$J'))['limits']; print('limits', l); sys.exit(0 if (l['stall_s'], l['wall_min'], l['startup_s'], l['sim_s']) == (1200, 550, $STARTUP_S, 60.0) else 1)\""
chk "measured run: components ground truth" \
  "python3 -c \"import json,sys; c=json.load(open('$J'))['components']; sys.exit(0 if c['localization']=='ground_truth' else 1)\""
L=$S/$(python3 -c "import json; print(json.load(open('$J'))['log_dir'])" 2>/dev/null)/launch.log
LV=$S/$(python3 -c "import json; print(json.load(open('$V'))['log_dir'])" 2>/dev/null)/launch.log
echo "launch logs: $L $LV"
for n in isaac_app isaac_ground_truth legubiao_adapter safety_supervisor bt_navigator task world_model grasping; do
  chk "skeleton: $n started" "grep -q '$n' $L"
done
chk "no traceback / Error 1 / died before the stop (measured run)" \
  "! grep -E 'Traceback|Error 1|process has died' $L | grep -v -E 'spawner|ros2 control' | grep -q ."
chk "session: measured then video" "grep -q 'step 2: measured runs' /tmp/demo.log && grep -q 'step 3: video run' /tmp/demo.log"
R=$OUT/video/app_3/result.json                                   # the video run's isaac_app result (save_app)
chk "video run: the app took the frames overrides and captured frames" \
  "python3 -c \"import json,sys; r=json.load(open('$R')); f=r.get('frames') or {}; print('frames', {k: f.get(k) for k in ('frames','first_t','last_t','errors')}, 'overrides', r.get('bridge_overrides')); sys.exit(0 if (r.get('bridge_overrides') or {}).get('frames', {}).get('enabled') and f.get('frames', 0) > 0 and not f.get('errors') else 1)\""
chk "video frames: rgb PNGs + frame_times.json, tarred, a sheet" \
  "ls $OUT/video_frames/rgb_0000.png $OUT/video_frames/frame_times.json $OUT/video_frames.tgz $OUT/video_sheet.png > /dev/null"
chk "measured run: no frames (bridge.yaml as committed)" \
  "python3 -c \"import json,sys; r=json.load(open('$OUT/runs/app_3/result.json')); sys.exit(0 if 'frames' not in r and not r.get('bridge_overrides') else 1)\""
chk "no parallel-RTF step in the demo (PAR=\"\")" "! grep -q 'stack(s) in parallel' /tmp/demo.log"
chk "demo tarball" "[ -s $OUT.tgz ] && tar -tzf $OUT.tgz | grep -q 'results/runs/d1_demo_isaac_s3.json'"
chk "session finished" "grep -q '=== .* done' $OUT/session.log"
[ $rc -ne 0 ] && { tail -40 /tmp/demo.log; grep -E 'Traceback|Error|died' "$L" | head -20; }
echo "DEMO REHEARSAL: $([ $rc -eq 0 ] && echo PASS || echo FAIL)"
exit $rc
