#!/usr/bin/env bash
# REQUIRES_GPU
# D1 GPU session 1 (notes/briefs/D1.md §8, D1-1) on ONE instance, inside the Isaac Sim 6.2.0 container,
# from the uploaded repo root (/workspace/beach; the Mac built results/d1/visual_check/visual_check.usda):
#
#   BEACH_D0_LAPTOP_DIR=/workspace/d0_from_laptop bash sim/isaac/tools/gpu_session_d1.sh /workspace/d1
#   # after looking at the pick frames: PICK_SYNC=usd|fabric|both bash sim/isaac/tools/gpu_session_d1.sh /workspace/d1
#
# Steps (restartable: $OUT/.done/<step>; delete a marker to redo a step; judged from the files):
#   1 host facts          2 laptop files (md5)     3 robot import + check (as D0)
#   4 pick frames: case 0 at 1 s per frame, once per render-sync mode (usd / fabric / both), in parallel;
#     LOOK AT THEM, then 4b records the video with PICK_SYNC=<mode> at 0.2 s per frame
#   5 trash visual check render (render_check.py on the Mac-built stage) + the sheets
#   6 setup_ros_host.sh (Jazzy + workspace, timed)   7 NVIDIA's ros2_control smoke test
#   8 controller check: the bridge on dev scene 101 for each isaac_ros_env (bundled, system): which
#     controllers load / activate in Isaac's in-process manager, which ROS libraries the app loaded
# Nothing here moves the robot through /cmd_vel (D1-2). Failures don't stop later steps, except the import.

set -uo pipefail

INIT_ENVIRON=${INIT_ENVIRON:-/proc/1/environ}           # vast.ai ssh shells lack the container env (D0)
for v in ACCEPT_EULA PRIVACY_CONSENT OMNI_KIT_ALLOW_ROOT NVIDIA_DRIVER_CAPABILITIES; do
    if [ -z "${!v:-}" ] && [ -r "$INIT_ENVIRON" ]; then
        val=$(tr '\0' '\n' < "$INIT_ENVIRON" | sed -n "s/^$v=//p" | head -1)
        [ -n "$val" ] && export "$v=$val"
    fi
done

if [ $# -lt 1 ]; then echo "usage: $0 OUT" >&2; exit 2; fi
OUT=$(realpath -m "$1")
SKIP=${SKIP:-}                                         # see "skipped by SKIP" below
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
ISAAC=${ISAAC_ROOT:-/isaac-sim}
PY="$ISAAC/python.sh"
export BEACH_D0_LAPTOP_DIR=${BEACH_D0_LAPTOP_DIR:-/workspace/d0_from_laptop}
L="$BEACH_D0_LAPTOP_DIR"
WS=${WS:-/workspace/ros2_ws}
export Torch_DIR=${Torch_DIR:-/workspace/libtorch}
ROBOT_DIR="$OUT/robot"
STAGES="$OUT/stages"
mkdir -p "$OUT/.done" "$STAGES"
exec > >(tee -a "$OUT/session.log") 2>&1

stamp() { echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }
done_() { [ -f "$OUT/.done/$1" ]; }
mark() { date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/.done/$1"; }
fail() { stamp "FAILED: $*"; exit 1; }
ok() { "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$1')).get('ok') is True else 1)" 2>/dev/null; }
field() { "$PY" -c "import json; d=json.load(open('$1')); print(d$2)" 2>/dev/null; }

stamp "D1-1 session start; repo $REPO; laptop files $L; out $OUT"
# SKIP: steps already settled, marked done up front (comma list of marker names), e.g. on a fresh instance
# after D1-1: SKIP=pick_frames,pick_video,controllers_system (video recorded, system env known to fail)
for s_ in ${SKIP//,/ }; do done_ "$s_" || { mark "$s_"; stamp "skipped by SKIP: $s_"; }; done

if ! done_ host; then
    stamp "step 1: host facts"
    { echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
      free -g; nproc; cat "$ISAAC/VERSION"; . /etc/os-release; echo "$PRETTY_NAME"; } > "$OUT/host.txt" 2>&1
    cat "$OUT/host.txt"
    mark host
fi

if ! done_ laptop; then
    stamp "step 2: laptop files unchanged (MANIFEST md5s)"
    (cd "$L" && grep -E '^[0-9a-f]{32}  \./' MANIFEST.txt | md5sum -c --quiet -) || fail "laptop files differ from MANIFEST.txt"
    mark laptop
fi

if ! done_ import; then
    stamp "step 3: robot import + USD check (D0's steps 3-4; the URDF is unchanged since D0)"
    rm -rf "$ROBOT_DIR"
    timeout 1200 "$PY" "$REPO/sim/isaac/import_robot.py" --out "$ROBOT_DIR"
    ok "$ROBOT_DIR/import.json" || fail "import failed: see $ROBOT_DIR/import.json"
    USD=$(field "$ROBOT_DIR/import.json" "['usd']")
    timeout 600 "$PY" "$REPO/sim/isaac/check_robot_usd.py" --usd "$USD" --apply-drives --report "$ROBOT_DIR/robot_check.json"
    ok "$ROBOT_DIR/robot_check.json" || stamp "robot check has errors (continuing: see robot_check.json)"
    mark import
fi
ROBOT_USD=$(field "$ROBOT_DIR/import.json" "['usd']")
[ -f "$ROBOT_USD" ] || fail "imported USD not found: $ROBOT_USD"
ln -sfn "$ROBOT_USD" "$OUT/robot_usd"                 # isaac.launch.py robot_usd:=$OUT/robot_usd

if ! done_ pick_frames; then
    stamp "step 4: pick frames, case 0, one run per render-sync mode (D0 'Open'); LOOK at them before 4b"
    timeout 600 "$PY" "$REPO/sim/isaac/compose.py" --scene flat --robot "$ROBOT_USD" --out "$STAGES/stage_flat_pick.usda" --pick \
        || stamp "compose failed"
    pids=()
    for m in usd fabric both; do
        timeout 2400 "$PY" "$REPO/sim/isaac/run_d0.py" --stage "$STAGES/stage_flat_pick.usda" --mode pick \
            --out "$OUT/pick_frames_$m" --frames --cases 0 --capture-every 1.0 --render-sync "$m" > "$OUT/pick_frames_$m.log" 2>&1 &
        pids+=($!)
    done
    wait "${pids[@]}"   # a bare wait also waits for the tee above (bash >= 5.1) and never returns (D1-1)
    for m in usd fabric both; do
        stamp "pick_frames_$m: ok=$(field "$OUT/pick_frames_$m/result.json" "['ok']") sync=$(field "$OUT/pick_frames_$m/result.json" "['render_sync']") errors=$(field "$OUT/pick_frames_$m/result.json" "['render_sync_errors']") frames=$(find "$OUT/pick_frames_$m/frames" -name '*.png' 2>/dev/null | wc -l)"
    done
    tar -czf "$OUT/pick_frames.tgz" -C "$OUT" pick_frames_usd pick_frames_fabric pick_frames_both 2>/dev/null
    stamp "download $OUT/pick_frames.tgz and look: the bottle must be in the jaws at lift / show"
    mark pick_frames
fi

if [ -n "${PICK_SYNC:-}" ] && ! done_ pick_video; then
    stamp "step 4b: pick video, case 0 at 0.2 s per frame, render sync $PICK_SYNC"
    timeout 3600 "$PY" "$REPO/sim/isaac/run_d0.py" --stage "$STAGES/stage_flat_pick.usda" --mode pick \
        --out "$OUT/pick_video" --frames --cases 0 --capture-every 0.2 --render-sync "$PICK_SYNC"
    tar -czf "$OUT/pick_video.tgz" -C "$OUT" pick_video
    stamp "pick_video: ok=$(field "$OUT/pick_video/result.json" "['ok']"); encode on the Mac (make_video.sh)"
    mark pick_video
fi

if ! done_ visual; then
    stamp "step 5: trash visual check (render_check.py on the Mac-built stage)"
    VC="$REPO/results/d1/visual_check"
    [ -f "$VC/visual_check.usda" ] || stamp "no $VC/visual_check.usda: build it on the Mac (visual_check.py build)"
    timeout 1200 "$PY" "$REPO/sim/isaac/render_check.py" --usd "$VC/visual_check.usda" --out "$OUT/visual_check/render"
    "$PY" "$REPO/sim/isaac/visual_check.py" sheet --out "$OUT/visual_check" --render "$OUT/visual_check/render" \
        || stamp "sheet: cameras missing"
    tar -czf "$OUT/visual_check.tgz" -C "$OUT" visual_check
    stamp "visual check rendered: judge every item by eye against Gazebo's sheet (verdicts in the log)"
    mark visual
fi

if ! done_ ros; then
    stamp "step 6: ROS 2 Jazzy + workspace (setup_ros_host.sh)"
    t0=$SECONDS
    STATE="$OUT/setup_state" bash "$REPO/sim/isaac/tools/setup_ros_host.sh" "$REPO" "$WS" \
        && stamp "setup_ros_host.sh ok in $(( SECONDS - t0 )) s" || fail "setup_ros_host.sh failed (see $OUT/setup_state/setup.log)"
    mark ros
fi

if ! done_ smoke; then
    stamp "step 7: NVIDIA's ros2_control smoke test (bundled ROS, as documented)"
    (cd "$ISAAC" && env -u ROS_DISTRO -u PYTHONPATH timeout 900 ./python.sh \
        standalone_examples/api/isaacsim.ros2.control/ros2_control_smoke_test.py --headless) > "$OUT/smoke.log" 2>&1
    if grep -q 'DEMO SMOKE TEST: PASS' "$OUT/smoke.log"; then stamp "smoke test PASS"; else stamp "smoke test NOT passed (see smoke.log)"; fi
    mark smoke
fi

controller_check() {   # controller_check ENV: the bridge on scene 101, controllers listed after the spawners
    local env=$1 dir="$OUT/controllers_$1"
    done_ "controllers_$env" && return 0
    stamp "step 8 ($env): bridge on dev scene 101, controller states"
    mkdir -p "$dir"
    # shellcheck disable=SC1091
    # set +u: ROS setup files read unset variables (AMENT_TRACE_SETUP_FILES); under -u step 8 died (D1-1)
    ( set +u; source /opt/ros/jazzy/setup.bash && source "$WS/install/setup.bash"
      export ROS_DOMAIN_ID=71 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
      cd "$REPO" && python3 sim/gazebo/load_scene.py --seed 101 > "$dir/scene.log" 2>&1
      M="$REPO/sim/gazebo/worlds/generated/scene_101.manifest.yaml"
      setsid ros2 launch sim_bridge_isaac isaac.launch.py scene:="$M" robot_usd:="$OUT/robot_usd" \
          run_dir:="$dir/run" isaac_ros_env:="$env" > "$dir/launch.log" 2>&1 &
      for _ in $(seq 300); do grep -q 'detached all' "$dir/launch.log" && break; sleep 1; done
      sleep 90                                          # spawners: broadcasters -> chain -> legs -> arm
      timeout 30 ros2 control list_controllers -c /controller_manager > "$dir/controllers.txt" 2>&1
      timeout 30 ros2 control list_hardware_interfaces -c /controller_manager > "$dir/interfaces.txt" 2>&1
      timeout 20 ros2 topic echo --once /joint_states > "$dir/joint_states.txt" 2>&1
      bash "$REPO/sim/isaac/tools/stop_sim.sh" > "$dir/stop.txt" 2>&1 )
    stamp "controllers ($env):"; cat "$dir/controllers.txt"
    stamp "libraries the app loaded ($env): $(field "$dir/run/app/result.json" "['loaded_libs']")"
    grep -E 'Error|error|Traceback|failed' "$dir/launch.log" | head -20
    # done = every listed controller active (D1-1: two active broadcasters alone had marked a failed check)
    grep -qE '^[a-z_]+ +[A-Za-z_/]+ +active' "$dir/controllers.txt" 2>/dev/null \
        && ! grep -qE '^[a-z_]+ +[A-Za-z_/]+ +(inactive|unconfigured|finalized)' "$dir/controllers.txt" \
        && mark "controllers_$env" || stamp "step 8 ($env): not every controller active, not marked (rerun redoes it)"
}
controller_check bundled
controller_check system

stamp "summary + tarball (download, look at the frames and sheets, THEN destroy)"
mkdir -p "$OUT/kit_logs"; cp -r "$ISAAC/kit/logs" "$OUT/kit_logs/" 2>/dev/null
tar -czf "$OUT.tgz" --exclude='*.usd' --exclude='*.usda' -C "$(dirname "$OUT")" "$(basename "$OUT")"
ls -la "$OUT.tgz"
stamp "done"
