#!/bin/bash
# REQUIRES_GPU
# GPU session D1-2 (notes/briefs/D1.md §8): the robot stands and walks the D0b / C.7 command sequence through
# /cmd_vel_nav -> safety supervisor -> locomotion adapter -> controller in Isaac, like Gazebo's
# d0_from_laptop/tools/c7_walk.sh (same stack, same bag topics, same summary script), plus the app's loop
# timing (RTF 0.051 in D1-1). Then the attach check (arm JTC + /sim/attach, tools/attach_check.py).
# Each walk variant sets BEACH_BRIDGE_OVERRIDES (bridge.yaml deep-merge) and is judged against Gazebo's
# c7/seed3 summary (walk_compare.py, robot.yaml walk.pass). Restartable: markers in OUT/.done, log OUT/session.log.
#
#   cd /workspace/beach && BEACH_D0_LAPTOP_DIR=/workspace/d0_from_laptop bash sim/isaac/tools/gpu_session_d1_2.sh /workspace/d1_2
#
# Needs D1-1's host state: ROS + workspace (setup_ros_host.sh), the imported robot at /workspace/d1/robot_usd.
set -uo pipefail
OUT=${1:-/workspace/d1_2}
REPO=${REPO:-/workspace/beach}
WS=${WS:-/workspace/ros2_ws}
export BEACH_D0_LAPTOP_DIR=${BEACH_D0_LAPTOP_DIR:-/workspace/d0_from_laptop}   # the stage reads the URDF there
L="$BEACH_D0_LAPTOP_DIR"
ROBOT_USD=${ROBOT_USD:-/workspace/d1/robot_usd}
SEED=${SEED:-3}
STEPS=${STEPS:-"0,0,0;0.2,0,0;0,0,0.3;0,0,0"}   # C.7: stand, 0.2 m/s, 0.3 rad/s, stop (5 s each)
# walk variants "name=JSON overrides" separated by |; default first (bridge.yaml as committed)
# 2026-11-25: the policy rate in sim time decides the walk speed (legubiao's wall-clock thread: 50 Hz / RTF); Gazebo's
# c7/seed3 reference ran at RTF ~0.5 = ~100 Hz, so c7_rate is the variant judged against it (decisions 2026-11-25)
# c7_rate_no_writeback: the 2026-11-25 IMU defect (orientation frozen with PhysX -> USD write-back off) shown directly
VARIANTS=${VARIANTS-'c7_rate={"controllers":{"policy_rate_hz":100}}|row_rate={}|c7_rate_no_writeback={"controllers":{"policy_rate_hz":100},"physics":{"usd_writeback":false}}'}
ATTACH_VARIANTS=${ATTACH_VARIANTS-'chain={}|drive={"controllers":{"mode":"drive"}}'}   # "name=JSON" separated by |; both arm paths (2026-11-25)
# D1 probes (notes/briefs/D1_probes.md): "name=TOOL=JSON" separated by |, run before the walks; TOOL timing (P2) | arm (P3)
PROBE_RUNS=${PROBE_RUNS-}
POLICY_HZ=${POLICY_HZ:-200}                     # P2: the leg controller's expected rate (bridge.yaml policy_rate_hz)
# set an empty VARIANTS / ATTACH_VARIANTS to skip those runs (the probe session runs one probe per call)
GZ_SUMMARY=${GZ_SUMMARY:-$L/c7/seed${SEED}/summary.yaml}
STANDUP_WAIT_S=${STANDUP_WAIT_S:-600}           # wall s for "stand-up done" (the container rehearsal uses less)
mkdir -p "$OUT/.done"
exec > >(tee -a "$OUT/session.log") 2>&1

stamp() { echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }
done_() { [ -f "$OUT/.done/$1" ]; }
mark() { date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/.done/$1"; }
ros() { set +u; source /opt/ros/jazzy/setup.bash && source "$WS/install/setup.bash"; set -u; }   # D1-1: setup.bash under -u

stamp "D1-2 session start; repo $REPO; out $OUT; seed $SEED"

if ! done_ build; then
    stamp "step 1: rebuild the workspace (setup_ros_host.sh: finished steps skipped, build always runs)"
    STATE=${SETUP_STATE:-/workspace/d1/setup_state} bash "$REPO/sim/isaac/tools/setup_ros_host.sh" "$REPO" "$WS" \
        > "$OUT/build.log" 2>&1 && { tail -3 "$OUT/build.log"; mark build; } || { stamp "FAILED: build (see build.log)"; exit 1; }
fi

walk() {   # walk NAME OVERRIDES [TOOL]: the C.7 stack on seed $SEED; TOOL=walk (bag + velocity steps) | attach | timing | arm
    local name=$1 over=$2 tool=${3:-walk} d="$OUT/$1"
    done_ "$name" && return 0
    stamp "step: $name (seed $SEED, tool $tool, overrides $over)"
    rm -rf "$d"; mkdir -p "$d"
    ( ros
      export ROS_DOMAIN_ID=72 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST BEACH_BRIDGE_OVERRIDES="$over"
      bash "$REPO/sim/isaac/tools/stop_sim.sh" > /dev/null 2>&1
      cd "$REPO" && python3 sim/gazebo/load_scene.py --seed "$SEED" > "$d/scene.log" 2>&1
      M="$REPO/sim/gazebo/worlds/generated/scene_${SEED}.manifest.yaml"
      SAFETY=$(ros2 pkg prefix safety)/share/safety/config/safety.yaml
      setsid bash -c "
        ros2 launch bringup sim.launch.py sim:=isaac scene:=$M headless:=true publish_odom_tf:=false \
            locomotion:=legubiao_robot_lab robot_usd:=$ROBOT_USD run_dir:=$d/run &
        ros2 run localization ground_truth --ros-args -p use_sim_time:=true &
        ros2 run mapping ground_truth --ros-args -p repo:=$REPO -p seed:=$SEED -p use_sim_time:=true &
        ros2 run safety supervisor --ros-args --params-file $SAFETY -p use_sim_time:=true &
        wait" >> "$d/launch.log" 2>&1 &   # append mode: the stop marker below must not be overwritten
      t0=$SECONDS
      WAIT=$STANDUP_WAIT_S
      [ "$tool" = arm ] && WAIT=240             # P3: legs hang (held base); the arm probe needs only the controllers
      for _ in $(seq $((WAIT / 2))); do grep -q "stand-up done" "$d/launch.log" && break; sleep 2; done
      if [ "$tool" = arm ] && ! grep -q "stand-up done" "$d/launch.log"; then
          echo "arm probe without stand-up (held base, $((SECONDS - t0)) s)" >> "$d/launch.log"
      fi
      if ! grep -q "stand-up done" "$d/launch.log" && [ "$tool" != arm ]; then
          echo "no stand-up after $((SECONDS - t0)) s (see launch.log)"
      else
          echo "stand-up done after $((SECONDS - t0)) s wall"
          # health check first (D1_probes.md §1.4): IMU vs ground truth, manager cycle, PhysX errors; the tool runs only
          # if it passes (a held base, P3, has no body motion to judge the IMU by: checked, not gating)
          timeout 900 python3 "$REPO/sim/isaac/tools/health_check.py" --log "$d/launch.log" --out "$d/health.json" \
              --max-wall "${HEALTH_MAX_WALL:-300}" \
              > "$d/health.log" 2>&1; HC=$?
          tail -1 "$d/health.log"
          [ "$tool" = arm ] && HC=0
          if [ $HC -ne 0 ]; then
              echo "health check FAILED: $tool skipped (see $d/health.log)"
          elif [ "$tool" = timing ]; then
              timeout 900 python3 "$REPO/sim/isaac/probes/timing_probe.py" --out "$d" --leg-hz "$POLICY_HZ" > "$d/timing.log" 2>&1
              tail -1 "$d/timing.log"
          elif [ "$tool" = arm ]; then
              timeout 1800 python3 "$REPO/sim/isaac/probes/arm_probe.py" --out "$d" > "$d/arm.log" 2>&1
              tail -8 "$d/arm.log"
          elif [ "$tool" = attach ]; then
              timeout 5400 python3 "$REPO/sim/isaac/tools/attach_check.py" > "$d/attach.log" 2>&1
              echo "attach_check exit $?"; tail -12 "$d/attach.log"
          else
          CI=$(ros2 topic list | grep -m1 'control_input$' || echo /locomotion/control_input)
          ros2 topic list > "$d/topics.txt"
          setsid ros2 bag record -s mcap -o "$d/bag" --use-sim-time /clock /joint_states /imu /imu_sensor_broadcaster/imu /cmd_vel /cmd_vel_nav \
              "$CI" /safety/state /sim/ground_truth/pose /tf /tf_static > "$d/bag.log" 2>&1 &
          BAG=$!
          sleep 4
          timeout 3600 python3 "$REPO/sim/gazebo/tools/velocity_track_test.py" --steps "$STEPS" --step-s 5 \
              > "$d/test.log" 2>&1
          sleep 1
          kill -INT -$BAG 2>/dev/null; for _ in $(seq 30); do kill -0 $BAG 2>/dev/null || break; sleep 1; done
          kill -TERM -$BAG 2>/dev/null
          fi
      fi
      grep -h "FALL" "$d/launch.log" | head -3
      echo "=== stop_sim $(date -u +%FT%TZ) (tracebacks below this line are shutdown noise)" >> "$d/launch.log"
      bash "$REPO/sim/isaac/tools/stop_sim.sh" > "$d/stop.txt" 2>&1
      if [ -d "$d/bag" ]; then
          [ -f "$d/bag/metadata.yaml" ] || ros2 bag reindex "$d/bag" > /dev/null 2>&1
          python3 "$L/tools/c7_summary.py" "$REPO" "" "$SEED" "$d/bag" "$d/summary.yaml" > "$d/summary.log" 2>&1
      fi )
    tail -6 "$d/test.log" 2>/dev/null
    python3 - "$d" <<'EOF'
import json, sys
d = sys.argv[1]
try:
    r = json.load(open(f'{d}/run/app/result.json'))
    print('app: ok', r.get('ok'), 'sim_s', r.get('sim_s'), 'rtf', r.get('rtf'), 'loop_ms', r.get('loop_ms'))
except Exception as e:
    print('app result: none', e)
EOF
    if [ "$tool" = timing ] || [ "$tool" = arm ]; then
        grep -q "PASS$" "$d/$tool.log" 2>/dev/null && stamp "$name: PASS" || stamp "$name: FAIL (see $d/$tool.log, health.log)"
        mark "$name"
    elif [ "$tool" = attach ]; then
        grep -q "^PASS" "$d/attach.log" 2>/dev/null && stamp "$name: PASS" || stamp "$name: FAIL (see $d/attach.log)"
        [ -f "$d/attach.log" ] && mark "$name"
    elif [ -f "$d/summary.yaml" ]; then
        stamp "$name vs Gazebo ($GZ_SUMMARY):"
        python3 "$REPO/sim/isaac/walk_compare.py" "$d/summary.yaml" "$GZ_SUMMARY" --test-log "$d/test.log"
        ( ros; python3 "$REPO/sim/isaac/tools/imu_check.py" "$d/bag" 2>&1 | tee "$d/imu_check.log" )   # the IMU sees the tilt?
        ( ros; python3 "$REPO/sim/isaac/tools/bag_gait.py" "$d/bag" --json "$d/gait.json" > "$d/gait.log" 2>&1 )
        mark "$name"
    else
        stamp "$name: no summary (not marked; see $d/launch.log, summary.log)"
    fi
}
IFS='|' read -r -a PLIST <<< "$PROBE_RUNS"
for v in "${PLIST[@]}"; do r=${v#*=}; walk "${v%%=*}" "${r#*=}" "${r%%=*}"; done
IFS='|' read -r -a VLIST <<< "$VARIANTS"
for v in "${VLIST[@]}"; do walk "walk_seed${SEED}_${v%%=*}" "${v#*=}"; done
IFS='|' read -r -a ALIST <<< "$ATTACH_VARIANTS"
for v in "${ALIST[@]}"; do walk "attach_seed${SEED}_${v%%=*}" "${v#*=}" attach; done

stamp "tarball (download and look before any destroy)"
tar -czf "$OUT.tgz" --exclude='*.usd' --exclude='*.usda' -C "$(dirname "$OUT")" "$(basename "$OUT")"
ls -la "$OUT.tgz"
stamp "done"
