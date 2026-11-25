#!/bin/bash
# REQUIRES_GPU
# D1 probe session (notes/briefs/D1_probes.md): P0..P6 bottom-up, a verdict after each (probe_session.py), stop at
# the first FAIL unless CONTINUE=1. Restartable: a passed probe is marked in OUT/.done and skipped.
#
#   cd /workspace/beach && bash sim/isaac/tools/gpu_session_probes.sh /workspace/probes
#   PROBES=p1 bash ...           one probe;   CONTINUE=1 bash ...    run on after a FAIL
set -uo pipefail
OUT=${1:-/workspace/probes}
REPO=${REPO:-/workspace/beach}
export BEACH_D0_LAPTOP_DIR=${BEACH_D0_LAPTOP_DIR:-/workspace/d0_from_laptop}
D1=${D1:-/workspace/d1}                                    # P0's out dir: robot import, setup state, controllers
ISAAC_PYTHON=${ISAAC_PYTHON:-/isaac-sim/python.sh}
PROBES=${PROBES:-p0,p1,p2,p3,p4,p5,p6}
CONTINUE=${CONTINUE:-0}
GZ_SUMMARY=${GZ_SUMMARY:-$BEACH_D0_LAPTOP_DIR/c7/seed3/summary.yaml}
mkdir -p "$OUT/.done"
exec > >(tee -a "$OUT/session.log") 2>&1
stamp() { echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }
S="$REPO/sim/isaac/tools"
D12() { ROBOT_USD="$D1/robot_usd" SETUP_STATE="$D1/setup_state" SEED=3 bash "$S/gpu_session_d1_2.sh" "$@"; }
HOLD='{"probe":{"hold_base_m":0.25}}'
HOLD_DRIVE='{"probe":{"hold_base_m":0.25},"controllers":{"mode":"drive"}}'

run_probe() {
    case $1 in
      p0) SKIP=pick_frames,pick_video,visual,controllers_system bash "$S/gpu_session_d1.sh" "$D1" ;;
      p1) mkdir -p "$OUT/p1/stage"
          (cd "$REPO" && python3 sim/gazebo/load_scene.py --seed 101 > "$OUT/p1/scene.log" 2>&1)
          "$ISAAC_PYTHON" "$REPO/sim/isaac/d1_stage.py" --seed 101 --robot "$D1/robot_usd" \
              --manifest "$REPO/sim/gazebo/worlds/generated/scene_101.manifest.yaml" \
              --out "$OUT/p1/stage/d1_101.usda" --mode chain > "$OUT/p1/stage.log" 2>&1
          for wb in on off; do                              # prediction: on passes, off fails (decisions "IMU")
              timeout 900 "$ISAAC_PYTHON" "$REPO/sim/isaac/probes/imu_probe.py" --stage "$OUT/p1/stage/d1_101.usda" \
                  --out "$OUT/p1/$wb" --writeback $wb > "$OUT/p1/$wb.log" 2>&1
              grep -h "^P1 IMU" "$OUT/p1/$wb.log" | cut -c1-400
          done ;;
      p2) PROBE_RUNS='timing=timing={}' VARIANTS='' ATTACH_VARIANTS='' D12 "$OUT/p2" ;;
      p3) PROBE_RUNS="arm_chain=arm=$HOLD|arm_drive=arm=$HOLD_DRIVE" VARIANTS='' ATTACH_VARIANTS='' D12 "$OUT/p3" ;;
      p4) PROBE_RUNS='' VARIANTS='c7_rate={"controllers":{"policy_rate_hz":100}}' ATTACH_VARIANTS='' D12 "$OUT/p45" ;;
      p5) : ;;                                              # judged on P4's walk
      p6) PROBE_RUNS='' VARIANTS='' ATTACH_VARIANTS='chain={}' D12 "$OUT/p6" ;;
    esac
}

stamp "probe session start; out $OUT; probes $PROBES"
for p in ${PROBES//,/ }; do
    [ -f "$OUT/.done/$p" ] && { stamp "$p already passed"; continue; }
    stamp "probe $p"
    t0=$SECONDS
    run_probe "$p"
    if python3 "$S/probe_session.py" "$p" "$OUT" --d1 "$D1" --gz-summary "$GZ_SUMMARY"; then
        date -u +%FT%TZ > "$OUT/.done/$p"
        stamp "$p PASS ($((SECONDS - t0)) s)"
    else
        stamp "$p FAIL ($((SECONDS - t0)) s)"
        if [ "$CONTINUE" != 1 ]; then
            stamp "stopped at the first failing probe (D1_probes.md §1.1); look before anything else"
            break
        fi
    fi
done
stamp "tarball"
tar -czf "$OUT.tgz" --exclude='*.usd' --exclude='*.usda' -C "$(dirname "$OUT")" "$(basename "$OUT")" \
    && ls -la "$OUT.tgz"
