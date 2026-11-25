#!/bin/bash
# REQUIRES_GPU
# GPU session D1-3 (notes/briefs/D1.md §8): the full stack (bench runner, `make run SIM=isaac`, b5_single's
# components) on dev scene 101, then seed 3, each to a normal end within SIM_CAP sim seconds; then RTF per
# stack with 1, 2, 3 stacks in parallel (parallel_rtf.sh). Restartable: markers in OUT/.done, log OUT/session.log.
# Pass (brief): each run ends done / sim_cap / wall_cap / fell, recorder JSON final, 0 tracebacks (runner counts
# them before the stop).
#
#   cd /workspace/beach && bash sim/isaac/tools/gpu_session_d1_3.sh /workspace/d1_3
set -uo pipefail
# the stage (d1_stage.py) reads the URDF from the laptop files; the bench runner and the stacks inherit this
# (2026-11-25: unset in step C -> FileNotFoundError /root/d0_from_laptop/urdf/...)
export BEACH_D0_LAPTOP_DIR=${BEACH_D0_LAPTOP_DIR:-/workspace/d0_from_laptop}
OUT=${1:-/workspace/d1_3}
REPO=${REPO:-/workspace/beach}
WS=${WS:-/workspace/ros2_ws}
SIM_CAP=${SIM_CAP:-300}            # sim s per dev run (RTF ~0.15 expected: ~35 min wall)
SEEDS=${SEEDS:-"101 3"}
PAR=${PAR:-"1 2 3"}
WINDOW_S=${WINDOW_S:-180}
# b5_single's recorded components (results/runs/b5_single_s*.json): ground-truth localization; bench.yaml's default
# is ekf, so the 2026-11-25 dev runs ran ekf by mistake
COMPONENTS=${COMPONENTS:-localization=ground_truth}
mkdir -p "$OUT/.done"
exec > >(tee -a "$OUT/session.log") 2>&1
stamp() { echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }
done_() { [ -f "$OUT/.done/$1" ]; }
mark() { date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/.done/$1"; }
export WS_SETUP="$WS/install/setup.bash"           # Makefile `make run` (default ~/ros2_ws)
ROS_SETUP=${ROS_SETUP:-/opt/ros/jazzy/setup.bash}

stamp "D1-3 session start; repo $REPO; out $OUT; seeds $SEEDS; sim cap $SIM_CAP s"

if ! done_ build; then
    stamp "step 1: rebuild the workspace (setup_ros_host.sh)"
    STATE=${SETUP_STATE:-/workspace/d1/setup_state} bash "$REPO/sim/isaac/tools/setup_ros_host.sh" "$REPO" "$WS" \
        > "$OUT/build.log" 2>&1 && { tail -3 "$OUT/build.log"; mark build; } || { stamp "FAILED: build (see build.log)"; exit 1; }
fi

for seed in $SEEDS; do
    done_ "run_$seed" && continue
    stamp "step: full stack, seed $seed (bench runner, row d1_3_dev, sim cap $SIM_CAP s)"
    J="$REPO/results/runs/d1_3_dev_s$seed.json"
    # no marker but an earlier run JSON (a cleared marker = a deliberate rerun): the runner would skip the seed
    # ("run JSON exists, skipped"; 2026-11-25), so keep the old one apart
    if [ -f "$J" ]; then mv "$J" "$J.prev_$(date -u +%Y%m%dT%H%M%SZ)"; stamp "earlier $J kept as .prev_*"; fi
    ( set +u; source "$ROS_SETUP" && source "$WS_SETUP"; set -u
      cd "$REPO" && python3 bench/runner.py --sim isaac --seeds "$seed" --row d1_3_dev --no-report \
          --sim-cap "$SIM_CAP" --components "$COMPONENTS" > "$OUT/runner_$seed.log" 2>&1 )
    tail -5 "$OUT/runner_$seed.log"
    if python3 "$REPO/sim/isaac/tools/judge_run.py" "$J"; then mark "run_$seed"; else stamp "run $seed: not passed (see $J)"; mark "run_$seed"; fi
done

for n in $PAR; do
    done_ "par_$n" && continue
    stamp "step: $n stack(s) in parallel, RTF over $WINDOW_S s"
    REPO=$REPO WS=$WS bash "$REPO/sim/isaac/tools/parallel_rtf.sh" "$n" "$OUT/par_$n" "$WINDOW_S" 2>&1 | tee "$OUT/par_$n.log"
    mark "par_$n"
done

stamp "tarball (download and look before any destroy)"
tar -czf "$OUT.tgz" --exclude='*.usd' --exclude='*.usda' --exclude='bag' -C "$(dirname "$OUT")" "$(basename "$OUT")" \
    -C "$REPO" $(cd "$REPO" && ls results/runs/d1_3_dev_s*.json* 2>/dev/null)
ls -la "$OUT.tgz"
stamp "done"
