#!/bin/bash
# REQUIRES_GPU
# GPU session D1-3 (notes/briefs/D1.md §8): the full stack (bench runner, `make run SIM=isaac`, b5_single's
# components) on dev scene 101, then seed 3, each to a normal end within SIM_CAP sim seconds; then RTF per
# stack with 1, 2, 3 stacks in parallel (parallel_rtf.sh). Restartable: markers in OUT/.done, log OUT/session.log.
# Pass (brief): each run ends done / sim_cap / wall_cap / fell, recorder JSON final, 0 tracebacks (runner counts
# them before the stop).
# Health gate (D1_probes.md §1.4, D1_demo.md §3.2): while the runner runs, the run's launch log is watched for the
# stand-up; then health_check.py (~20 s of sim) on the runner's domain. On HEALTH FAIL the run is stopped (runner,
# its recorder / bag, stop_sim.sh), not marked, and the session exits 1: a broken run costs minutes, not hours.
# HEALTH=0 = off. The app's result.json / status.json (RTF) are copied to OUT/app_<seed>/ after each run (the app's
# run dir is per seed: a later run on the same seed overwrites it).
#
#   cd /workspace/beach && bash sim/isaac/tools/gpu_session_d1_3.sh /workspace/d1_3
#   ROW=d1_demo_isaac SEEDS=6 SIM_CAP=3600 PAR="" bash ...     (gpu_session_demo.sh)
set -uo pipefail
# the stage (d1_stage.py) reads the URDF from the laptop files; the bench runner and the stacks inherit this
# (2026-11-25: unset in step C -> FileNotFoundError /root/d0_from_laptop/urdf/...)
export BEACH_D0_LAPTOP_DIR=${BEACH_D0_LAPTOP_DIR:-/workspace/d0_from_laptop}
OUT=${1:-/workspace/d1_3}
REPO=${REPO:-/workspace/beach}
WS=${WS:-/workspace/ros2_ws}
SIM_CAP=${SIM_CAP:-300}            # sim s per dev run (RTF ~0.15 expected: ~35 min wall)
SEEDS=${SEEDS:-"101 3"}
PAR=${PAR-"1 2 3"}                 # unset = 1 2 3; PAR="" = no parallel step (2026-12-01: ":-" ran it anyway)
WINDOW_S=${WINDOW_S:-180}
ROW=${ROW:-d1_3_dev}
HEALTH=${HEALTH:-1}
HEALTH_STANDUP_WAIT_S=${HEALTH_STANDUP_WAIT_S:-1000}   # wall s; > bench.yaml limits_by_sim.isaac.startup_s (900)
HEALTH_MAX_WALL=${HEALTH_MAX_WALL:-300}                # health_check.py: 20 sim s at RTF 0.143 = ~140 wall s
APP_RUNS=${APP_RUNS:-/workspace/d1/runs}               # isaac.launch.py's default run_dir root (seed_<N>/app)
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

# the runner's ROS domain (bench.yaml env ROS_DOMAIN_ID): the health check must listen there
DOMAIN=$(sed -n 's/^ *ROS_DOMAIN_ID: *"*\([0-9][0-9]*\)"*.*/\1/p' "$REPO/bench/bench.yaml" | head -1)
[ -n "$DOMAIN" ] || { echo "no ROS_DOMAIN_ID in $REPO/bench/bench.yaml" >&2; exit 1; }

stamp "D1-3 session start; repo $REPO; out $OUT; row $ROW; seeds $SEEDS; sim cap $SIM_CAP s; health gate $HEALTH"

health_gate() {   # health_gate SEED RUNNER_PID: 0 = healthy or no stand-up (the runner judges that); 1 = HEALTH FAIL
    local seed=$1 rpid=$2 dir="" t0=$SECONDS rc
    while kill -0 "$rpid" 2>/dev/null && [ $((SECONDS - t0)) -lt "$HEALTH_STANDUP_WAIT_S" ]; do
        for d in $(ls -td "$REPO/results/bench/$ROW/${ROW}_s${seed}_"*/ 2>/dev/null); do
            # this run's log dir only (created after the start marker), once it has stood up
            [ "$d" -nt "$OUT/.start_$seed" ] && grep -q "stand-up done" "$d/launch.log" 2>/dev/null && { dir=$d; break; }
        done
        [ -n "$dir" ] && break
        sleep 5
    done
    [ -z "$dir" ] && { stamp "run $seed: no stand-up seen by the health gate (the runner judges the start)"; return 0; }
    stamp "run $seed: stood up ($((SECONDS - t0)) s after the runner started): health check"
    ( set +u; source "$ROS_SETUP" && source "$WS_SETUP"; set -u
      export ROS_DOMAIN_ID=$DOMAIN ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
      timeout 900 python3 "$REPO/sim/isaac/tools/health_check.py" --log "${dir}launch.log" --out "$OUT/health_$seed.json" \
          --max-wall "$HEALTH_MAX_WALL" ) > "$OUT/health_$seed.log" 2>&1
    rc=$?
    tail -1 "$OUT/health_$seed.log"
    if [ $rc -ne 0 ] && ! kill -0 "$rpid" 2>/dev/null; then
        stamp "run $seed: health check not passed, but the runner had already ended: its run JSON judges the run"
        return 0
    fi
    return $rc
}

stop_run() {   # stop_run SEED RUNNER_PID: the runner, its recorder and sensor bag (own sessions; by PID), the stack
    local seed=$1 rpid=$2 pid
    kill -TERM "$rpid" 2>/dev/null
    for _ in $(seq 20); do kill -0 "$rpid" 2>/dev/null || break; sleep 1; done
    kill -KILL "$rpid" 2>/dev/null
    for pid in $(ps -eo pid=,args= | awk -v d="$REPO/results/bench/$ROW" \
            '($2 ~ /^python3/ && /bench\/recorder.py/) || (/ros2 bag record/ && index($0, d)) {print $1}'); do
        kill -INT "$pid" 2>/dev/null
    done
    sleep 5
    bash "$REPO/sim/isaac/tools/stop_sim.sh" > "$OUT/stop_health_$seed.txt" 2>&1
    tail -1 "$OUT/stop_health_$seed.txt"
}

save_app() {   # save_app SEED: the app's result.json / status.json (RTF, sim s, frames) before a later run overwrites them
    mkdir -p "$OUT/app_$1"
    cp "$APP_RUNS/seed_$1/app/result.json" "$APP_RUNS/seed_$1/app/status.json" "$OUT/app_$1/" 2>/dev/null
    python3 -c "import json,sys; r=json.load(open(sys.argv[1])); print('app: sim_s', r.get('sim_s'), 'rtf', r.get('rtf'), \
        'stopped_by', r.get('stopped_by'), 'frames', (r.get('frames') or {}).get('frames'))" "$OUT/app_$1/result.json" 2>/dev/null \
        || echo "app: no result.json under $APP_RUNS/seed_$1/app"
}

if ! done_ build; then
    stamp "step 1: rebuild the workspace (setup_ros_host.sh)"
    STATE=${SETUP_STATE:-/workspace/d1/setup_state} bash "$REPO/sim/isaac/tools/setup_ros_host.sh" "$REPO" "$WS" \
        > "$OUT/build.log" 2>&1 && { tail -3 "$OUT/build.log"; mark build; } || { stamp "FAILED: build (see build.log)"; exit 1; }
fi

for seed in $SEEDS; do
    done_ "run_$seed" && continue
    stamp "step: full stack, seed $seed (bench runner, row $ROW, sim cap $SIM_CAP s)"
    J="$REPO/results/runs/${ROW}_s$seed.json"
    # no marker but an earlier run JSON (a cleared marker = a deliberate rerun): the runner would skip the seed
    # ("run JSON exists, skipped"; 2026-11-25), so keep the old one apart
    if [ -f "$J" ]; then mv "$J" "$J.prev_$(date -u +%Y%m%dT%H%M%SZ)"; stamp "earlier $J kept as .prev_*"; fi
    touch "$OUT/.start_$seed"; sleep 1                 # the health gate takes only log dirs newer than this
    ( set +u; source "$ROS_SETUP" && source "$WS_SETUP"; set -u
      cd "$REPO" && exec python3 bench/runner.py --sim isaac --seeds "$seed" --row "$ROW" --no-report \
          --sim-cap "$SIM_CAP" --components "$COMPONENTS" ) > "$OUT/runner_$seed.log" 2>&1 &
    RPID=$!
    if [ "$HEALTH" = 1 ] && ! health_gate "$seed" "$RPID"; then
        stamp "run $seed: HEALTH FAIL: stopping the run (see $OUT/health_$seed.log)"
        stop_run "$seed" "$RPID"
        save_app "$seed"
        date -u +%FT%TZ > "$OUT/health_fail_$seed"
        stamp "run $seed: not marked; session stopped: look before anything else (D1_probes.md §1.1)"
        exit 1
    fi
    wait "$RPID"
    tail -5 "$OUT/runner_$seed.log"
    save_app "$seed"
    if python3 "$REPO/sim/isaac/tools/judge_run.py" "$J"; then mark "run_$seed"; else stamp "run $seed: not passed (see $J)"; mark "run_$seed"; fi
done

for n in $PAR; do
    done_ "par_$n" && continue
    stamp "step: $n stack(s) in parallel, RTF over $WINDOW_S s"
    REPO=$REPO WS=$WS bash "$REPO/sim/isaac/tools/parallel_rtf.sh" "$n" "$OUT/par_$n" "$WINDOW_S" 2>&1 | tee "$OUT/par_$n.log"
    mark "par_$n"
done

stamp "tarball (download and look before any destroy)"
# the run JSONs + event logs, and the runner's per-run logs (launch log, recorder JSON) without the sensor bags
tar -czf "$OUT.tgz" --exclude='*.usd' --exclude='*.usda' --exclude='bag' --exclude='sensors' \
    -C "$(dirname "$OUT")" "$(basename "$OUT")" \
    -C "$REPO" $(cd "$REPO" && ls -d results/runs/${ROW}_s*.json* results/bench/$ROW 2>/dev/null)
ls -la "$OUT.tgz"
stamp "done"
