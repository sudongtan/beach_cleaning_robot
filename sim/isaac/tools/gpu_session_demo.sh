#!/bin/bash
# REQUIRES_GPU
# D1 2-seed demo, the Isaac side (notes/briefs/D1_demo.md §3.2, §4): the same pipeline commit, components and
# seeds as the laptop's Gazebo row d1_demo_gz, through the bench runner on Isaac. Restartable: markers in
# OUT/.done (and OUT/runs/.done, OUT/video/.done from gpu_session_d1_3.sh), log OUT/session.log.
#
#   cd /workspace/beach && SIM_CAP=3600 bash sim/isaac/tools/gpu_session_demo.sh /workspace/demo   # full runs
#   SIM_CAP=1500 ...                  the short option (D1_questions.md 23 (b))
#   SEEDS=6 ...                       one seed per instance: two instances in parallel, same cost, half the wall time
#   VIDEO_SIM_S=<s> ...               then the video run (§5b): seed VIDEO_SEED (3), frames on, sim cap = the end of the
#                                     Gazebo clip's window (its first store + ~10 s, from the laptop's D1 log); unset = no video
#
# Steps: 0 question 10's limits are in bench.yaml (else Isaac runs on Gazebo's wall limits: refuse);
#        1 P0 = host setup + robot import + ROS workspace + controller check (gpu_session_d1.sh, as the probe session);
#        2 the measured runs (gpu_session_d1_3.sh: health gate per run, row d1_demo_isaac, ground-truth components);
#        3 the video run (never a measured one: rendering slows the sim), frames tarred once, a frame sheet to look at;
#        4 one tarball of everything except the frames.
# A '=== ... RTF' line every RTF_EVERY_S wall s from the running app's status.json (progress checks, CLAUDE.md).
set -uo pipefail
OUT=${1:-/workspace/demo}
REPO=${REPO:-/workspace/beach}
export BEACH_D0_LAPTOP_DIR=${BEACH_D0_LAPTOP_DIR:-/workspace/d0_from_laptop}
D1=${D1:-/workspace/d1}                                  # P0's out dir: robot import, setup state, controllers
APP_RUNS=${APP_RUNS:-$D1/runs}
SIM_CAP=${SIM_CAP:-}
SEEDS=${SEEDS:-"3 6"}
ROW=${ROW:-d1_demo_isaac}
VIDEO_SEED=${VIDEO_SEED:-3}
VIDEO_SIM_S=${VIDEO_SIM_S:-}
VIDEO_EVERY_S=${VIDEO_EVERY_S:-0.1}
REQUIRE_Q10=${REQUIRE_Q10:-1}
RTF_EVERY_S=${RTF_EVERY_S:-300}
S="$REPO/sim/isaac/tools"
mkdir -p "$OUT/.done"
exec > >(tee -a "$OUT/session.log") 2>&1
stamp() { echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }
done_() { [ -f "$OUT/.done/$1" ]; }
mark() { date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/.done/$1"; }

case "$SIM_CAP" in
    ''|*[!0-9.]*) stamp "FAILED: set SIM_CAP (3600 = full runs, 1500 = the short option; D1_questions.md 23)"; exit 2 ;;
esac
stamp "D1 demo session start; repo $REPO ($(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo '?')); out $OUT; row $ROW; seeds $SEEDS; sim cap $SIM_CAP s; video ${VIDEO_SIM_S:-off}"

# 0. question 10: Isaac's wall limits must be scaled (bench.yaml limits_by_sim.isaac), or a run ends as `stall`
# after ~86 s of sim without progress and a 3600 s run hits the 200 min wall cap at ~1700 s of sim
if [ "$REQUIRE_Q10" = 1 ] && ! grep -q '^ *limits_by_sim:' "$REPO/bench/bench.yaml"; then
    stamp "FAILED: bench.yaml has no limits_by_sim (question 10's patch, notes/briefs/D1_q10.patch, not applied)"
    exit 2
fi

rtf_watch() {   # background: the running app's RTF every RTF_EVERY_S wall s
    while sleep "$RTF_EVERY_S"; do
        for f in "$APP_RUNS"/seed_*/app/status.json; do
            [ -f "$f" ] && [ $(( $(date +%s) - $(stat -c %Y "$f" 2>/dev/null || stat -f %m "$f") )) -lt 60 ] || continue
            stamp "RTF $(basename "$(dirname "$(dirname "$f")")"): $(cat "$f" | cut -c1-160)"
        done
    done
}
rtf_watch &
WATCH=$!
# the watcher's sleep holds the log pipe open: stop it and its children on exit
trap 'pkill -P $WATCH 2>/dev/null; kill $WATCH 2>/dev/null' EXIT

# 1. P0 (as gpu_session_probes.sh): host, robot import, ROS workspace, controllers; judged by probe_session.py p0
if ! done_ p0; then
    stamp "step 1: P0 (gpu_session_d1.sh, pick / visual / system-env steps skipped)"
    SKIP=pick_frames,pick_video,visual,controllers_system bash "$S/gpu_session_d1.sh" "$D1"
    if python3 "$S/probe_session.py" p0 "$OUT" --d1 "$D1"; then
        mark p0
    else
        stamp "FAILED: P0 (see $D1/session.log)"; exit 1
    fi
fi

D13() { REPO=$REPO APP_RUNS=$APP_RUNS SETUP_STATE="$D1/setup_state" PAR="" bash "$S/gpu_session_d1_3.sh" "$@"; }

# 2. the measured runs (no frames: bridge.yaml as committed)
mkdir -p "$OUT/runs/.done"
[ -f "$D1/.done/ros" ] && [ ! -f "$OUT/runs/.done/build" ] && cp "$D1/.done/ros" "$OUT/runs/.done/build"   # P0 built it
if ! done_ runs; then
    stamp "step 2: measured runs, seeds $SEEDS, sim cap $SIM_CAP s (row $ROW)"
    if ROW=$ROW SEEDS=$SEEDS SIM_CAP=$SIM_CAP BEACH_BRIDGE_OVERRIDES='' D13 "$OUT/runs"; then
        mark runs
    else
        stamp "FAILED: measured runs (health gate or build; see $OUT/runs/session.log)"; exit 1
    fi
fi

# 3. the video run (D1_demo.md §5b): seed VIDEO_SEED to the Gazebo clip's window end, frames on
if [ -n "$VIDEO_SIM_S" ] && ! done_ video; then
    stamp "step 3: video run, seed $VIDEO_SEED, sim cap $VIDEO_SIM_S s, a frame every $VIDEO_EVERY_S sim s"
    FR="$OUT/video_frames"
    mkdir -p "$OUT/video/.done"
    cp "$OUT/runs/.done/build" "$OUT/video/.done/build" 2>/dev/null
    rm -rf "$FR"
    OVR="{\"frames\":{\"enabled\":true,\"dir\":\"$FR\",\"every_s\":$VIDEO_EVERY_S}}"
    # rendering slows the sim: the health check's 20 sim s take longer (HEALTH_MAX_WALL)
    if ROW="${ROW}_video" SEEDS=$VIDEO_SEED SIM_CAP=$VIDEO_SIM_S BEACH_BRIDGE_OVERRIDES=$OVR \
            HEALTH_MAX_WALL=${VIDEO_HEALTH_MAX_WALL:-900} D13 "$OUT/video"; then
        n=$(ls "$FR"/rgb_*.png 2>/dev/null | wc -l)
        stamp "video run: $n frames; RTF with the camera on: $(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('rtf'))" "$OUT/video/app_$VIDEO_SEED/result.json" 2>/dev/null)"
        SHEET_PY=python3; python3 -c 'import PIL' 2>/dev/null || SHEET_PY=${ISAAC_PYTHON:-/isaac-sim/python.sh}   # Pillow
        "$SHEET_PY" "$S/demo_video.py" sheet --frames "$FR" --out "$OUT/video_sheet.png" > "$OUT/video_sheet.log" 2>&1 \
            && stamp "frame sheet $OUT/video_sheet.png: LOOK before the destroy (the robot and the held item visible?)" \
            || stamp "frame sheet failed (see $OUT/video_sheet.log)"
        tar -czf "$OUT/video_frames.tgz" -C "$OUT" video_frames && ls -la "$OUT/video_frames.tgz"
        md5sum "$OUT/video_frames.tgz" 2>/dev/null || md5 "$OUT/video_frames.tgz"
        mark video
    else
        stamp "video run FAILED (see $OUT/video/session.log); the table ships without the video (§5b)"
    fi
fi

stamp "tarball (download, md5, look before any destroy)"
tar -czf "$OUT.tgz" --exclude='video_frames' --exclude='*.tgz' --exclude='*.usd' --exclude='*.usda' --exclude='bag' --exclude='sensors' \
    -C "$(dirname "$OUT")" "$(basename "$OUT")" \
    -C "$REPO" $(cd "$REPO" && ls -d results/runs/${ROW}_s*.json* results/runs/${ROW}_video_s*.json* \
                 results/bench/$ROW results/bench/${ROW}_video 2>/dev/null)
ls -la "$OUT.tgz"
md5sum "$OUT.tgz" 2>/dev/null || md5 "$OUT.tgz"
stamp "done"
