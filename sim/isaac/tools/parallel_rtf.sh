#!/bin/bash
# REQUIRES_GPU
# D1-3 (notes/briefs/D1.md §8): RTF per stack with N stacks in parallel on one GPU host. Each stack is
# sim.launch.py sim:=isaac (app, controllers, adapter) + the safety supervisor on its own ROS_DOMAIN_ID, seed
# and run dir; once every app is stepping, the apps' status.json RTF is sampled over WINDOW_S wall seconds;
# then each stack is stopped on its own (stop_sim.sh STOP_SIM_DOMAIN). Prints one line per stack and the sum.
#
#   parallel_rtf.sh N OUT [WINDOW_S]        (seeds PAR_SEEDS 3 5 7 ..., domains 81..; env as gpu_session_d1_2.sh)
set -uo pipefail
# the stage (d1_stage.py) reads the URDF from the laptop files; the bench runner and the stacks inherit this
# (2026-11-25: unset in step C -> FileNotFoundError /root/d0_from_laptop/urdf/...)
export BEACH_D0_LAPTOP_DIR=${BEACH_D0_LAPTOP_DIR:-/workspace/d0_from_laptop}
N=${1:?N stacks}
OUT=${2:?out dir}
WINDOW_S=${3:-120}
REPO=${REPO:-/workspace/beach}
WS=${WS:-/workspace/ros2_ws}
ROBOT_USD=${ROBOT_USD:-/workspace/d1/robot_usd}
PAR_SEEDS=(${PAR_SEEDS:-3 5 7 9})          # own name: callers often have SEEDS set (D1-3 rehearsal)
START_WAIT_S=${START_WAIT_S:-900}
set +u; source /opt/ros/jazzy/setup.bash && source "$WS/install/setup.bash"; set -u   # D1-1: setup.bash under -u
mkdir -p "$OUT"
start() {   # start K: stack K in the background
    local k=$1 seed=${PAR_SEEDS[$(( $1 - 1 ))]} dom=$(( 80 + $1 )) d="$OUT/stack$1"
    mkdir -p "$d"
    ( cd "$REPO" && python3 sim/gazebo/load_scene.py --seed "$seed" > "$d/scene.log" 2>&1 )
    local m="$REPO/sim/gazebo/worlds/generated/scene_${seed}.manifest.yaml"
    local safety; safety=$(ros2 pkg prefix safety)/share/safety/config/safety.yaml
    ROS_DOMAIN_ID=$dom ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST setsid bash -c "
        ros2 launch bringup sim.launch.py sim:=isaac scene:=$m headless:=true locomotion:=legubiao_robot_lab \
            robot_usd:=$ROBOT_USD run_dir:=$d/run &
        ros2 run safety supervisor --ros-args --params-file $safety -p use_sim_time:=true &
        wait" >> "$d/launch.log" 2>&1 &
}
rtf() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['rtf'])" "$1" 2>/dev/null; }
simt() { python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['sim_t'], d['wall_s'])" "$1" 2>/dev/null; }

# staggered: each stack starts once the one before is stepping. 2026-11-25: two apps starting together needed 344 s
# to be ready, past the attach server's 240 s start-up limit; stack 2 never stepped. The RTF window below still
# starts only once every stack steps, so staggering changes nothing in the measurement.
t0=$SECONDS
for k in $(seq "$N"); do
    start "$k"
    for _ in $(seq $(( START_WAIT_S / 5 ))); do
        grep -q "isaac_app: stepping" "$OUT/stack$k/launch.log" 2>/dev/null && break
        sleep 5
    done
    echo "stack$k stepping after $(( SECONDS - t0 )) s"
done
for _ in $(seq $(( START_WAIT_S / 5 ))); do
    ready=0
    for k in $(seq "$N"); do grep -q "isaac_app: stepping" "$OUT/stack$k/launch.log" 2>/dev/null && ready=$(( ready + 1 )); done
    [ "$ready" -eq "$N" ] && break
    sleep 5
done
echo "stacks stepping: $ready / $N after $(( SECONDS - t0 )) s"
declare -A a0
for k in $(seq "$N"); do a0[$k]=$(simt "$OUT/stack$k/run/app/status.json"); done
sleep "$WINDOW_S"
sum=0
for k in $(seq "$N"); do
    read -r s0 w0 <<< "${a0[$k]:-0 0}"
    read -r s1 w1 <<< "$(simt "$OUT/stack$k/run/app/status.json" || echo '0 0')"
    r=$(python3 -c "import sys; s0,w0,s1,w1=map(float,sys.argv[1:]); print(round((s1-s0)/(w1-w0),4) if w1>w0 else 0.0)" "$s0" "$w0" "$s1" "$w1")
    echo "stack$k seed ${PAR_SEEDS[$(( k - 1 ))]} domain $(( 80 + k )): RTF over the window $r (whole run $(rtf "$OUT/stack$k/run/app/status.json"))"
    sum=$(python3 -c "print(round($sum + $r, 4))")
done
echo "N=$N sum of RTF $sum"
echo "=== stop_sim $(date -u +%FT%TZ)" | tee -a "$OUT"/stack*/launch.log > /dev/null
for k in $(seq "$N"); do STOP_SIM_DOMAIN=$(( 80 + k )) bash "$REPO/sim/isaac/tools/stop_sim.sh" | tail -1; done
