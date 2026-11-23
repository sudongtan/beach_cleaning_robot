#!/bin/bash
# REQUIRES_GPU (runs on the GPU host; tested on the Mac with stand-in processes)
# Stop every Isaac / ROS stack process of a run by PID: the Isaac app (python.sh -> kit python running
# isaac_app.py), `ros2 launch bringup` / `make run`, Jazzy's nodes and our workspace's nodes. Same
# contract as sim/gazebo/tools/stop_sim.sh (bench/runner.py reads the last line): prints "remaining: N".
# Never pkill -f: it matches the caller's own shell (D0 lessons).
#   STOP_SIM_WS   the workspace install prefix (default /workspace/ros2_ws/install)
#   STOP_SIM_ISAAC  the Isaac root (default /isaac-sim)
WS=${STOP_SIM_WS:-/workspace/ros2_ws/install}
ISAAC=${STOP_SIM_ISAAC:-/isaac-sim}
PAT=" (${ISAAC}/[^ ]*python[^ ]* [^ ]*isaac_app\.py|[^ ]*python3? [^ ]*/opt/ros/jazzy/bin/ros2 launch bringup|make (run|scene) SEED|/opt/ros/jazzy/lib/(nav2_|robot_state_publisher|controller_manager|robot_localization)|[^ ]*python3? ${WS}/[a-z_]+/lib/|${WS}/[a-z_]+/lib/)"
me=$$
list() { ps -eo pid=,args= | awk -v me="$me" -v pp="$PPID" '$1 != me && $1 != pp' | grep -E "$PAT" | grep -v -E 'grep|stop_sim' | awk '{print $1}'; }
pids=$(list)
[ -n "$pids" ] && kill $pids 2>/dev/null
for _ in 1 2 3 4 5 6 7 8; do [ -z "$(list)" ] && break; sleep 1; done
left=$(list)
[ -n "$left" ] && kill -9 $left 2>/dev/null
sleep 1
echo "remaining: $(list | grep -c .)"
