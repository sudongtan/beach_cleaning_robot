#!/bin/bash
# ISAAC_PYTHON for the launch test: runs d1_stage.py with python3 (usd-core in the image), and isaac_app.py
# through app_stub_runner.py (stub Isaac, real rclpy), paced to real time.
D=$(cd "$(dirname "$0")" && pwd)
# Like Isaac's python.sh with isaac_ros_env:=bundled: no ROS_DISTRO in the environment -> it brings its own
# ROS (here: the container's Jazzy + workspace). STUB_START_DELAY: Kit's start-up time (D1-1: ~25 s per launch).
if [ -z "${ROS_DISTRO:-}" ]; then
  set +u; source /opt/ros/jazzy/setup.bash; [ -f /ws/install/setup.bash ] && source /ws/install/setup.bash
fi
case "$1" in
  */isaac_app.py) shift; sleep "${STUB_START_DELAY:-0}"
    # FAKE_ISAAC_ROOT: run the stub as "<root>/kit/python/bin/python3 <root>/stub/isaac_app.py" (symlinks),
    # the command line stop_sim.sh recognises the real app by (STOP_SIM_ISAAC=<root>; rehearsal test)
    if [ -n "${FAKE_ISAAC_ROOT:-}" ]; then
      STUB_RTF=1 exec "$FAKE_ISAAC_ROOT/kit/python/bin/python3" "$FAKE_ISAAC_ROOT/stub/isaac_app.py" "$@"
    fi
    STUB_RTF=1 exec python3 "$D/app_stub_runner.py" "$@" ;;
  *) exec python3 "$@" ;;
esac
