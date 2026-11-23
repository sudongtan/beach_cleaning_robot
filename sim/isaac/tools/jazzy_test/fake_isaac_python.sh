#!/bin/bash
# ISAAC_PYTHON for the launch test: runs d1_stage.py with python3 (usd-core in the image), and isaac_app.py
# through app_stub_runner.py (stub Isaac, real rclpy), paced to real time.
D=$(cd "$(dirname "$0")" && pwd)
case "$1" in
  */isaac_app.py) shift; STUB_RTF=1 exec python3 "$D/app_stub_runner.py" "$@" ;;
  *) exec python3 "$@" ;;
esac
