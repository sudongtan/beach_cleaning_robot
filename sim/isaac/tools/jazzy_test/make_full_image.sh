#!/bin/bash
# Mac, repo root: build `beach-jazzy-full` from `beach-jazzy-test` by running the GPU host's own
# setup_ros_host.sh in it (workspace + deps.repos + patches, rosdep for every package, --symlink-install build),
# as on the host. Skipped here: apt_ros (ROS is in the image), libtorch (x86 zip; Docker on the Mac is arm64),
# so the torch-based rl_quadruped_controller gets a COLCON_IGNORE (the fake Isaac has no controller manager).
# The full-stack rehearsal (run_full_rehearsal.sh) runs in that image.
#   bash sim/isaac/tools/jazzy_test/make_full_image.sh        (~15-20 min, network)
set -euo pipefail
docker rm -f beach_full_build > /dev/null 2>&1 || true
docker run --name beach_full_build -v "$PWD":/src:ro beach-jazzy-test bash -c '
  set -eo pipefail
  mkdir -p /workspace/beach /workspace/setup_state
  tar -C /src --exclude=./.git --exclude=./.git-private --exclude=./results --exclude="*/__pycache__" -cf - . \
    | tar -C /workspace/beach -xf -
  touch /workspace/setup_state/apt_ros.done /workspace/setup_state/libtorch.done
  apt-get update > /dev/null
  # the host script, with its markers: host_check, workspace, rosdep, build (rl controller ignored, see above)
  mkdir -p /workspace/ros2_ws/src
  STATE=/workspace/setup_state bash /workspace/beach/sim/isaac/tools/setup_ros_host.sh /workspace/beach /workspace/ros2_ws \
    > /workspace/setup_state/first.log 2>&1 || true
  # first pass stops at the build (no torch): ignore the torch package, build again
  touch /workspace/ros2_ws/src/quadruped_ros2_control/controllers/rl_quadruped_controller/COLCON_IGNORE
  STATE=/workspace/setup_state TORCH_CMAKE=libtorch bash /workspace/beach/sim/isaac/tools/setup_ros_host.sh \
    /workspace/beach /workspace/ros2_ws > /workspace/setup_state/second.log 2>&1
  tail -5 /workspace/setup_state/second.log
  rm -rf /var/lib/apt/lists/*'
docker commit beach_full_build beach-jazzy-full > /dev/null
docker rm beach_full_build > /dev/null
echo "image beach-jazzy-full ready"
