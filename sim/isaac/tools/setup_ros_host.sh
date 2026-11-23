#!/bin/bash
# REQUIRES_GPU (runs on the vast.ai host, inside the nvcr.io/nvidia/isaac-sim:6.2.0 container)
# ROS 2 Jazzy + our workspace next to Isaac Sim (D1 brief §5). Restartable: each step leaves a marker in
# $STATE and is skipped on a rerun; delete the marker to redo a step. Logs and timings in $STATE/setup.log.
#
#   bash sim/isaac/tools/setup_ros_host.sh [/workspace/beach] [/workspace/ros2_ws]
#
# The repo is rsynced to $REPO (D0 runbook); this links it into the workspace as src/beach_cleaning_robot,
# imports deps.repos next to it (patches/setup_deps.sh), installs libtorch (VERSIONS.md) and builds.
# Not built here: Gazebo (no gz on the GPU host): legubiao's gz_quadruped_hardware gets a COLCON_IGNORE,
# and rosdep skips the gz keys of sim_bridge_gazebo, which is still built (the robot_lab policy files and
# ground_truth.py live there).
# Sources: apt setup = docs.ros.org Jazzy "Ubuntu (deb packages)" (ros2/ros2_documentation jazzy,
# _Apt-Repositories.rst: the ros2-apt-source package; pinned to 1.2.0, the version in the ros:jazzy image).
set -eo pipefail
REPO=${1:-/workspace/beach}
WS=${2:-/workspace/ros2_ws}
STATE=${STATE:-/workspace/setup_state}
ROS_APT_SOURCE_VERSION=${ROS_APT_SOURCE_VERSION:-1.2.0}
TORCH_URL='https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.5.0%2Bcpu.zip'
TORCH_SHA256=848ae52a422bf0bf94fd2ba2b048bb6c3e416f385cef390640760bd0baf7a40e
TORCH_DIR=${TORCH_DIR:-/workspace/libtorch}
# Torch for the build: `isaac` = Isaac's bundled torch through sim/isaac/tools/isaac_torch (the controllers
# run in Isaac's process, which has that torch loaded: D1-1), `libtorch` = $TORCH_DIR; auto = isaac if present
ISAAC_TORCH=${ISAAC_TORCH:-/isaac-sim/extsDeprecated/omni.isaac.ml_archive/pip_prebundle/torch}
TORCH_CMAKE=${TORCH_CMAKE:-auto}
# Optional Ubuntu mirror (D1-1: archive.ubuntu.com gave 15-45 kB/s from the vast.ai host, 220 MB of debs;
# http://mirrors.edge.kernel.org/ubuntu/ gave ~470 kB/s). Empty = the image's sources unchanged.
APT_MIRROR=${APT_MIRROR:-}
APT_SOURCES=${APT_SOURCES:-/etc/apt/sources.list.d/ubuntu.sources}
# gz-only keys (sim_bridge_gazebo exec_depends) and packages not built here
SKIP_KEYS="ros_gz_sim ros_gz_bridge gz_transport_vendor gz_msgs_vendor gz_quadruped_hardware gz_ros2_control"
APT_PKGS="ros-jazzy-ros-base ros-dev-tools ros-jazzy-ros2-control ros-jazzy-rosbag2-storage-mcap python3-pip python3-numpy python3-pil python3-yaml unzip rsync"   # ros2-control: the `ros2 control` CLI; numpy/pil/yaml: sim/gazebo/load_scene.py (manifests)

SUDO=""; [ "$(id -u)" -ne 0 ] && [ -z "${MIRROR_ONLY:-}" ] && SUDO=sudo
set_mirror() {   # point the deb822 Ubuntu sources (archive + security) at $APT_MIRROR, keep a .orig copy
  [ -n "$APT_MIRROR" ] || return 0
  [ -f "$APT_SOURCES" ] || { echo "ERROR: no $APT_SOURCES"; return 1; }
  [ -f "$APT_SOURCES.orig" ] || $SUDO cp "$APT_SOURCES" "$APT_SOURCES.orig"
  $SUDO sed -i.bak -E "s#^URIs: http://(archive|security)\.ubuntu\.com/ubuntu/?\$#URIs: ${APT_MIRROR%/}/#" "$APT_SOURCES" && $SUDO rm -f "$APT_SOURCES.bak"
  echo "apt mirror: $(grep '^URIs' "$APT_SOURCES" | tr '\n' ' ')"
}
[ -n "${MIRROR_ONLY:-}" ] && { set_mirror; exit $?; }   # tests

mkdir -p "$STATE"
LOG=$STATE/setup.log
exec > >(tee -a "$LOG") 2>&1
export DEBIAN_FRONTEND=noninteractive
echo "=== setup_ros_host.sh $(date -u +%FT%TZ) repo=$REPO ws=$WS"

step() {   # step NAME CMD...: run once, time it, leave a marker
  local name=$1; shift
  if [ -e "$STATE/$name.done" ]; then echo "--- $name: done before, skipped"; return 0; fi
  local t0=$SECONDS
  echo "--- $name: start"
  "$@"
  echo "$(( SECONDS - t0 )) s" > "$STATE/$name.done"
  echo "--- $name: done in $(( SECONDS - t0 )) s"
}

host_check() {
  . /etc/os-release
  echo "os: $PRETTY_NAME, arch $(uname -m), python3 $(python3 --version 2>&1)"
  [ "${VERSION_CODENAME:-}" = noble ] || { echo "ERROR: Jazzy needs Ubuntu 24.04 (noble), got ${VERSION_CODENAME:-?}"; exit 1; }
  [ -d "$REPO/packages" ] || { echo "ERROR: no repo at $REPO (rsync it first, sim/isaac/README.md)"; exit 1; }
}

apt_ros() {
  set_mirror
  $SUDO apt-get update
  $SUDO apt-get install -y software-properties-common curl locales
  $SUDO add-apt-repository -y universe
  $SUDO locale-gen en_US en_US.UTF-8 && $SUDO update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8
  curl -fL -o /tmp/ros2-apt-source.deb "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.noble_all.deb"
  $SUDO dpkg -i /tmp/ros2-apt-source.deb
  $SUDO apt-get update
  # shellcheck disable=SC2086
  $SUDO apt-get install -y $APT_PKGS
}

workspace() {
  mkdir -p "$WS/src"
  ln -sfn "$REPO" "$WS/src/beach_cleaning_robot"
  # through the link: setup_deps.sh imports into the parent of the repo path it is called from (= $WS/src)
  bash "$WS/src/beach_cleaning_robot/patches/setup_deps.sh"
  touch "$WS/src/quadruped_ros2_control/hardwares/gz_quadruped_hardware/COLCON_IGNORE"
}

rosdep_install() {
  [ -e /etc/ros/rosdep/sources.list.d/20-default.list ] || $SUDO rosdep init
  rosdep update
  # shellcheck disable=SC1091
  source /opt/ros/jazzy/setup.bash
  rosdep install --from-paths "$WS/src" --ignore-src -r -y --skip-keys "$SKIP_KEYS"
}

libtorch() {
  curl -fL -o /tmp/libtorch.zip "$TORCH_URL"
  echo "$TORCH_SHA256  /tmp/libtorch.zip" | sha256sum -c -
  rm -rf "$TORCH_DIR" && unzip -q /tmp/libtorch.zip -d "$(dirname "$TORCH_DIR")"
  [ "$(dirname "$TORCH_DIR")/libtorch" = "$TORCH_DIR" ] || mv "$(dirname "$TORCH_DIR")/libtorch" "$TORCH_DIR"
  rm -f /tmp/libtorch.zip
}

build() {
  # shellcheck disable=SC1091
  source /opt/ros/jazzy/setup.bash
  cd "$WS"
  local torch_dir=$TORCH_DIR
  if [ "$TORCH_CMAKE" = isaac ] || { [ "$TORCH_CMAKE" = auto ] && [ -e "$ISAAC_TORCH/lib/libtorch_cpu.so" ]; }; then
    torch_dir=$REPO/sim/isaac/tools/isaac_torch
  fi
  echo "torch for the build: $torch_dir"
  ISAAC_TORCH="$ISAAC_TORCH" Torch_DIR="$torch_dir" colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release \
    --event-handlers console_cohesion+ 2>&1 | tail -40
  [ -e "$WS/install/sim_bridge_isaac/share/sim_bridge_isaac/package.xml" ] || { echo "ERROR: sim_bridge_isaac not built"; exit 1; }
}

step host_check host_check
step apt_ros apt_ros
step workspace workspace
step rosdep rosdep_install
step libtorch libtorch
rm -f "$STATE/build.done"                         # always rebuild: the code may have changed (rsync)
step build build
echo "=== setup_ros_host.sh done $(date -u +%FT%TZ); step times:"
for f in "$STATE"/*.done; do echo "  $(basename "$f" .done): $(cat "$f")"; done
echo "SETUP OK"
