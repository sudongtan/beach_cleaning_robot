# Dev container (CPU): ROS 2 Jazzy + Gazebo Harmonic + the workspace's dependencies; builds the workspace and
# runs `make test` (Portfolio v1, CI: .github/workflows/test.yml). Versions: VERSIONS.md.
#   docker build -f docker/dev/Dockerfile -t beach-dev .
#   docker run --rm beach-dev                      # make test
#   docker run --rm -it beach-dev bash             # a shell in the built workspace
FROM ros:jazzy-ros-base-noble

ARG DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# apt: the VERSIONS.md list (Gazebo Harmonic comes with ros-gz) + build and test tools
RUN apt-get update && apt-get install -y --no-install-recommends \
        git curl unzip python3-vcstool python3-colcon-common-extensions python3-pytest \
        python3-numpy python3-scipy python3-yaml python3-pil python3-opencv \
        ros-jazzy-ros-gz ros-jazzy-xacro ros-jazzy-ros2-control ros-jazzy-ros2-controllers \
        ros-jazzy-gz-ros2-control ros-jazzy-pinocchio ros-jazzy-joint-state-publisher \
        ros-jazzy-robot-localization ros-jazzy-vision-msgs ros-jazzy-navigation2 \
        ros-jazzy-moveit ros-jazzy-moveit-py ros-jazzy-pilz-industrial-motion-planner \
        ros-jazzy-simple-grasping \
    && rm -rf /var/lib/apt/lists/*

# libtorch for rl_quadruped_controller (VERSIONS.md "C++ libraries")
RUN curl -fsSL -o /tmp/libtorch.zip \
        https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.5.0%2Bcpu.zip \
    && echo "848ae52a422bf0bf94fd2ba2b048bb6c3e416f385cef390640760bd0baf7a40e  /tmp/libtorch.zip" | sha256sum -c - \
    && unzip -q /tmp/libtorch.zip -d /opt && rm /tmp/libtorch.zip
ENV Torch_DIR=/opt/libtorch

# the workspace: this repo + the pinned third-party repos (patches/setup_deps.sh)
WORKDIR /ws
COPY . /ws/src/beach_cleaning_robot
RUN rm -rf /ws/src/beach_cleaning_robot/.git-private \
    && /ws/src/beach_cleaning_robot/patches/setup_deps.sh \
    && apt-get update && rosdep update --rosdistro jazzy \
    && rosdep install --from-paths src --ignore-src -r -y --rosdistro jazzy \
    && rm -rf /var/lib/apt/lists/*
# at most BUILD_JOBS compilers at once (one per package): unbounded, 8 cc1plus (~1-2 GB each with libtorch)
# filled a 15 GB laptop and the OOM killer took the desktop session (2026-11-24); CI runners have 7 GB
ARG BUILD_JOBS=2
RUN source /opt/ros/jazzy/setup.bash \
    && MAKEFLAGS=-j1 colcon build --parallel-workers ${BUILD_JOBS} \
       --cmake-args -DCMAKE_BUILD_TYPE=Release --event-handlers console_direct- \
    && rm -rf build log

WORKDIR /ws/src/beach_cleaning_robot
ENV WS_SETUP=/ws/install/setup.bash
CMD ["make", "test"]
