# Mac-side ROS 2 Jazzy test container for sim_bridge_isaac (D1 brief §7): builds beach_interfaces +
# sim_bridge_isaac and runs the ROS-side tests against a fake Isaac. Not the GPU image (docker/isaac/).
#   docker build -t beach-jazzy-test sim/isaac/tools/jazzy_test
#   docker run --rm -v "$PWD":/src:ro beach-jazzy-test bash /src/sim/isaac/tools/jazzy_test/run_tests.sh
FROM ros:jazzy-ros-base
RUN apt-get update && apt-get install -y --no-install-recommends \
      ros-jazzy-ros2-control ros-jazzy-ros2-controllers ros-jazzy-controller-manager \
      ros-jazzy-robot-state-publisher ros-jazzy-xacro ros-jazzy-vision-msgs ros-jazzy-nav-msgs \
      ros-jazzy-tf2-msgs ros-jazzy-launch-testing-ament-cmake ros-jazzy-ament-cmake-pytest \
      ros-jazzy-ament-cmake-gtest python3-yaml python3-numpy python3-pytest shellcheck \
    && rm -rf /var/lib/apt/lists/*
