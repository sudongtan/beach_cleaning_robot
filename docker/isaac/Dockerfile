# Isaac Sim 6.2 + ROS 2 Jazzy + the workspace, for later D1 sessions and D2 (D1 brief §5, question 5).
# WRITTEN, NOT BUILT in D1 (default of D1_questions.md item 5): it mirrors sim/isaac/tools/setup_ros_host.sh,
# which is what the D1 sessions run. Build from the repo root (needs a GPU host only to run, not to build):
#   docker build -f docker/isaac/Dockerfile -t beach-isaac:d1 .
FROM nvcr.io/nvidia/isaac-sim:6.2.0
USER root
ENV DEBIAN_FRONTEND=noninteractive
COPY . /workspace/beach
# the same steps, markers and pins as the GPU sessions (ROS apt source 1.2.0, libtorch 2.5.0+cpu, deps.repos)
RUN STATE=/workspace/setup_state bash /workspace/beach/sim/isaac/tools/setup_ros_host.sh /workspace/beach /workspace/ros2_ws
ENV Torch_DIR=/workspace/libtorch
WORKDIR /workspace/beach
