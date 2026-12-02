# Versions

Recorded 2026-10-12 on the dev machine (native, no container).

## System

| Component | Version |
|---|---|
| OS | Ubuntu 24.04.5 LTS |
| ROS 2 | Jazzy (`ros-jazzy-ros-base` 0.11.0) |
| Gazebo | Gazebo Sim 8.15.0 (Harmonic), via `ros-jazzy-gz-sim-vendor` 0.0.13 |
| Python | 3.12.3 |
| GPU | none (CPU only) |

## apt packages (ros-jazzy-*)

| Package | Version | Why |
|---|---|---|
| ros-gz | 1.0.24 | Gazebo ↔ ROS bridge, spawning |
| xacro | 2.1.1 | robot description |
| rviz2 | 14.1.24 | visualization |
| ros2-control / controller-manager | 4.48.1 | control framework |
| ros2-controllers | 4.42.1 | joint_trajectory_controller, broadcasters |
| gz-ros2-control | 1.2.20 | Gazebo ros2_control plugin (arm) |
| pinocchio | 4.1.0 | dependency of `basic_quadruped_controller`; reach/collision checks (Python, with coal) |
| joint-state-publisher(-gui) | 2.4.3 | description tools |
| realsense2-description | 4.58.4 | only for the CHAMP candidate (evaluation) |
| robot-localization | 3.8.3 | CHAMP candidate (evaluation); our localization in A4 |
| vision-msgs | 4.1.1 | `/sim/ground_truth/objects`, `/people` (A1b) |
| gz-transport-vendor (Python bindings `gz.transport13`, `gz.msgs10`) | 0.0.9 | sim_bridge_gazebo nodes talk to Gazebo directly (A1b); comes with ros-gz |
| navigation2 (Nav2), incl. `nav2_regulated_pure_pursuit_controller`, `nav2_navfn_planner`, `nav2_velocity_smoother`, `nav2_bt_navigator` | 1.3.13 | navigation (A2): `packages/navigation` |
| moveit, moveit-py, pilz-industrial-motion-planner (OMPL via moveit-planners-ompl, KDL kinematics) | 2.12.4 | arm paths with `planner:=b6` (B6): `packages/grasping/grasping/moveit_node.py`, `moveit_planner.py` |

## Python (system, Ubuntu 24.04 packages)

| Package | Version | Why |
|---|---|---|
| numpy | 1.26.4 | scene generator, terrain (A1) |
| Pillow | 10.2.0 | heightmap / texture export (A1) |
| PyYAML | 6.0.1 | scenes, configs |
| pytest | 7.4.4 | `make test` |

## C++ libraries (manual install)

| Library | Version | Why |
|---|---|---|
| libtorch (CPU, cxx11 ABI) | 2.5.0+cpu, `https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.5.0%2Bcpu.zip` (sha256 `848ae52a422bf0bf94fd2ba2b048bb6c3e416f385cef390640760bd0baf7a40e`), unzipped to `~/libtorch` | `rl_quadruped_controller` (`locomotion:=legubiao_robot_lab`, the default since B4; `locomotion:=legubiao_rl`, HIMLoco policy, A2b). Build with `Torch_DIR=~/libtorch`; at run time `gazebo.launch.py` adds `$Torch_DIR/lib` (default `~/libtorch/lib`) to Gazebo's `LD_LIBRARY_PATH` |

## Runtime downloads

| Asset | Source | Notes |
|---|---|---|
| Walking person | Gazebo Fuel `Mingfei/actor` (`walk.dae`), CC BY 4.0 | downloaded by Gazebo on the first run of a scene with a person, cached in `~/.gz/fuel/` |

## Third-party source repos (pinned in `deps.repos`)

| Repo | Commit | Branch | Notes |
|---|---|---|---|
| [legubiao/quadruped_ros2_control](https://github.com/legubiao/quadruped_ros2_control) | `4dfc15ea73e7e453019a685d2199fd8406c93896` (2026-02-22) | dev | Apache-2.0. Patches in `patches/quadruped_ros2_control/`: `0001` link the Pinocchio 4 imported target, `0002` kp/kd `initial_value`s in `gz_quadruped_hardware`. Not built: ocs2 controller, unitree_sdk2 hardware, unitree_joystick_input (`patches/setup_deps.sh` adds COLCON_IGNORE). `rl_quadruped_controller` is built since A2b (needs libtorch); its policies come from `go2_description/config/{himloco,legged_gym,robot_lab}`. |
| [Interbotix/interbotix_ros_manipulators](https://github.com/Interbotix/interbotix_ros_manipulators) | `01c557d65f781697c3a05bffebafbd3404e03eab` (2025-01-02) | jazzy | BSD-3-Clause. Only `interbotix_xsarm_descriptions` is built (WidowX 250 6DOF meshes); everything else gets COLCON_IGNORE. |

| [mikeferguson/simple_grasping](https://github.com/mikeferguson/simple_grasping) | `a8627a7aa2c94b9332a600178bcc1d89062da0d5` (tag 0.5.0) | ros2 | BSD-3-Clause. C4 offline tool only (`packages/perception/tools/close_sg.py`, the off-the-shelf pose variant); not in any launch file or `package.xml`. Built from source with [mikeferguson/grasping_msgs](https://github.com/mikeferguson/grasping_msgs) `02614fe8e3ef2628ab568b6769afa5748e9147fa` (0.5.0) and [ros-perception/perception_pcl](https://github.com/ros-perception/perception_pcl) `c5e7e72d20cbbc164e9d940f75ae2a6ae5bbf41a` (jazzy; only `pcl_ros`). Same release as apt `ros-jazzy-simple-grasping` 0.5.0, which the Dockerfile installs instead. |

Evaluated but not used: [khaledgabr77/unitree_go2_ros2](https://github.com/khaledgabr77/unitree_go2_ros2) `55ff151632a0220bf3ae0c0772392615d86da7a8` (2026-09-08), kept in `~/ros2_ws/src` with a COLCON_IGNORE.

## D0 prep: Mac (Isaac scene builder, no ROS) and Isaac Sim

Recorded 2026-11-13 on the user's Mac (Apple Silicon, macOS 26.6.2). Venv `~/venvs/beach_isaac` built with uv
from `sim/isaac/requirements-mac.txt` (`notes/briefs/D0_prep.md` §1).

| Component | Version | Why |
|---|---|---|
| Python | 3.12.13 (uv-managed) | Isaac Sim 6.2 bundles 3.12; the laptop has 3.12.3 |
| numpy / Pillow / PyYAML / pytest | 1.26.4 / 10.2.0 / 6.0.1 / 7.4.4 | same as the laptop, so the scene generator gives the same numbers |
| usd-core | 25.11 (= Isaac Sim 6.2's OpenUSD 0.25.11, GPU session 1; was 26.11) | `sim/isaac/load_scene.py`; the 25.11 wheel lacks `shaderDefs.usda`, so the `ShaderSdrCompliance` validator is skipped in the tests |
| Isaac Sim container | `nvcr.io/nvidia/isaac-sim:6.2.0` (Kit SDK 110.4.0; `/isaac-sim/VERSION` = `6.2.0-rc.14+release.52805.02189a84.gl`), OpenUSD 0.25.11, Python 3.12.14 | GPU sessions 2026-11-13 on vast.ai: RTX 4090, driver 595.99.02 (`results/d0_prep/d0_s1/host.txt`) |
| Pinocchio (`pin` wheel) | 4.1.0 (= the laptop's) | D0c Mac tests: runs `grasping.arm`'s planner without ROS |
| Isaac Sim URDF importer | `isaacsim.asset.importer.urdf` in 6.2.0, "URDF USD Converter v0.3.2" (from the output's `customLayerData`) | D0b robot import; physics behind a `Physics` variant set with no default (select `physx`) |
| GPU host, D0b/D0c | vast.ai RTX 4090, driver 595.71.05, same `isaac-sim:6.2.0` image (2026-11-14) | `results/d0/final/host.txt` |
| vastai CLI | 1.11.0 (in the Mac venv) | destroy the instance from the command line (`echo y \| vastai destroy instance ID`) |
| ffmpeg | 9.0.1 (Homebrew, Mac) | `sim/isaac/tools/make_video.sh` |
| Blender | 5.3.0 (hash 02f0899d78e3, 2026-11-10; `brew install --cask blender`, the cask listed 5.2.3) | `sim/isaac/tools/blender_preview.py`: Cycles on Metal (Apple M1 Pro GPU) |

## D1: Isaac bridge (Mac side, 2026-11-23)

| Component | Version | Why |
|---|---|---|
| `ros2-apt-source` | 1.2.0 (noble) | `sim/isaac/tools/setup_ros_host.sh`: the ROS 2 apt repository on the GPU host (docs.ros.org Jazzy method; the version in the `ros:jazzy` image) |
| Jazzy test container | `ros:jazzy-ros-base` (arm64) + ros2_control / controller_manager 4.50.0, joint_trajectory_controller 4.43.1, rviz2, usd-core 26.11 (no aarch64 wheel of 25.11), Pillow; legubiao `4dfc15e` and Interbotix `01c557d` cloned in | `sim/isaac/tools/jazzy_test/`: the bridge's ROS-side tests on the Mac (not the GPU image) |
| `isaac_pd_chain` | ours (`packages/sim_bridge_isaac`) | chainable joint PD for Isaac's in-process `ros2_control` (decisions 2026-11-23) |
| torch for `rl_quadruped_controller` on the Isaac host | Isaac Sim 6.2's bundled 2.11.0+cu128 (`/isaac-sim/extsDeprecated/omni.isaac.ml_archive/pip_prebundle/torch`), CPU libraries through `sim/isaac/tools/isaac_torch/TorchConfig.cmake` | the controller runs in Isaac's process, which has that torch loaded; built against libtorch 2.5.0 it failed in `on_activate` (GPU D1-1). `setup_ros_host.sh` `TORCH_CMAKE=auto` picks it when present |
| Isaac `isaacsim.ros2.control` | 0.1.6 in Isaac Sim 6.2.0, linked against NVIDIA's `nv_ros2` Jazzy build of 2026-08-31 (tag v6.2.0 `deps/isaac-sim.packman.xml`) | the in-process controller manager |

## Perception venv (B6, 2026-11-05)

`~/venvs/beach_perception`, created with `python3 -m venv --system-site-packages --without-pip` + PyPA's
`get-pip.py` (this machine has no `ensurepip`); pinned in `requirements-perception.txt`. The YOLOE
detector node runs with this interpreter (launch prefix `BEACH_PERCEPTION_PYTHON`). numpy and OpenCV
come from the system (1.26.4, 4.6.0): the versions `ultralytics` pulls in (numpy 2.5, opencv-python 5.0)
break cv_bridge and scipy and are removed from the venv.

| Package | Version | Why |
|---|---|---|
| torch / torchvision (CPU wheels, download.pytorch.org/whl/cpu) | 2.15.0+cpu / 0.29.2+cpu | YOLOE export (Ultralytics) |
| ultralytics | 8.4.202 | YOLOE-26 (>= 8.4.0 needed); **AGPL-3.0** |
| openvino | 2026.4.1 | CPU inference of the exported model |
| clip (ultralytics/CLIP), ftfy, regex | installed by Ultralytics on the first `set_classes` | text encoder tokenizer |

Runtime downloads (into `models/`, git-ignored; `perception/tools/export_yoloe.py`): `yoloe-26s-seg.pt`,
`mobileclip2_b.ts` (242 MB, MobileCLIP2 text encoder), from the Ultralytics assets releases.
The dev container (`docker/dev/Dockerfile`, 2026-11-24: Jazzy, libtorch, the workspace; `make test` 626 passed, 2 skipped) does not
install this venv: the YOLOE and CLIP tools need `requirements-perception.txt` on top (not done).

## Perception venv additions (C5, was C4)

- `open_clip_torch` 4.2.1 (MIT), pulls `timm` 1.0.31 (Apache-2.0), in `~/venvs/beach_perception`; not in the dev container (above). Model `MobileCLIP-S2`, tag `datacompdr`: weights under Apple's `apple-ascl` licence (see `docs/` when C5 is merged).
