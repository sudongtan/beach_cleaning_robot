# Beach Cleanup Robot Dog

**A simulated Unitree Go2 quadruped with an arm that searches a beach, picks up litter, sorts it by material and empties it into the right bin, with no human in the loop. ROS 2 and Gazebo Harmonic on a laptop CPU; the same pipeline also runs in NVIDIA Isaac Sim.**

<p align="center">
  <a href="results/portfolio/grasp_s5_success.mp4"><img src="results/portfolio/grasp_s5_success.gif" width="45%" alt="Physics grasp in Gazebo, success: the gripper closes on a can, lifts it and stores it in the basket"></a>
  <a href="results/portfolio/grasp_s5_failure.mp4"><img src="results/portfolio/grasp_s5_failure.gif" width="45%" alt="Physics grasp in Gazebo, failure: on a tray the jaws close beside the item and lift nothing"></a>
  <br>
  <sub>Grasps with contact physics in Gazebo (seed 5, 4x; click for the videos). Left, success: a can lifted and stored. Right, failure: the jaws close beside a tray and leave it on the sand.</sub>
</p>

<p align="center">
  <a href="results/d1/demo/video/d1_demo_side_by_side.mp4"><img src="results/d1/demo/video/d1_demo_side_by_side.gif" width="90%" alt="Side by side, the same robot and pipeline on seed 3: Gazebo on the left, NVIDIA Isaac Sim on the right, each walking to an item, picking it into the basket and carrying it on"></a>
  <br>
  <sub>The same pipeline in Gazebo (left) and NVIDIA Isaac Sim 6.2 (right), seed 3, same sim time; 18x (click for the video). <a href="results/d1/demo/README.md">Comparison</a>.</sub>
</p>

## What this project is

An experiment, not a finished robot. The goal was never a robot that cleans every beach perfectly. It was to build the whole loop end to end, then make each part real one at a time (localization, detection, classification, grasping, walking) and measure each one alone and together on a fixed benchmark. That shows where the problems are and which direction to improve in.

The motivation: at beach clean-ups in Hong Kong, nothing we collected was recycled. This robot collects the litter and sorts it on the spot.

## What it found

**The walking policy is the main limit.** The pretrained `robot_lab` policy was never trained with an arm and a basket on its back or for very small moves. In the benchmark rows after the reference row (B5, below), 4 of the 6 safety violations came from it:
- it keeps moving for about a second after a stop during a turn, and sways a few centimetres after stopping;
- it can't take the 2–4 cm backward step that corrects a bin approach;
- it creeps toward the bin and turns the body while the arm works;
- it stands still below about 0.15 m/s.

**Perception is second.** The depth far detector's false flags cost about half of every run in the final row, and the bins need a camera reference of their own.

**Next step:** train a custom walking policy in NVIDIA Isaac Lab for this exact dog, arm and basket: with their mass, small moves including short backward steps, and a firm stop on a zero command, also mid-turn. The pipeline already runs in Isaac Sim, so the new policy can be tested there and in Gazebo.

## How it works

The robot walks a lawnmower pattern inside a geofence, flags anything that might be litter from a distance, takes a close look, picks the item from above, classifies its material and stores it in the recyclable or residual compartment of its basket. At the two bins it lifts each item out over the right bin. Every arm move is collision-checked along its whole path, and a rule-based safety supervisor, the only publisher of `/cmd_vel`, slows and stops the robot around people.

Each part starts as a baseline that reads the simulator's ground truth and is then swapped for a real one behind a launch argument (`localization:=ekf`, `perception:=far_classical`, `grasp_mode:=physics`, ...), so every step can be measured against the one before. The reasons behind the main choices: [docs/design-decisions.md](docs/design-decisions.md).

```mermaid
flowchart LR
  subgraph SIM["Simulator layer (sim/, sim_bridge_gazebo, sim_bridge_isaac)"]
    GZ[Gazebo Harmonic or Isaac Sim]
  end
  GZ -- camera, IMU, GNSS, ground truth --> PER[perception]
  GZ -- pose --> LOC[localization]
  GZ -- /people --> SAF
  PER -- /detections --> WM[world model]
  LOC -- /odom, /odom/global --> NAV
  MAP[mapping] -- /map, /geofence --> NAV[navigation]
  WM -- /world_model --> TASK[task FSM]
  TASK -- /nav/goal --> NAV
  TASK -- /grasp/pick, /grasp/place --> GR[grasping]
  TASK -- /classify --> CLS[classifier]
  NAV -- /cmd_vel_nav --> SAF[safety supervisor]
  SAF -- /cmd_vel --> LOCO[locomotion]
  SAF -- /safety/state --> GR
  SAF -- /safety/state --> TASK
  LOCO --> GZ
  GR -- arm trajectories, /sim/attach --> GZ
```

## Results

10 seeded beach scenes, one run each, 110 trash items in total. Every row is computed from the run logs: [`results/results.md`](results/results.md).

| Row | Setup | Items collected | Correctly sorted | Falls / stuck | Safety violations |
|---|---|---|---|---|---|
| Baseline (A3) | every input ground truth, basic walking controller | 17/110 | 100 % | 7 / 3 | 0 |
| B4 | learned walking policy (`robot_lab`) | 75/110 | 100 % | 0 / 3 | 0 |
| **B5** | + collision-checked arm, one item per compartment | **89/110** | 100 % | 0 / 0 | **0** |
| `c_all` | + real localization, far detection and physics grasps | 29/110 | 100 % | 0 / 1 | 3 |
| `c_all_no_c3` | as `c_all`, far detection back on ground truth | 58/110 | 100 % | 0 / 11 | 1 |

B5 is the reference: the best the robot did with perfect inputs. Making three parts real at once cost far more than each did alone. In Isaac Sim, two seeds were run instead of a full row: on seed 3 the robot placed as many items as in Gazebo by the same sim time; on seed 6 the run ended at spawn ([comparison](results/d1/demo/README.md)).

Every step, its method and what went wrong: **[docs/progress.md](docs/progress.md)**. What the project doesn't show (simulation only, rigid trash, a scripted person, ground-truth material): **[docs/limitations.md](docs/limitations.md)**.

## Running it

Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic, no GPU. Versions: [VERSIONS.md](VERSIONS.md).

```bash
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone <this repo> beach_cleaning_robot
beach_cleaning_robot/patches/setup_deps.sh       # pinned third-party repos + patches
cd ~/ros2_ws && colcon build && source install/setup.bash

cd src/beach_cleaning_robot
make generate                  # benchmark scenes, seeds 0-9
make test                      # unit + node tests, no simulator needed
make run SEED=3                # scene 3 + the full pipeline; HEADLESS=true for server only
make bench ROW=my_row          # all 10 scenes, one results row (20–30 h on a laptop)
```

The walking policy needs CPU libtorch 2.5.0 (see [VERSIONS.md](VERSIONS.md)). Isaac Sim needs an NVIDIA GPU: [sim/isaac/README.md](sim/isaac/README.md).

## Related work

- **BinWalker** (IIT, 2026): a teleoperated quadruped with an arm and a litter bin that collects bottles. [arXiv 2603.10529](https://arxiv.org/abs/2603.10529)
- **VERO** (IIT, 2024): a quadruped that vacuums cigarette butts through its feet.
- **Visual Whole-Body Control** (UCSD, CoRL 2024): a legged manipulator that learns to pick objects from the ground. [Paper](https://proceedings.mlr.press/v270/liu25b.html)
- **RaiBo** (KAIST, 2023): learned quadruped locomotion on real sand.

Here the whole collect-and-sort loop runs autonomously and is measured on a fixed benchmark, in simulation only.

**Stack:** Ubuntu 24.04 · ROS 2 Jazzy · Gazebo Harmonic · Nav2 · ros2_control · Pinocchio · Python · NVIDIA Isaac Sim 6.2
