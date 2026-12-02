# Beach Cleanup Robot Dog

**A simulated Unitree Go2 quadruped with an arm that is meant to search a beach, pick up litter, sort it by material and empty it into the right bin, with no human in the loop. Every part runs in ROS 2 and Gazebo Harmonic on a laptop CPU.**

> 🚧 **Work in progress (as of 2026-12-01).** The whole loop runs on its own, unattended. Parts A and B are done on ground truth: the best row so far (`b5_single`) collected 89 of 110 items, all in the correct bin, with no falls and no safety violations. B5 added a collision check to every arm move, because the arm safety rule kept tripping at the bins; B6 compared arm planners (MoveIt 2 against our own), and MoveIt was no better, so our planner stays the default and MoveIt stays selectable. **Part C, which replaced ground truth with real components, is done, and its final row failed.** Three parts passed their own checks: the EKF (C1), a depth-only far detector of our own (C3: 90 % of the trash within 4 m, where a pretrained text-prompted model found 11 %), and picks by contact physics (C6: 2 items fewer than the simulated attach on 71 replayed picks). Close detection (C4) and the material classifier (C5) failed their checks. With the three passed parts real at once, the robot collected 29 of 110 items, with 3 safety violations; with the far detector back on ground truth, 58 of 110, with 1. Each part costs far more together than it did alone, and three of the four safety violations come from one known gap: the walking policy can keep moving briefly after a stop during a turn. Every item that reached a bin was still in the right one. See [Progress](#progress).

<p align="center">
  <a href="results/d0/videos/d0_walk_flat.mp4"><img src="results/d0/videos/d0_walk_flat.gif" width="45%" alt="The Go2 with its arm and basket walking forward, then turning on the spot, on the generated beach in NVIDIA Isaac Sim"></a>
  &nbsp;
  <a href="results/portfolio/grasp_s5.mp4"><img src="results/portfolio/grasp_s5.gif" width="45%" alt="Two physics grasps in Gazebo: the gripper lifts a can and stores it; on a tray the jaws close beside the item and lift nothing"></a>
  <br>
  <sub>Left: the robot walking on a generated beach in NVIDIA Isaac Sim 6.2, with the same walking policy as in Gazebo (0.2 m/s forward, then a turn at 0.3 rad/s; click for the video). Right: two grasps with contact physics in Gazebo (seed 5, 4x; click for the video): a can lifted and stored, then a tray the jaws close beside and leave on the sand.</sub>
</p>

<p align="center">
  <a href="results/portfolio/highlight_s4.mp4"><img src="results/portfolio/highlight_s4.gif" width="60%" alt="Chase-camera view in Gazebo: the robot picks a glass bottle into its basket, walks to the blue recyclable bin and places it"></a>
  <br>
  <sub>One unattended run in Gazebo (seed 4, the <code>b5_single</code> setup: ground-truth inputs), 4x speed; click for the 40 s video. The robot picks a glass bottle into the recyclable compartment, then places it in the blue bin. <a href="results/portfolio/failure_s4.mp4">Failure clip</a> (36 s, 2x) from the same run: the approach to the grey residual bin fails, the robot backs out (escape), comes back and settles on the second try.</sub>
</p>

<!-- TODO (packaging phase): a full-run video in the final setup (c_all), 2–3 more failure clips -->

## The goal

The robot carries a two-compartment basket on its back and runs this loop:

1. **Search.** Walk a lawnmower pattern inside the beach's geofence. A quick look from a distance flags anything that might be litter among the shells, rocks, seaweed and driftwood; at this range it only has to say "worth a closer look".
2. **Inspect.** Walk up to each flagged object and look again from close by. This look decides whether it is litter and gives its exact position and orientation. Anything that isn't litter is left alone and never visited again.
3. **Pick.** Stand still and grasp the item from above.
4. **Classify.** Hold the item in front of the head camera and decide what material it is: PET, metal, glass or residual.
5. **Store.** Put it in the middle of the matching compartment, **recyclable** or **residual**, one item per compartment, and only if it could still be lifted out again wherever it lands. If that compartment is already taken, put the item back down, empty the basket and come back for it.
6. **Unload.** At the two bins, stand in one spot, lift each item back out and release it over its bin, with one sideways step between the two bins.

Every arm move is planned and checked, along its whole path, against the robot's body, the basket, the items in it and the bin before it runs. A move that would come within 5 mm of any of them is replaced by another option or not made at all.

By default every input on `main` still comes from the simulator's ground truth, and items are held by a simulated attach. Part C made the steps above real one piece at a time: localization (`localization:=ekf`), the far look (`perception:=far_classical`) and physics picks (`grasp_mode:=physics`, on branch `c-all`) passed their checks and ran together in the final row. The close look and the classifier did not pass, so they still read ground truth (`inspect:=ground_truth`). See [Progress](#progress).

A rule-based safety supervisor runs throughout. It slows the robot when a person comes within 3 m and stops it early enough that it is at rest before the person is within 1.5 m (the stop distance grows with the robot's speed, as in speed and separation monitoring), keeps it inside the geofence, and freezes the arm unless nobody is nearby.

## Why this project

In Hong Kong I took part in a lot of beach clean-ups.  And none of what we collected was recycled: bottles and cans went into general waste with everything else. Picking litter up by hand only to throw it all away seemed like a waste, and not how it should be done today.

So this robot does both jobs: it collects the litter and sorts it on the spot. That is also why the benchmark weights its mistakes: a residual item in the recycling bin spoils the recycling, so it counts double.

## Progress

Each step changes one thing, gets a benchmark row (or an offline check) and is judged against the row before. A row passes with zero safety violations; C3–C6 were measured offline, without a row, and report their numbers. ✅ passed · ❌ failed · 🟡 in progress · ⬜ not started.

| Phase | Goal | Method | Result |
|---|---|---|---|
| **A0** Setup | A legged robot that can walk, pick and carry | Unitree Go2 + WidowX 250 arm + two-compartment basket (own xacro), legubiao walking controller, Gazebo Harmonic | ✅ Walks on `/cmd_vel`, as steady with 6 kg on its back as without |
| **A1** Beach world | Varied, repeatable beach scenes | Seeded generator: dunes, dry and wet sand, 8–15 trash items, shells / rocks / seaweed / driftwood, two bins, a walking person; sensors bridged to ROS 2 | ✅ 10 benchmark scenes plus dev scenes |
| **A1 add-on** Trash visuals | Trash a camera can recognise | Textured, realistic meshes; sizes and collisions unchanged | ✅ 1.45 % frame-rate cost |
| **A2** Walking skeleton | The whole loop running end to end | Every component as a ground-truth baseline, a rule-based safety supervisor, a task state machine | ✅ First unattended run collected and sorted all 6 items of a dev scene |
| **A3** Benchmark | A repeatable score | `make bench`: 10 seeded scenes overnight, metrics from the simulator's final state | ✅ Baseline row: 17/110 collected, 0 safety violations; 7 runs end in a fall, 3 in a stall |
| **B1** Bin rim height | Release items over the real bin rim | Rim height from the terrain under each bin | ✅ 12/110: all 10 runs fell, most before any placement |
| **B2** Both bins from one spot | Remove the risky walk between the bins | One sideways step between the bins | ❌ 39/110; 1 safety violation (the robot crept on after a stop) |
| **B3** Navigation stalls | No Nav2 "collision ahead" stalls | Get to a spot with room to turn before each Nav2 goal | ✅ 39/110, no stalls, 0 violations; 7 runs still fell |
| **B4** Walking controller | Stop the falls | Fall test over candidate controllers; winner: the learned `robot_lab` policy, calibrated for the task's small moves | ✅ 75/110, no falls; 3 runs stuck beside a bin |
| **B5** Collision-checked arm | No arm contact the planner never checked | Every arm move checked along its whole path (5 mm clearance) against body, basket, stored items and bin; one item per compartment | ✅ **89/110, 0 falls, 0 violations: the reference row**; 5 runs hit the time cap |
| **B6** Arm planner comparison | Does MoveIt 2 beat our planner? | MoveIt 2 (`planner:=b6`), every path re-checked by B5's check | ❌ 90/110 in 14 % more time; 1 violation from the walking policy's sway after a stop. Our planner stays the default |
| **B7** Stop model | Cover that sway in the safety supervisor | +0.5 s stopping time while the robot moves or just moved | ✅ Offline check on 182 recorded stops; no row |
| **C1** Localization | A real position estimate instead of ground truth | EKF over noisy GNSS, leg odometry and IMU (`localization:=ekf`) | ❌ 88/110, drift p95 0.29 m; 1 violation (a bin rim pushed the arm after an escape). Row on branch [`c1-localization`](https://github.com/sudongtan/beach_cleaning_robot/tree/c1-localization) |
| **C3** Far detection | Flag anything worth a closer look, 1–4 m away | Own depth detector: fit the sand plane, flag blobs above it (`perception:=far_classical`), against the text-prompted YOLOE | 90 % of trash found within 4 m (YOLOE: 11 %), 1.4 % of flags on bare sand, 9.6 % frame-rate cost |
| **C4** Close detection | Litter or not, and the exact pick pose, from 0.6–1.1 m | Own shape and colour features for the verdict, pick pose from depth | 96 % of trash kept, 9 % of distractors let through; pick pose within the gripper's limits on 75 % of views |
| **C5** Classifier | Material of the held item, which sets the bin | Zero-shot MobileCLIP against an own colour classifier, on close-ups in the show pose | Recyclables sent to the recyclable bin: 49 % (own), 0 % (CLIP); contamination 0 % (own) |
| **C6** Physics grasping | Hold items by contact forces instead of a simulated attach | Scripted pick in physics; grasp options, checks and `simple_grasping` added on top; 71 replayed picks each | Items stored: attach 38, plain physics pick 36, grasp options 37 / 36, `simple_grasping` 34 |
| **C all** Final row | Every part that passed (C1, C3, C6) real at once | One row against B5's, plus one row with the far detector back on ground truth | ❌ 29/110, 3 violations; without the far detector 58/110, 1. The far detector was the part taken out because it cost the most time: each of its ~280 false flags an hour took a walk and a close look (~7 s), about half of every run, and every run ended at the time cap, so the lost time was lost items (about 53). Rows on branch `c-all` |
| **D0** Isaac preparation | Everything the port needs, in NVIDIA Isaac Sim 6.2 | Scenes in USD, the same walking policy file, arm picks in attach mode | ✅ Walks within 17–26 % of Gazebo's speed; 9/9 picks stored; $1.07 of GPU |
| **D1** Isaac port + comparison | The same pipeline in Isaac, and how much the simulator changes the result | Changes only in the simulator layer; a 2-seed side-by-side demo instead of a full row (~60 GPU h) | ✅ Seed 3: Isaac level with Gazebo at sim 1500 s (5 items placed each, 0 falls, 0 violations) at half the simulation speed. Seed 6: the run ended at spawn in Isaac (the fall check was live before the robot had stood up). [Results and video](results/d1/demo/README.md) |

The story of each part, what each row showed and what went wrong along the way: **[docs/progress.md](docs/progress.md)**.

## Results

<!-- Filled only from results/results.md, never by hand. -->

10 seeded scenes, one run each, every component reading ground truth, grasps by simulated attach. Full rows, column definitions and per-seed numbers: [`results/results.md`](results/results.md). C1's row with real localization (`c1_b5_ekf`) is on its branch: [`results/results.md` on `c1-localization`](https://github.com/sudongtan/beach_cleaning_robot/blob/c1-localization/results/results.md#row-c1_b5_ekf-per-seed).

| Configuration | Items collected | Sorting accuracy | Contamination | False pickups | Grasp success | Falls / stuck | Safety violations | Min. distance to person | Localization drift |
|---|---|---|---|---|---|---|---|---|---|
| Baseline (ground truth) | 17/110 | 1.00 (17/17) | 0 | 0 | 0.92 (69/75), simulated attach | 7 / 3 of 10 runs | 0 | 0.22 m (robot at rest) | 0.002 m (ground truth) |
| B1: bin rim height from the terrain | 12/110 | 1.00 (12/12) | 0 | 0 | 1.00 (50/50), simulated attach | 10 / 0 of 10 runs | 0 | 0.09 m (robot at rest) | 0.003 m (ground truth) |
| B2: sideways step between the bins | 39/110 | 1.00 (39/39) | 0 | 0 | 0.93 (85/91), simulated attach | 5 / 3 of 10 runs | 1 | 0.04 m (robot at rest) | 0.002 m (ground truth) |
| B3: room to turn before navigating | 39/110 | 1.00 (39/39) | 0 | 0 | 0.93 (81/87), simulated attach | 7 / 0 of 10 runs | 0 | 0.04 m (robot at rest) | 0.003 m (ground truth) |
| B4: learned walking policy (`robot_lab`) | 75/110 | 1.00 (75/75) | 0 | 0 | 0.87 (104/120), simulated attach | 0 / 3 of 10 runs | 0 | 0.02 m (robot at rest) | 0.003 m (ground truth) |
| B5: collision-checked arm moves, one item per compartment | 89/110 | 1.00 (89/89) | 0 | 0 | 0.86 (143/166), simulated attach | 0 / 0 of 10 runs | 0 | 0.03 m (robot at rest) | 0.002 m (ground truth) |
| B6: MoveIt 2 arm planner (`planner:=b6`, not the default) | 90/110 | 1.00 (90/90) | 0 | 0 | 0.84 (136/161), simulated attach | 0 / 0 of 10 runs | 1 | 0.01 m (robot at rest) | 0.002 m (ground truth) |

Every item that reached a bin was in the right one. B1 alone looks worse because all 10 of its runs ended in a fall, most of them before any placement. B2's safety violation: the robot kept creeping at 5–6 cm/s for about a second after the supervisor had stopped it. A first B4 row (`b4_robot_lab`, 79/110, in the full results) also had one: the arm kept moving briefly after a safety stop. That was fixed and the row rerun, which gave the B4 row above. B6's violation was the walking policy's settling sway after a stop (above). B5 ended no run stuck or fallen, but 5 of its 10 runs hit the 200-minute wall-clock cap: one item per compartment means a trip to the bins every one or two items, so it collects fewer items per minute than B4 (0.17 against 0.24) while collecting more in total. What each row changed and why: [docs/progress.md](docs/progress.md#part-b-real-upgrades).

**Part C: real components together** (same 10 scenes, compared with B5; rows on branch `c-all`; close look and classifier on ground truth, grasps by contact physics):

| Configuration | Items collected | Sorting accuracy | Contamination | False pickups | Grasp success | Falls / stuck | Safety violations | Min. distance to person | Localization drift |
|---|---|---|---|---|---|---|---|---|---|
| `c_all`: EKF + far detector + physics picks | 29/110 | 1.00 (29/29) | 0 | 0 | 0.44 (65/149), physics | 0 / 1 | 3 | 0.01 m | 0.139 m mean, p95 0.292 m |
| `c_all_no_c3`: as `c_all`, far detection on ground truth | 58/110 | 1.00 (58/58) | 0 | 0 | 0.50 (110/220), physics | 0 / 11 | 1 | 0.04 m | 0.137 m mean, p95 0.284 m |

**Gazebo vs Isaac Sim** (D1 demo, same pipeline and seed, ground truth, attach mode; details and causes of each difference: [`results/d1/demo/README.md`](results/d1/demo/README.md)):

| Seed 3, by sim 1500 s | Picks / stores / places | First place | Falls | Safety violations | Simulation speed (RTF) |
|---|---|---|---|---|---|
| Gazebo Harmonic (laptop CPU) | 8 / 6 / 5 | 253 s | 0 | 0 | 0.285 |
| Isaac Sim 6.2 (RTX 4090) | 9 / 6 / 5 | 316 s | 0 | 0 | 0.151 |

Side-by-side clip, seed 3, sim 0–400 s at 9×: [`results/d1/demo/video/d1_demo_side_by_side.mp4`](results/d1/demo/video/d1_demo_side_by_side.mp4). Isaac walks about 22 % slower, so its first place comes later. Seed 6 has no Isaac result: the robot landed hard at spawn, and the task's fall check, already live at sim 0.1 s, ended the run (in Gazebo the task starts after the stand-up, at ~20 s). Open Isaac questions (this start-up timing, the walk speed, the GPU cost of a full row) are left to a separate follow-up project.

All 10 `c_all` runs and 6 `c_all_no_c3` runs hit the wall-clock cap. "Stuck" counts stall ends plus items given up for no progress. The results file on `c-all` labels these rows' grasp column "simulated attach": the label is fixed in the report script, and the runs used physics.

**One change per row, where possible.** Each row is meant to isolate one upgrade. In practice a benchmark row takes 20–30 hours (10 scenes on a laptop CPU at about a quarter of real time), and one run often uncovers several connected problems: fixing one exposes the next. So some rows carry more than one change, B5 most of all: the collision check, the one-item basket it forced, the arm and bin fixes from the localization work, and that work's stricter geofence margins, which came along only because B5 was built on top of it. Such a row measures the bundle, not each part. To keep the parts apart anyway, every fix is a config switch that can be turned off, each was first checked in an isolated test or a single development run, and [docs/progress.md](docs/progress.md#b5-collision-checked-arm-moves-row-b5_single) lists what each row adds against the row before.

## Design choices

- **Safety is its own layer.** Navigation publishes `/cmd_vel_nav`. Only the supervisor publishes `/cmd_vel`, and it has no shortcut, not even for teleop or debugging. The arm does not go through the supervisor, so the grasping node holds the arm still unless `/safety/state == ok`. Any motion planner added later may only plan, and its trajectories still run through that gate.
- **The interfaces are frozen and the simulator is a component.** Components talk only through a fixed set of ROS 2 topics, services and actions. All Gazebo-specific code lives in `sim/` and `sim_bridge_gazebo`, so porting to Isaac Sim means writing one new bridge package.
- **Mistakes are weighted by their consequence.** The classifier says *what* an item is, and `config/sorting_rules.yaml` says *where* it goes. A residual item in the recycling bin is worse than the reverse, so an item classified with low confidence goes to residual.
- **The map gets the robot near, the camera finishes the job.** Navigation works in the map frame to about half a metre. Grasping and placing work relative to the camera, to the centimetre.
- **No SLAM.** An open beach has too few features for it. Localization will fuse plain GPS (2–3 m noise), leg odometry and IMU.
- **Thresholds live in config.** Safety distances, the geofence, sorting rules and grasp settings are all in `config/`, not in code.

The main trade-offs, with the evidence and the alternatives that were rejected: [docs/design-decisions.md](docs/design-decisions.md).

## Architecture

```mermaid
flowchart LR
  subgraph SIM["Simulator layer (sim/, sim_bridge_gazebo)"]
    GZ[Gazebo Harmonic]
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

Each box is its own ROS 2 package in [packages/](packages/). A launch argument chooses between implementations, for example `perception:=ground_truth|far_classical`.

## Limitations

What this project does not show:

- **Simulation only.** It has not been run on real hardware.
- **Sand is approximated.** It is a heightmap with dry and wet friction zones, not deformable granular sand.
- **Trash is rigid,** and the items are sized to fit the gripper.
- **Grasps "attach on contact" by default.** Picks by contact physics run in the final rows (`grasp_mode:=physics`), but they still take ground-truth pick poses, and the bin unload still attaches.
- **Detection runs on a clean simulated beach.** The far detector flags anything that stands out of the sand plane, which works because the sim's sand is smooth. Ripples, footprints and kelp would add false flags. Even on this sand, its flags that turn out to be nothing cost half of every run in the final row. The close look's pick pose is not precise enough on every view (C4 failed), so grasps still use ground-truth poses.
- **No real material classifier.** Both classifiers failed their check on *simulated* textures (C5), so sorting still reads the true material. Real recycling plants use near-infrared sensors.
- **The robot can keep moving briefly after a stop during a turn.** The walking policy has run on at 6–7 cm/s for about a second after a zero command. This caused all three person-rule violations in the final rows; the supervisor's stop model doesn't cover it yet.
- **The custom gripper and basket** are larger than off-the-shelf parts for a robot of this size, and the arm carries more than its rated payload.
- **One item per basket compartment (B5).** Every arm move is collision-checked, and only an item that could still be lifted out is stored. That keeps the arm clear of the basket, but the robot carries at most two items per trip to the bins, and a flat item that can't pass the check is put back on the sand.
- **The walking person is scripted** and has no collision. Safety uses the person's ground-truth position.
- **The walking policy wasn't trained with the arm's weight or very slow commands.** Below about 0.15–0.2 m/s it can stand still, so small moves go through calibrated speed maps. In the B4 row, 3 of 10 runs ended stuck about 0.6 m from a bin; with the bin-approach fixes in the B5 row, none did. In the final rows, a bin approach that stops 2–4 cm short can't be corrected, because the policy doesn't make a backward step that small. A fall still ends a run.

Full list with reasons: [docs/limitations.md](docs/limitations.md).

## Running it

Requires Ubuntu 24.04, ROS 2 Jazzy and Gazebo Harmonic. No GPU is needed. Exact versions are in [VERSIONS.md](VERSIONS.md).

```bash
# clone into a colcon workspace
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone <this repo> beach_cleaning_robot
beach_cleaning_robot/patches/setup_deps.sh       # pinned third-party repos + patches
cd ~/ros2_ws && colcon build && source install/setup.bash

cd src/beach_cleaning_robot
make generate                  # bench/scenes.yaml for seeds 0-9 (deterministic)
make test                      # unit + node tests, no simulator needed
make scene SEED=3 RVIZ=true    # scene 3 with the robot and sensors, camera in RViz
make run SEED=3                # scene 3 + the full pipeline (A2 skeleton); HEADLESS=true for server only
make bench ROW=my_row          # all 10 benchmark scenes headless, one results row (20–30 h on a laptop)
```

The task writes one event log per run to `results/runs/<RUN_ID>.jsonl`; `make bench` turns the runs into a row in `results/results.md`.

The default walking controller is the `robot_lab` policy; `make run SEED=3 LOCO=legubiao` uses the basic model-based controller instead, and `LOCO=legubiao_rl` the HIMLoco policy. Both policies need CPU libtorch 2.5.0 in `~/libtorch` (download link and checksum in [VERSIONS.md](VERSIONS.md)); build the controller with `Torch_DIR=~/libtorch colcon build --packages-select rl_quadruped_controller`.

## Repository layout

```
packages/   ROS 2 packages: beach_interfaces, beach_description, sim_bridge_gazebo, locomotion,
            localization, mapping, perception, world_model, navigation, grasping, safety, task, bringup
sim/        common/ (scene generator, terrain, procedural meshes), gazebo/ (world builder, test tools)
config/     safety, geofence, sorting rules, grasping, task, ... (all thresholds)
bench/      seeded benchmark scenes
results/    run logs, archived evaluation data (A1 checks, physics-grasp study)
docs/       progress details, limitations, design decisions
patches/    patches for the pinned third-party repos
```

## Related work

- **BinWalker** (IIT, 2026): a quadruped with an arm and a litter bin; it is teleoperated and collects only bottles. [arXiv 2603.10529](https://arxiv.org/abs/2603.10529)
- **VERO** (IIT, Journal of Field Robotics 2024): a quadruped with vacuum nozzles on its feet that collects cigarette butts.
- **Visual Whole-Body Control** (UCSD, CoRL 2024): a legged manipulator that learns to pick objects up from the ground. [Paper](https://proceedings.mlr.press/v270/liu25b.html)
- **RaiBo** (KAIST, Science Robotics 2023): learned quadruped locomotion on real sand.

This project's aim differs: the whole collect-and-sort loop runs autonomously and is measured on a fixed benchmark, in simulation only.

## Stack

Ubuntu 24.04 · ROS 2 Jazzy · Gazebo Harmonic · Nav2 · ros2_control · Pinocchio · Python · (optional: NVIDIA Isaac Sim / Isaac Lab)
