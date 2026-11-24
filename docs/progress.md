# Progress details

The [README](../README.md#progress) has the short version. This page has the details per phase: what was built, what the benchmark rows showed and what went wrong along the way. All numbers come from the run logs and from [`results/results.md`](../results/results.md).

**Contents:** [Components](#components-implemented-vs-planned) · [Part A](#part-a-gazebo-pipeline--benchmark) · [Part B](#part-b-real-upgrades) · [Part C](#part-c-ground-truth--real) · [Part D](#part-d-isaac-sim-optional) · [Engineering notes](#engineering-notes)

## Components: implemented vs planned

In this project a *baseline* reads the simulator's ground truth. Each baseline is built first so the whole pipeline can be tested end to end. Each one is then replaced by a real implementation behind a launch argument, and the baseline is kept for comparison.

| Component | Implemented now | Planned upgrade |
|---|---|---|
| Locomotion | [legubiao/quadruped_ros2_control](https://github.com/legubiao/quadruped_ros2_control) (pinned, two small patches) running the pretrained `robot_lab` policy (B4, see [B4](#b4-walking-controller-done-row-b4_robot_lab_flip)); fall detection makes the legs go passive. The basic model-based controller stays selectable (`locomotion:=legubiao`) | Later: an own Isaac Lab RL policy, trained with slow commands and the arm's weight |
| Robot | Go2 + Interbotix WidowX 250 6DOF + custom wide jaws (2–15 cm) + 34 × 30 cm basket, own xacro | — |
| World | 10 seeded scenes (25 × 20 m, 8–15 trash items, 6–12 distractors, a walking person in 5 of them), textured procedural meshes (A1 add-on) | — |
| Localization | Ground-truth pose published as `/odom`, `/odom/global` and TFs (default). C1's dual EKF + `navsat_transform` over noisy GNSS, leg odometry and IMU (`localization:=ekf`, own EKF `localization:=own_ekf`) is on `main`; its latest fixes and row are on branch [`c1-localization`](https://github.com/sudongtan/beach_cleaning_robot/tree/c1-localization) | Diagnose the two causes of C1's failed row before the final all-real row |
| Mapping | Static traversability grid from the terrain (steep slopes and water are blocked) | — |
| Perception | Ground-truth detections from the simulator | C3: a pretrained open-vocabulary model prompted with text (YOLOE), with no training, plus depth for 3D position; compared with a classical segmentation of our own |
| Classifier | Ground-truth material + sorting rules from config | C5: zero-shot classifier on close-up crops; confusion matrix and contamination rate |
| World model | Removes duplicate detections, tracks the coverage grid and what is in each compartment | — |
| Navigation | Nav2 (NavFn planner + Regulated Pure Pursuit) plus a camera-relative final approach | — |
| Grasping | Own IK and reach-envelope module, scripted top-down pick, "attach on contact" in simulation | C6: picks by contact physics: segment the item, estimate its geometry, generate grasp candidates (`simple_grasping` and our own), plan the motion (MoveIt 2 / MTC and our own planner), guarded descent, check that the grasp worked |
| Safety | Rule-based supervisor, the only publisher of `/cmd_vel`: person slow/stop, e-stop, geofence, arm interlock | — |
| Task | State machine with retries, skips, pause on a safety state and fall handling; one event log per run | — |
| Benchmark | `make bench`: 10 seeded scenes headless, one JSON per run, metrics from the final ground truth, one row per configuration in `results/results.md` | A row per upgrade |

## Part A: Gazebo pipeline + benchmark

### A0 Setup (done 2026-10-12)

The Go2 walks on `/cmd_vel` in Gazebo Harmonic with the legubiao controller. A WidowX 250 6DOF arm and a two-compartment basket are mounted through an own xacro. Two robot variants: `variant:=custom` (default; wide jaws for 2–15 cm items, 34 × 30 cm basket) and `variant:=stock` (WidowX gripper, small basket). The robot walked as steadily with 6 kg on its back as without.

### A1 Beach world (done 2026-10-30)

A seeded scene generator builds a 25 × 20 m beach: dune terrain with dry and wet sand zones, 8–15 trash items, 6–12 distractors (shells, rocks, seaweed, driftwood), two bins and, in half the scenes, a scripted walking person. Camera, depth, IMU and GNSS are bridged to ROS 2.

**Physics-grasp feasibility study.** Can the custom gripper hold each trash item by friction alone, through a lift, a wrist turn and 1 m of walking? Every item stayed in the jaws in at least 6 of 10 valid trials. Cans, the glass jar and the cup succeeded 10 of 10 times; the food container (6/10) and the cigarette pack (7/9) are the weak cases. The study led to resizing two items and dropping the 1.5 L bottle from the item set. Data and method: [results/physics_grasp/](../results/physics_grasp/).

### A1 add-on: realistic trash visuals (done 2026-11-10, no row; was C2)

UV-mapped meshes with invented, brand-free labels, caps, lids and transparent PET and glass, so the detector in C3 has something realistic to see. The visual bounds match the collision boxes within 2 mm. The rendering cost in Gazebo is 1.45 % of the real-time factor, within the 5 % limit. It changes only what a camera sees (sizes, masses and collisions unchanged), so no A or B row is affected: they all read ground truth.

### A2 Walking skeleton (done 2026-11-03)

Every pipeline component was first built as a ground-truth baseline with unit and node tests (A2a), then run together in Gazebo, end to end and unattended (A2b).

Integration runs (debugging runs, not benchmark results):

- `a2b_dev1` (dev scene 101, 15 × 12 m): **first complete unattended run.** All 6 items were picked, sorted and ended up in the correct bins, with no fall. One glass bottle came out of the basket together with the item stored on top of it and landed in the right bin; the task now counts such an item as placed.
- Scene 3 (25 × 20 m), four runs: each fell, for a different reason each time:
  1. a held item swept into the basket wall during storing and the rigid simulated grasp pushed the robot;
  2. it stepped on a 2 cm seaweed clump;
  3. Nav2's turn on the spot at a goal reversed direction;
  4. it tipped over while standing still at a bin, with no command at all.

  The first three were fixed: a new arm path, every distractor marked as a map obstacle, and smoothed commands. The fourth run got furthest: 8 items picked and stored and all 4 recyclable items placed, before the fall. The basket was also reworked: items go to the lowest free spot, and items that fall out are looked for again.

### A3 Benchmark (done 2026-11-04)

`make bench` runs the 10 seeded scenes headless, unattended, one run each, and writes one row to `results/results.md`. The **baseline** row: every item that reached a bin was in the right one, and no run had a safety violation. Few items reached a bin, though (17 of 110): 7 of the 10 runs ended with the walking controller falling (three of them on the short walk between the two bins) and 3 with the robot stuck in navigation. These two failures are where Part B starts.

## Part B: Real upgrades

The robot itself gets better while every input is still ground truth. Each upgrade adds one row and is judged against the row before, including upgrades that make things worse.

### B1 Bin rim height (done, row `b1_rim`)

Puts each bin's rim at its real height: the bins stand on sand 5–23 cm above the level the task assumed, so the arm released items lower than intended. With the right rim, 12 items reached a bin: 10 placed and 2 correctly recognised as already inside (carried along with another item). One item could no longer be placed (out of the arm's reach at the correct height); B2 adds a lower release for that case. The row also shows how noisy the walking controller is: all 10 runs ended in a fall, 4 of them in the first 160 s and 7 of them away from the bins, before or without any placement. B1 can't change those runs, so this row's totals are lower than the baseline's from the falls alone.

### B2 Place in both bins without walking between them (done, row `b2_bins`)

Replaces the walk from one bin to the other (back out, turn, walk) with one straight sideways step of 1.2 m, and lets the arm release an item a little lower when the full height is out of reach. 39 items reached a bin, two runs finished the whole beach for the first time, all 5 sideways steps went through, and no run fell at the bins. Three runs still ended stuck in navigation (that's B3).

This row has the project's first safety violation: in one run the robot was still creeping at 5–6 cm/s for about a second after the supervisor had stopped it, while the person walked up to 1.1 m. The supervisor's stop distance assumes the robot brakes faster than it did here; the longer runs meet the person far more often.

### B3 Nav2 "collision ahead" stalls (done, row `b3_nav`)

Nav2's path follower refuses to move while the robot's outline touches an obstacle cell, including while it turns on the spot towards its path, and the task's own short moves (the last steps to an item or a bin) don't look at the map; next to a rock, a heap of seaweed or the edge of the beach the robot could end up where it can't turn. Before every navigation goal the task now checks the map and, if needed, walks back the way it came, or a short way straight, until it has room to turn. No run got stuck (3 in each row before), three runs finished the whole beach, and there was no safety violation. The total stays at 39 items: the runs last longer, so more of them end in a fall of the walking controller (7), one of them during such a backing-out move.

### B4 Walking controller (done, row `b4_robot_lab_flip`)

Falls ended 5 to 10 of the 10 runs in every row up to B3, so the walking controller was the biggest lever. Candidates went through a repeatable fall test first (gates, then a short screening on 5 seeds), and only the winner got a benchmark row.

| Candidate | Result |
|---|---|
| `robot_lab` policy (pretrained, same controller repo, CPU libtorch, `locomotion:=legubiao_robot_lab`) | **Winner, now the default.** Passed the gates with 0 falls in screening. It first ignored the task's few-centimetre moves (8 items given up as "no progress"); a minimum speed for the task's short moves and calibrated speed maps for backward and sideways moves fixed most of that |
| HIMLoco (pretrained policy, same repo, `locomotion:=legubiao_rl`) | Never fell, but doesn't walk slowly (see below) |
| Tuned gains of the basic controller | 2 of 5 screening runs fell, and 0.14 picks per simulated minute against a gate of 0.26; not benched |
| OCS2 MPC controller (same repo) | Not tried: a large build, and `robot_lab` passed first |

| Row | Done / stall / fell (of 10) | Collected | Safety violations | Successful picks |
|---|---|---|---|---|
| `b3_nav` (basic controller) | 3 / 0 / 7 | 39/110 | 0 | 81/87 |
| `b4_robot_lab` | 9 / 1 / 0 | 79/110 | 1 | 115/137 |
| `b4_robot_lab_flip` | 7 / 3 / 0 | 75/110 | 0 | 104/120 |

The first row had one safety violation: the arm kept moving briefly after a safety stop. The grasping node now holds the arm at the controller's reference when a stop arrives, and the pose that shows an item to the camera was flipped to avoid a 3 rad wrist swing. The row was rerun with that fix; the rerun is the B4 row.

Three of the ten runs in the final row end stuck about 0.6 m from a bin, where the robot doesn't back away. The cause is still open: at the same spot a plain back-up command works, and in the run examined the robot had already stopped moving right after its last placement. Contact between the arm or body and the bin is the leading guess, not yet tested.

Both learned policies share one gap: their training sets every command below 0.2 m/s to zero, so they never learned the slow steps the final approach to an item and the docking at a bin need. A policy of our own, trained with slow commands and the arm's mass, is a later option on a rented GPU.

**HIMLoco test** (Long et al., ICLR 2024), compared with the current controller on the same tests:

| Test | HIMLoco | Current controller |
|---|---|---|
| Fill the basket, then walk 2 m out and back with 180° turns (4 walks) | no fall; 19 of 20 items stayed in the basket | 2 falls in 4 walks; 10 of 10 items stayed in the run without a fall |
| Stand 5 min at the spot of the stand-still fall | no fall (max tilt 7°) | no fall (max tilt 1°) |
| Slow commands: 0.05–0.10 m/s forward, slow right turns | **doesn't move** | follows them |
| Full scene-3 run | no item picked: both approaches stalled at the slow final steps | (see the A2 runs above) |

It also stands 9 cm lower and about 6° tilted with the arm and basket, which it never saw in training. One integration detail: upstream's config lists the leg joints in a different order from the policy's (front right first instead of front left), and with that order the robot fell as soon as the policy took over.

### B5 Collision-checked arm moves (row `b5_single`)

Added after the localization work (C1): every arm safety violation found there was a contact the arm planner never checked. The B5 row runs every input on ground truth, so the EKF itself is off. It is built on top of the C1 branch, though, so it carries more than the check. Compared with the B4 row, it adds:

**1. The collision check (B5's own change).** Every planned arm move is checked along its whole joint-space path against the arm, the held item, the robot's body, the basket, the items already in it and the target bin, with 5 mm of clearance. A move that fails takes the next option or is refused. Store and unload planning were rebuilt around it.

**2. One item per compartment (the redesign the check forced).** Packing several items per compartment didn't survive the check. Items land 5–15 mm off their planned spot in the simulator, and a packed compartment then often held an item that no checked move could lift out again. Now:
- one item, in the middle of each compartment (B4: up to 5 per compartment), so the robot walks to the bins after at most two items;
- a store is accepted only if the unload still plans with the item landed anywhere within the measured drop and walking error (1.5–3.9 cm);
- a refused middle spot is retried 5 mm off in each direction;
- a pick is planned again just above the item if the item moved more than 1 cm since the plan (the walking policy turns the body slightly while the arm swings).

**3. Arm and bin fixes from C1, all switched on.** Each was found as the cause of one C1 safety violation or stall, and each also acts with ground truth:

| Fix | Why it was added |
|---|---|
| Arm joints capped at 0.3 rad/s | a move stopped for safety coasts on about 0.045 rad per rad/s of joint speed |
| Wrist kept near its last turn | a wrist half turn with a bottle in the compartment |
| Bounded pick solutions | a slow forearm spin with the item hanging |
| A fresh approach before each place | the robot crept toward the bin over several places and the gripper hooked the rim |
| Narrower distance window at the bin | places from 0.80–0.83 m hit the near wall |
| Places only from straight in front of the bin | a place 0.32 m off the bin's axis hooked the wall corner |
| Bin side step: no mixed back-and-sideways command, no forward part | the walking policy doesn't step at a mixed command, and a forward part walked the arm toward the wall |

**4. Stricter margins from C1 (not fixes).** The geofence stop starts 0.5 m from the fence (was 0.3 m) and the search lanes stay 0.7 m inside it (was 0.5 m), set for the EKF's position error. Two detections of the same class within 0.55 m (was 0.3 m) count as one item. These came along only because B5 was built on top of C1, and they leave a little less area per scene.

Every item above is a config switch that can be turned off. The row measures all four groups together. The check's own effect would need a row with group 1 off, but group 2 depends on the check, so that control isn't a single switch.

**Result.** 89 of 110 items collected (B4: 75), all in the right bin, no falls, no safety violations, no compartment blocked. 5 runs finished their scene and 5 hit the 200-minute wall-clock cap; none ended stuck (B4: 3). The robot is slower per item (0.17 items per simulated minute, B4 0.24), because it walks to the bins every one or two items. Items still left on the sand by the check: 7 flat cigarette packs and 3 glass bottles whose store or unload move came within 5 mm of the basket. The row doesn't show that the check prevents the arm safety violations seen in C1: those all happened with the EKF on, and B4 on ground truth already had none. That test comes when C1 resumes on top of B5.

### B6 Arm planner comparison (planned)

MoveIt 2 against our own collision-checked planner, same ground-truth inputs, judged against B5's row.

## Part C: Ground truth → real

Each step swaps one ground-truth baseline for a real component. A row is expected to be equal or worse than the ground-truth row: it reports what making that component real costs, judged by a component check with a pass rule, by safety, and by the gap to the row before.

### C1 Localization (done, row `c1_b5_ekf`, failed; on branch [`c1-localization`](https://github.com/sudongtan/beach_cleaning_robot/tree/c1-localization))

Dual EKF (`robot_localization` + `navsat_transform`) over noisy GNSS, leg odometry and IMU, plus an own EKF for comparison that also estimates the leg odometry's scale online. Tuned offline on a recorded run: map error RMS 0.22 m (`robot_localization`) and 0.17 m (own EKF). Findings on the way:

- Leg odometry under-reads speed by 6–13 %, more at higher speed.
- With the tutorial's noise values, the map pose jumped with each GNSS fix (speed error 1.2 m/s median), and the supervisor, which measures the robot's speed from that pose, kept it stopped. Fixed in the localization config, not in the supervisor.
- `navsat_transform`'s very first output was in UTM coordinates instead of local ones, a 190 km jump that took minutes to decay. Fixed with a Mahalanobis rejection gate.
- The geofence margin was widened from 0.3 to 0.5 m to cover the localization error.

First benchmark row, `c1_ekf`: 7 runs finished, 3 stalled, no falls, 87 of 110 items collected, mean localization error 0.157 m (max 0.611 m). It also broke the arm safety rule 5 times, so it does not count as clean. Part of the cause was the supervisor reading the robot's speed from the corrected map pose, which jumps with GNSS fixes. The speed now comes from leg odometry. Re-runs each stopped at their first violation, and every remaining cause was an arm contact the planner never checked, which led to B5 (see the [README](../README.md#progress) for the list).

**C1 on top of B5.** Before the new row, an offline bug hunt (no simulator) went through every code path B5 and B6 had changed since the last EKF run. Fixes, each behind a config switch whose off value is the old behaviour:
- leg odometry is scaled by 1.075, its under-read measured on recorded runs (`leg_odom_scale`);
- leg odometry reports zero speed when no foot is loaded, which removed a drift right after the robot is spawned;
- the world model ignores detections for the first 8 s after the first position estimate, which removed "ghost" items from the start-up pose (`startup_hold_s`);
- the task waits until the robot has stopped turning before it judges its final position at a bin;
- bin goals in the map frame take the bin's rim into account under planar localization;
- launch and TF tests for `localization:=ekf` and `own_ekf`.

Variant choice: the recorded sensor data of the B6 row (10 scenes) was played through both filters offline. Both passed the drift limits, so the off-the-shelf `robot_localization` filter was chosen (`localization:=ekf`).

**Row `c1_b5_ekf`** (2026-11-23, 10 scenes, against `b5_single` on the same seeds; [per-seed results](https://github.com/sudongtan/beach_cleaning_robot/blob/c1-localization/results/results.md#row-c1_b5_ekf-per-seed)):

| | `c1_b5_ekf` (EKF) | `b5_single` (ground truth) |
|---|---|---|
| Ends | 4 done, 2 sim cap, 3 wall-clock cap, 1 stuck | 5 done, 5 wall-clock cap |
| Collected | 88/110, all in the right bin | 89/110, all in the right bin |
| Falls | 0 | 0 |
| Safety violations | 1 (arm rule) | 0 |
| Successful picks | 138/338 (0.41) | 143/166 (0.86) |
| Duplicate world-model entries | 98 | 20 |
| Localization error | mean 0.139 m, 95th percentile 0.288 m, max 0.553 m | – |

What it shows:
- **The filter itself holds.** The 95th-percentile error (0.29 m) is inside the 0.45 m limit set before the row, successful picks landed 3–9 cm from the item, and places at the bins landed within their window as often as with ground truth.
- **The violation and the stuck run share one cause.** Under the EKF, an escape from the residual bin can end 0.62–0.74 m from it, inside the 0.84 m where the folded arm clears the rim. On one scene the rim then pushed the arm (the violation); on another the robot kept escaping and got stuck. Ground-truth rows haven't shown this since B5.
- **Wasted picks.** 107 picks found no item at the target: the world model held entries 0.2–1 m from any real item, while the filter's own error at those moments was only 0.10–0.19 m, so the entries were made off rather than drifting later. About half sit next to items already picked. Each such pick costs a few seconds, so the collected count barely moved. Cause not traced; the first suspect is detections transformed with a pose from a slightly different time while the robot turns.

**Why it stays on its branch.** C1 is closed with this row (an upgrade counts once its row is recorded). `main` keeps ground-truth localization as the default, so C3–C6 are each measured with only their own component real. The EKF joins again in the final row with every passed component, after the two causes above are diagnosed. Code, tests and run files: branch [`c1-localization`](https://github.com/sudongtan/beach_cleaning_robot/tree/c1-localization).

### C3 Far detection (done: passed with the depth detector)

The far look only has to say "worth a closer look" (the close look, C4, decides what it is). Two families were tried on one shared set of generated layouts: 4 layouts to tune on and 8 to judge on, opened once per family. Each has far views along the search lanes and close views from where the robot stands to look at an item.

- **RGB: YOLOE**, a pretrained open-vocabulary detector prompted with text, exported to OpenVINO, with depth for the 3D position. It fails: within 4 m it finds 10.7 % of the trash at its tuned threshold (40 % at a lower one, where 34 % of its candidates are bare sand). On the sim's procedural trash, a model trained on real photos misses plainly visible bottles.
- **Depth: `perception:=far_classical`**, our own. It fits one sand plane over the depth image and keeps every connected blob more than 1.5 cm above it that is no larger than the largest real object. Every blob is a class-agnostic candidate. On the judge layouts, within 4 m, it finds **90.1 % of the trash** (limit 70 %), with 1.4 % of its candidates on bare sand (limit 10 %; 8.0 % with 1 cm of added depth noise). It also proposes 27.5 % rocks and driftwood, which the close look rejects. Recall by distance: 0.92 (0-1 m), 0.98 (1-2), 0.90 (2-3), 0.86 (3-4).
- **Frame-rate cost:** next to the full stack, at 2 Hz, it costs 9.6 % of the real-time factor standing and 6.0 % walking (limit 10 %). The first measurement was 14.8 %. Profiling showed that 205 of 266 ms per frame went into one SVD that built a full N × N matrix to refit the sand plane. The reduced SVD gives identical results in 34 ms.

Caveat: the sim's sand is a clean plane, which suits a depth detector. Real sand with ripples, footprints and kelp would raise the bare-sand rate. The 1 cm noise run is the only stress test. C3 passes, so it joins the final row. Branch `c3c4`.

### C4 Close detection (done: failed, its verdict half passes)

Standing 0.6-1.1 m from a candidate and facing it, the robot takes one look. The question is whether the candidate is litter, and if so, its exact pick pose. Its pose limits come from the gripper: the 13 cm usable jaw gap minus the item's narrow side, at most 1.5 cm in position and 10° in yaw, and 1 cm for the top. They were written down before any number. The task's `INSPECT` state and the `/inspect` service are built behind `inspect:=off|ground_truth` (off = the earlier behaviour).

- **Verdict, own features** (height, footprint, colour saturation, shape, one fitted threshold): it keeps **95.7 % of the trash** (limit 90 %) and calls **9.4 % of the distractors** trash (limit 10 %): passes. MobileCLIP-S2 zero-shot calls 11.9 % of distractors trash: fails.
- **Pose, own** (sand plane in the item's box, the blob above it, the middle of its footprint rectangle, the top as the 90th percentile of the blob's heights so depth noise doesn't lift it): 75.1 % of the trash views it calls trash are within all limits. The rule asks for every view, so **C4 fails as a whole**. The causes: the food container is 12 cm wide in a 13 cm gap, which leaves it 0 cm of position slack (0 of 32 views). In 5-10 % of views per item the blob merges with the sand or a neighbour. And yaw from the footprint is coarse on boxy items. Without the food container, 86.4 % of views are in limits.
- **Off-the-shelf comparison:** `simple_grasping` (the ROS 2 object finder, 0.5.0) on the same views: 43.7 % in limits. Its footprint and yaw are better (food container yaw error 0.3° median), but it reads the top 1 cm high because it takes the maximum height under depth noise. Its box combined with our quantile top is the obvious next variant.
- **Chain** (C3 x C4, reported only): 70 % of the trash is both proposed within 4 m and called trash with a pose in limits (96 % with the verdict alone). It ranges from 97 % for cans to 0 % for the food container. False picks: 0. The far look never proposes shells or seaweed (too flat), and the close look never calls rocks or driftwood trash.

C4 has no pose variant for the later steps; its verdict half is kept for a later combination. Physics grasping (C6) is measured with ground-truth poses.

### C5 Classifier (built, narrowly failing its check)

A zero-shot classifier (MobileCLIP-S2 through OpenCLIP) on close-up crops of the held item, compared with an own classifier on colour features and nearest centroids. On 48 held-out crops, 13.0 % (own) and 12.0 % (MobileCLIP) of the items reaching the recyclable bin were wrong, against a limit of 10 %, one item too many in each case. No benchmark row yet.

### C6 Physics grasping (planned)

The last and hardest step: picks by contact physics instead of the simulated attach, in the industry pattern look → plan → move → verify. The A1 feasibility study says the gripper can hold every item.

## Part D: Isaac Sim (optional)

- **D0 Preparation (done 2026-11-14, $1.07 of GPU):** everything before the pipeline can run in NVIDIA Isaac Sim 6.2. Almost all of it was built and tested on a Mac without a GPU (151 tests, including the walking and picking loops against a kinematics-only fake simulator), then checked in two short sessions on a rented RTX 4090.
  - **Scenes (D0a):** the 11 benchmark scenes as USD files; every one opens without errors, renders from the same views as Gazebo, and its trash rests.
  - **Walking (D0b):** the robot imported from our URDF walks with the same `robot_lab` policy file as in Gazebo, run in numpy with the Gazebo controller's exact input and output convention. Flat ground: 0.179 m/s for a 0.2 m/s command (Gazebo 0.216), 0.314 rad/s for 0.3 (Gazebo 0.290); on the dunes of scene 3 similar; no falls.
  - **Picking (D0c):** our own grasp planner's plans, in attach mode: a bottle, a can and a cup from 3 spots each, all 9 stored in the right compartment, the robot never tilting more than 4°.
  - **Three bugs found on the GPU**, each now covered by a Mac test: the URDF importer hides all physics behind an unselected variant; the policy's command was scaled twice; a kinematic carried item (infinite mass) shoved the robot over, so the carried item now has no collisions.
  - The pick video doesn't show the carried item (it isn't rendered while held); it is re-recorded in D1's first GPU session.
- **D1 Port:** run the same pipeline in Isaac with zero changes outside `sim/` and `sim_bridge_isaac`.
- **D2 Comparison:** the same benchmark in Gazebo and Isaac, side by side.
- **D3 Soft sand:** a one-scene demo of the walking controller on particle sand.

D0 and D1 run in parallel with Part C. D2 and D3 wait until Part C is done, so the comparison uses the final pipeline.

## Engineering notes

- **Cross-phase tests.** Unit tests check that the parts fit together physically: the gripper fits every item, the arm reaches every compartment position and both bins, and the arm's sweep clears the bin wall. They were added after a run where the folded arm hit a bin and levered the robot over.
- **Debugging in a slow simulation.** The simulation runs at about 0.4× real time on the laptop CPU. A full scene takes about 15 simulated minutes, or 40 wall-clock minutes. Problems found in Gazebo runs and fixed include wall-clock timeouts that fired too early at that speed, "phantom" items from a gripper TF that lagged behind the camera, falls caused by walking with the arm raised, and the robot being unable to back away from a bin under Nav2. Each fix is backed by a regression test.
- **439 unit and node tests** (`make test`) run against a fake simulator, without Gazebo.
