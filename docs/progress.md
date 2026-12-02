# Progress details

The [README](../README.md#progress) has the short version. This page has the details per phase: what was built, what the benchmark rows showed and what went wrong along the way. All numbers come from the run logs and from [`results/results.md`](../results/results.md).

**Contents:** [At a glance](#at-a-glance) · [Summary by part](#summary-by-part) · [Components](#components-what-was-built-and-what-would-come-next) · [Part A](#part-a-gazebo-pipeline--benchmark) · [Part B](#part-b-real-upgrades) · [Part C](#part-c-ground-truth--real) · [Part D](#part-d-isaac-sim) · [Engineering notes](#engineering-notes)

## At a glance

Each step changes one thing, gets a benchmark row (or an offline check) and is judged against the row before. A row passes with zero safety violations; C3–C6 were measured offline, without a row, and report their numbers. ✅ passed · ❌ failed.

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
| **C1** Localization | A real position estimate instead of ground truth | EKF over noisy GNSS, leg odometry and IMU (`localization:=ekf`) | ❌ 88/110, drift p95 0.29 m; 1 violation (a bin rim pushed the arm after an escape). |
| **C3** Far detection | Flag anything worth a closer look, 1–4 m away | Own depth detector: fit the sand plane, flag blobs above it (`perception:=far_classical`), against the text-prompted YOLOE | ✅ 90 % of trash found within 4 m (YOLOE: 11 %), 1.4 % of flags on bare sand, 9.6 % frame-rate cost |
| **C4** Close detection | Litter or not, and the exact pick pose, from 0.6–1.1 m | Own shape and colour features for the verdict, pick pose from depth | ❌ 96 % of trash kept, 9 % of distractors let through; pick pose within the gripper's limits on 75 % of views |
| **C5** Classifier | Material of the held item, which sets the bin | Zero-shot MobileCLIP against an own colour classifier, on close-ups in the show pose | ❌ Recyclables sent to the recyclable bin: 49 % (own), 0 % (CLIP); contamination 0 % (own) |
| **C6** Physics grasping | Hold items by contact forces instead of a simulated attach | Scripted pick in physics; grasp options, checks and `simple_grasping` added on top; 71 replayed picks each | ✅ (plain physics pick) Items stored: attach 38, plain physics pick 36, grasp options 37 / 36, `simple_grasping` 34 |
| **C all** Final row | Every part that passed (C1, C3, C6) real at once | One row against B5's, plus one row with the far detector back on ground truth | ❌ 29/110, 3 violations; without the far detector 58/110, 1. The far detector was the part taken out because it cost the most time: each of its ~280 false flags an hour took a walk and a close look (~7 s), about half of every run, and every run ended at the time cap, so the lost time was lost items (about 53) |
| **D0** Isaac preparation | Everything the port needs, in NVIDIA Isaac Sim 6.2 | Scenes in USD, the same walking policy file, arm picks in attach mode | ✅ Walks within 17–26 % of Gazebo's speed; 9/9 picks stored; $1.07 of GPU |
| **D1** Isaac port + comparison | The same pipeline in Isaac, and how much the simulator changes the result | Changes only in the simulator layer; a 2-seed side-by-side demo instead of a full row (~60 GPU h) | ✅ Seed 3: Isaac level with Gazebo at sim 1500 s (5 items placed each, 0 falls, 0 violations) at half the simulation speed. Seed 6: the run ended at spawn in Isaac (the fall check was live before the robot had stood up). [Results and video](../results/d1/demo/README.md) |

**One change per row, where possible.** Each row is meant to isolate one upgrade. In practice a benchmark row takes 20–30 hours (10 scenes on a laptop CPU at about a quarter of real time), and one run often uncovers several connected problems: fixing one exposes the next. So some rows carry more than one change, B5 most of all: the collision check, the one-item basket it forced, the arm and bin fixes from the localization work, and that work's stricter geofence margins, which came along only because B5 was built on top of it. Such a row measures the bundle, not each part. To keep the parts apart anyway, every fix is a config switch that can be turned off, each was first checked in an isolated test or a single development run, and [B5's section](#b5-collision-checked-arm-moves-row-b5_single) lists what each row adds against the row before.

## Summary by part

**Part A: the pipeline and the benchmark.** The robot, the beach and every pipeline component are built, first as *baselines* that read the simulator's ground truth, so the whole loop could run end to end before any part was made hard. The first complete unattended run collected and sorted all 6 items of a small dev scene. `make bench` then runs 10 seeded scenes overnight; the baseline row has zero safety violations and every collected item in the right bin, but most runs end in a fall or a navigation stall.

**Part B: make the robot better, still on ground truth.** Each upgrade fixes one failure seen in the benchmark and adds one row, judged against the row before. B1 fixed where items are released over a bin, B2 removed the risky walk between the bins, and B3 removed the navigation stalls: from 17 to 39 collected items, three scenes finished completely. Falls of the walking controller then ended most runs, so B4 replaced it with a learned policy (`robot_lab`), calibrated for the task's small moves: no falls in the final row, 75 collected items and seven scenes finished. Three of the ten runs still ended stuck beside a bin.

B5 was added after the localization work (below): every arm-rule violation found there was a contact the arm planner never checked. The planner now checks each arm move, along its whole path, against the robot's body, the basket, the items already in it and the bin, with 5 mm of clearance. A move that fails takes another option or is refused. Packing several items per compartment didn't survive the check: items land 5–15 mm off their planned spot in the simulator, and a packed compartment then often held an item that no checked move could lift out again. The robot now stores one item in the middle of each compartment, and only if that item could still be lifted out wherever it lands within the measured drop and walking error. That costs time: it walks to the bins after every two items, and each store takes 12–33 s of planning and checking. The row also carries the arm and bin fixes from the localization work (below): arm joints capped at 0.3 rad/s, the wrist kept near its last turn, a fresh approach before each place, and places only from straight in front of the bin. It also keeps that work's stricter safety margins, which stay on with ground truth: the geofence stop starts 0.5 m from the fence (was 0.3 m), and search lanes stay 0.7 m inside it. So it doesn't isolate the collision check: compared with the B4 row, it measures the check, the one-item basket and those fixes together.

The B5 row collected 89 of 110 items (B4: 75), all in the right bin, with no falls, no safety violations and no run stuck at a bin. Five scenes finished; the other five hit the 200-minute wall-clock cap, because the robot now walks to the bins every one or two items. The check still refuses some items: 7 flat cigarette packs and 3 glass bottles stayed on the beach because no checked move could store them. Whether the check also prevents the arm violations seen in the localization work (below) could not be shown on ground truth: those all happened with the EKF on, and the ground-truth rows had none. C1's second row, on top of B5 (below), had no arm contact during a move.

B6 compared MoveIt 2 with that planner on the same scenes, with every MoveIt path judged by the same collision check (`planner:=b6`; `planner:=b5`, our straight-line planner, stays the default). It didn't help: every path MoveIt actually ran was its point-to-point plan, the same straight joint line our planner already takes, and the row collected 90 of 110 items (B5: 89) with 14 % more simulated time. The row also failed on one safety violation that no planner change explains. The robot stopped for the walking person and was at rest within a quarter of a second, but the walking policy then swayed it about 2.6 cm while standing still. The safety rule read that sway as motion near the person. The same sway, smaller, follows every stop; B7 added it to the stop model (below).

**Part C: replace ground truth with real components.** One component at a time: localization, then the robot's three looks at an item (far detection while searching, close detection before the grasp, classification of the held item), and finally physics: items held by contact forces instead of being attached to the gripper. The comparison of arm planners (MoveIt 2 against our own) changes no input, so it is a Part B step (B6). Each row is expected to be equal or worse than the ground-truth rows and shows what making that component real costs. Each component is first checked offline, on scenes and images of its own; it gets a benchmark row only if it passes, and a failed check is reported with its numbers and causes instead. C1 is done: the EKF passes its own drift check, but its benchmark row failed on one safety violation (below). C3 and C4 are checked offline on one shared set of generated layouts: 4 to tune on, 8 to judge on, each judged once. The far look (C3) only has to flag anything worth a closer look. A pretrained text-prompted detector (YOLOE) found 11 % of the trash within 4 m. Our own depth detector (fit the sand plane, flag every blob above it) found 90 %, with 1.4 % of its flags on bare sand, at 9.6 % of the frame rate (limit 10 %), so it passes. The close look (C4) decides litter or not, and that half passes: 95.7 % of trash kept, 9.4 % of distractors called trash. Its pick pose is within the gripper's limits on 75 % of views, but the rule, written before any number, asks for every view. The food container alone leaves 0 cm of slack in the gripper, and a few views per item merge the item with the sand. So C4 fails as a whole. Together, the two looks propose and correctly pose 70 % of the trash, and pick up no distractor. Steps that aren't real yet keep their ground-truth version, so physics grasping (C6) went ahead with ground-truth poses.

Physics grasping (C6) was measured by replaying the same 71 recorded pick moments from five benchmark scenes, once with the simulated attach and once with contact physics, instead of running full rows. The plain scripted pick in physics stored 36 items against attach's 38, with no arm-rule event. Its misses are long items (bottles, the food container) lying across the jaws. Grasp options that turn the jaws to the item's narrow side fixed those misses, but the item then sat off-centre in the jaws and fell beside the compartment when released: 37 and 36 stored, with or without the added checks (a close check, a force guard and a second look), short of the rule's margin of 8. An off-the-shelf scorer (`simple_grasping`) stored 34. So C6's result is the plain physics pick, and the next fix is in the store, not the grasp. The material classifier (C5) failed on fresh crops: our colour-based one sends 49 % of the recyclables to the recyclable bin (the rule asks for at least 50 %), and the zero-shot one (MobileCLIP) 0 %, because it reads a clear plastic cup as PET and its threshold then closes the bin to keep contamination under 10 %.

C1 (localization) gets furthest. Its first row collected 87 of 110 items, more than the ground-truth row, with no falls and a mean position error of 0.16 m, but it broke the arm safety rule 5 times. The rule: no arm joint may move more than 0.03 rad within half a second while a person is near. Each re-run stops at its first violation, and each stop has exposed one more cause:

1. The supervisor read the robot's speed from the EKF map pose, which jumps with each GNSS fix. It now uses leg odometry.
2. An arm move stopped for safety coasts on, about 0.045 rad for every rad/s of joint speed. Arm joints are now capped at 0.3 rad/s.
3. The learned walking policy creeps towards the bin while the arm works. After a few places in a row, the folded gripper hooked on the rim and the bin pushed the arm. The robot now re-approaches the bin before each place, and it starts a place only if it isn't too close.
4. Navigation accepts any heading at the bins, so the robot often placed from up to 0.6 m to the side of the bin. From there the arm can catch the corner of the bin's wall. The final approach now ends straight in front of the bin and facing it. A geometry test checks the arm's whole path against every bin wall for that window.
5. While lowering a bottle into the basket, the wrist turned half a revolution and swung the bottle through the basket walls. Store and unload moves now keep the wrist turn nearest to where it was.

Every one of these causes was a contact that no part of the arm planner checked, so C1 was paused while B5 (above) added that check.

C1 then ran again on top of B5, against the B5 row on the same scenes (row `c1_b5_ekf`, [per-seed results](../results/results.md#row-c1_b5_ekf-per-seed)). It collected 88 of 110 items (B5: 89), all in the right bin, with no falls. The position error stayed small: 0.14 m on average, 0.29 m at the 95th percentile, well inside the 0.5 m geofence margin. B5's collision check removed the arm contacts during moves, but the row still failed on one safety violation: on one scene the robot ended an escape from the residual bin closer than the arm's safe distance, and the bin's rim pushed the folded arm. The same kind of bin-side escape left one other run stuck. The EKF also cost pick attempts: only 41 % of picks succeeded (B5: 86 %), because the world model held entries 0.2–1 m away from any real item. Most of these failed picks took only seconds, so the collected count barely moved. Neither cause was traced before the row.

C1 is closed with that row. The EKF is selectable (`localization:=ekf`), but the default keeps ground-truth localization, so the later Part C steps (detection, classification, physics grasping) are measured without the EKF's errors mixed in. Before the final row, the misplaced world-model entries were traced to the EKF's map pose jumping 0.5–1.3 m in its first ~30 s: the world model now holds detections until that pose is steady.

**The final row: everything real at once.** Row `c_all` ran the three parts that passed (EKF, far detector, physics picks) together on the 10 scenes, against `b5_single` (89/110). It collected **29 of 110** items, every one in the right bin, with no falls, but every run hit the wall-clock cap and the row has **3 safety violations**, so it failed. Separately, these parts had cost about 15 items. Splitting the loss by where each run's time went:

- **The far detector's phantoms (about 53 items).** Its flags that turned out to be nothing still cost a walk and a close look each, 1700–2300 s of every 3600 s run.
- **The bins without a camera (about 15).** The far detector flags blobs but doesn't name bins, so the robot found the bins from its EKF position alone, up to 0.34 m off sideways. It placed from too close, which hooked the arm on a bin twice (one was a violation), and dropped 6 items beside the bins. No single check could see this: C3's check measured trash only, and the bins had always been found by ground-truth perception.
- **Physics picks (about 8).**

The loss was far above the sum, so the rule called for one more row with the largest part, the far detector, back on ground truth. Row `c_all_no_c3` collected **58 of 110**, with **1 safety violation**. Without the phantoms, the physics picks cost 16 items (4.7 when replayed alone): missed picks, slower stores, and 3 items that fell out of the basket. A new failure cost 9 more: on four scenes a bin's final approach stopped 2–4 cm short three times in a row, a backward step too small for the walking policy to make, so that compartment stayed full for the rest of the run.

Three of the four violations in the two rows are one class: the robot stopped for the walking person during a turn and kept moving at 6–7 cm/s for about a second after the command was zero. The fourth is the arm hook above: the arm sprang back when a turn freed it. The safety values were not changed during the rows; the policy's run-on after a turning stop is not covered by the stop model, and the project ends with it open. Per-seed results: [`results/results.md`](../results/results.md#row-c_all-per-seed).

**Part D: Isaac Sim.** D0 prepared everything the port needs and ran it in NVIDIA Isaac Sim 6.2 on two short rented-GPU sessions ($1.07 in total): the 11 benchmark scenes open and render from the same views as Gazebo; the robot walks with the same `robot_lab` policy file as in Gazebo (17–26 % slower forward, turning within 8 %, no falls on flat ground or dunes); and the arm picks a bottle, a can and a cup from 3 spots each and stores all 9 in the right basket compartment. D1 ported the whole pipeline (changes only in the simulator layer) and compared it with Gazebo on 2 seeds (~$5.50 of GPU): on seed 3 Isaac kept pace with Gazebo (5 items placed each by sim 1500 s, 0 falls, 0 safety violations) at half the simulation speed; on seed 6 the run ended at spawn because in Isaac the task's fall check starts before the robot has stood up. Open Isaac questions are left to a separate follow-up project.

## Components: what was built and what would come next

In this project a *baseline* reads the simulator's ground truth. Each baseline is built first so the whole pipeline can be tested end to end. Each one is then replaced by a real implementation behind a launch argument, and the baseline is kept for comparison.

| Component | Implemented | Next step, if the project continued |
|---|---|---|
| Locomotion | [legubiao/quadruped_ros2_control](https://github.com/legubiao/quadruped_ros2_control) (pinned, two small patches) running the pretrained `robot_lab` policy (B4, see [B4](#b4-walking-controller-done-row-b4_robot_lab_flip)); fall detection makes the legs go passive. The basic model-based controller stays selectable (`locomotion:=legubiao`) | An own Isaac Lab RL policy, trained with slow commands and the arm's weight; a stop model for its run-on after a turning stop |
| Robot | Go2 + Interbotix WidowX 250 6DOF + custom wide jaws (2–15 cm) + 34 × 30 cm basket, own xacro | — |
| World | 10 seeded scenes (25 × 20 m, 8–15 trash items, 6–12 distractors, a walking person in 5 of them), textured procedural meshes (A1 add-on) | — |
| Localization | Ground-truth pose published as `/odom`, `/odom/global` and TFs (default). C1's dual EKF + `navsat_transform` over noisy GNSS, leg odometry and IMU (`localization:=ekf`, own EKF `localization:=own_ekf`) | — (C1 done) |
| Mapping | Static traversability grid from the terrain (steep slopes and water are blocked) | — |
| Perception | Ground-truth detections from the simulator (default). Far look: our depth detector (`perception:=far_classical`, C3 passed). Close look: `inspect:=ground_truth` (the real one, C4, failed) | A bin class in the far look (the final row found the bins without a camera reference); fewer flags that turn out to be nothing |
| Classifier | Ground-truth material + sorting rules from config | C5 failed (zero-shot MobileCLIP and an own colour classifier); a prompt or threshold per class, and crops of physics-held items in the fit |
| World model | Removes duplicate detections, tracks the coverage grid and what is in each compartment | — |
| Navigation | Nav2 (NavFn planner + Regulated Pure Pursuit) plus a camera-relative final approach | — |
| Grasping | Own IK and reach-envelope module, scripted top-down pick, collision-checked moves (B5), "attach on contact" in simulation (default). Picks by contact physics (`grasp_mode:=physics`, C6), with grasp candidates (own and `simple_grasping`), a close check, a force guard and a second look as switches | A store release that keeps an off-centre item inside its compartment |
| Safety | Rule-based supervisor, the only publisher of `/cmd_vel`: person slow/stop, e-stop, geofence, arm interlock | — |
| Task | State machine with retries, skips, pause on a safety state and fall handling; one event log per run | — |
| Benchmark | `make bench`: 10 seeded scenes headless, one JSON per run, metrics from the final ground truth, one row per configuration in `results/results.md` | — |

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

### B6 Arm planner comparison (done, row `b6_moveit`, failed)

MoveIt 2 against our own collision-checked planner, same ground-truth inputs, judged against B5's row. With `planner:=b6`, MoveIt 2 plans every arm move (Pilz PTP, then RRTConnect) and B5's check re-checks each path. Every path the robot actually ran was a PTP path, the same straight joint line our planner takes. The row collected 90 of 110 items (B5: 89) in 14 % more simulated time, and failed on one person-rule violation that no planner explains: after a stop the walking policy swayed about 2.6 cm, which the benchmark read as motion near the person. Our planner stays the default (`planner:=b5`); MoveIt stays selectable.

### B7 Settling sway in the stop model (offline only)

The supervisor's stop model now adds 0.5 s of stopping time while the robot moves or moved within the last 0.5 s, to cover the sway B6 showed (`settle_time_s`). Checked offline on 182 recorded stops (the worst ended 0.40 s past the old model); no row of its own. It is on in every later row (`c1_b5_ekf`, `c_all`, `c_all_no_c3`).

## Part C: Ground truth → real

Each step swaps one ground-truth baseline for a real component. A row is expected to be equal or worse than the ground-truth row: it reports what making that component real costs, judged by a component check with a pass rule, by safety, and by the gap to the row before.

### C1 Localization (done, row `c1_b5_ekf`, failed)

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

**Row `c1_b5_ekf`** (2026-11-23, 10 scenes, against `b5_single` on the same seeds; [per-seed results](../results/results.md#row-c1_b5_ekf-per-seed)):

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

**Why ground truth stays the default.** C1 is closed with this row (an upgrade counts once its row is recorded). `main` keeps ground-truth localization as the default, so C3–C6 are each measured with only their own component real. The EKF joins again in the final row with every passed component. The EKF is on `main` as `localization:=ekf`.

**Before the final row.** The misplaced world-model entries were traced: the EKF's map pose jumps 0.5–1.3 m in its first ~30 s, while the GNSS fixes pull it in. The world model now holds detections until that pose is steady (`world_model.startup_steady`; under ground-truth localization the pose is always steady, so it changes nothing there). Escapes can record and retrace their trail in odometry instead of the jumping map frame (`escape.trail_frame`, default `map`). The bin-side stuck run was not fixed: there the folded arm was pinned on the bin wall after the body slid toward it during a place, and a different escape command wouldn't free it.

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

### C5 Classifier (done: failed, both classifiers)

A zero-shot classifier (MobileCLIP-S2 through OpenCLIP) on close-up crops of the held item, compared with an own classifier on colour features and nearest centroids. The rule: at most 10 % of the items in the recyclable bin are not recyclable (contamination), and at least 50 % of the recyclables get there (reach). A first check on 48 held-out crops failed narrowly on contamination (13.0 % own, 12.0 % MobileCLIP).

The final check used fresh crops from the replayed picks (below): each frame cut to its own held item, so the item fills about half the crop. Tuned on one half (split by item model), judged once on the other (56 crops):

| Classifier | Contamination | Recyclable reach | Accuracy | Time per crop |
|---|---|---|---|---|
| Own (colour features) | 0 % | **48.9 %** | 53.6 % | 8 ms |
| MobileCLIP-S2 | – (nothing sent) | **0 %** | 83.9 % | 240 ms |

Both fail reach. MobileCLIP is the more accurate, but in the tuning half it sends a clear plastic cup (residual) to the recyclable bin with high confidence, so the only threshold that keeps contamination under 10 % sends nothing there at all. The own classifier sends most glass and metal to residual. On crops of items held by physics instead of attach, both get worse (own 0–21 % accuracy, MobileCLIP 58–73 %): how the item sits in the jaws changes what the camera sees. C5 stays out of the final row; sorting there reads the true material. Next options: a residual prompt for clear cups or a threshold per class, and physics crops in the own classifier's fit.

### C6 Physics grasping (done: scripted pick in physics; grasp options didn't pass)

Picks by contact physics instead of the simulated attach (`grasp_mode:=physics`): the jaws close on the item and only friction holds it. The pick pose still comes from ground truth (C4 failed), and the bin unload still attaches.

**How it was measured.** Not with full rows, which take 20–30 h each, but by replaying recorded moments: a benchmark run records the scene and the robot's pose at each pick, and a rig puts the simulator back into that state and runs only the pick and the store. 71 such moments from 5 scenes were replayed in every variant, so each variant is judged on the same picks. The noise floor, from replaying the same seed three times in attach mode, is 1 item in 9 cases, about 8 items over 71. A grasp variant had to beat the plain physics pick by more than that, with no arm-rule event and no more than 30 s more per pick.

| Variant (71 paired picks) | Stored | Grip: held / slipped / missed | Fell outside the compartment on release | Median pick (sim s) |
|---|---|---|---|---|
| Attach (reference) | 38 | – | – | – |
| **Step 0: scripted pick, physics** (C6's result) | **36** | 50 / 5 / 8 | 0 | 24.2 |
| Step 1: grasp candidates (own scorer) | 37 | 56 / 11 / 0 | 3 | 25.9 |
| Step 1: candidates from `simple_grasping` | 34 | 55 / 8 / – | 5 | 25.2 |
| Step 2: own candidates + close check, force guard, second look | 36 | 56 / 10 / 0 | 7 | 25.4 |

- **Step 0** loses 2 items to physics, with no arm-rule event. Its misses are the long items (the food container and the bottles) lying across the 15 cm jaws. Two fixes came first: the store releases the item from above its spot instead of lowering it in, and the descent to the pick keeps the jaws' opening (`keep_jaws`).
- **Steps 1 and 2** turn the jaws to the item's narrow side, and the misses go to zero. But the item then sits off-centre in the jaws, and released over its spot it lands beside the compartment. Both gain the long items and lose as many in the store, so neither beats step 0 by the floor. The force guard never fired (peak 36 N against a 47 N limit set from the measured descents), and the checks can't see a store miss.
- **Off-the-shelf** `simple_grasping` (both implementations, as for every upgrade) offered no candidate inside the arm's reach for 6 items, against 3 for ours.

The cost of physics is now in the store release, not the grasp: lower the item before releasing it, or place it by its measured pose in the jaws. That is future work. Step 0 joins the final row.

### Final row: every passed part real at once (row `c_all`, failed)

The three parts that passed their checks run together: the EKF (C1), the depth far detector (C3) and physics step 0 (C6), with the close look and the classifier on ground truth, our planner (`planner:=b5`), and B5's switches. Judged against `b5_single` on the same seeds. The single costs from the checks added up to about 15 items (C1 1, C3 8.8, C6 4.7). The rule set in advance: if the row loses more than 10 items beyond that sum, one leave-one-out row runs without the part with the largest excess.

| | `c_all` | `c_all_no_c3` (far detection on ground truth) | `b5_single` (ground truth) |
|---|---|---|---|
| Ends | 10 wall-clock cap | 4 done, 6 wall-clock cap | 5 done, 5 wall-clock cap |
| Collected | 29/110, all in the right bin | 58/110, all in the right bin | 89/110, all in the right bin |
| Falls | 0 | 0 | 0 |
| Safety violations | 3 (2 person, 1 arm) | 1 (person) | 0 |
| Successful picks | 65/149 (0.44) | 110/220 (0.50) | 143/166 (0.86) |
| Localization error | mean 0.139 m, p95 0.292 m | mean 0.137 m, p95 0.284 m | – |

**Where the items went.** Each run's simulated time was split by what the robot was doing and what became of the item, and compared with the same scene in `b5_single`, in items (loss in seconds divided by the reference's seconds per collected item):

| Part | `c_all` | `c_all_no_c3` | Single cost |
|---|---|---|---|
| Far detector's phantoms: walks and close looks at flags with nothing there | +53.2 | – | 8.8 |
| Bins found without a camera (EKF position only) | +15.0 | – | – |
| Physics picks: misses, slower stores, items fallen out of the basket | +7.8 | +16.1 | 4.7 |
| A bin's approach failing 3 times: its compartment stays full | +2.3 | +8.8 | – |
| Searching without a target | (in C3) | +5.4 | – |
| EKF alone | −3.8 | +2.5 | 1 |

- **The phantoms dominate.** Each flag that turns out to be nothing still costs a walk and a close look; in `c_all` that took 1700–2300 s of each 3600 s run. The far detector's own check measured how many flags were bare sand from the search lanes (1.4 %), not what the flags cost the task.
- **A cross-phase gap: the bins have no camera reference under the far detector.** The task places at a bin from the bin's last detection when it has one. `far_classical` emits only class-less candidates, so every bin approach in `c_all` ran on the EKF's map position, up to 0.34 m off sideways. 11 places started inside the arm's safe distance: one hooked the arm (the arm violation), one pinned it for the rest of the run, and 6 items were released beside their bin. Neither component's own check could see this.
- **Without phantoms, physics costs more than replayed.** In `c_all_no_c3` the physics picks cost 16 items against 4.7 in the replays, from missed picks, slower stores and 3 items that fell out of the basket.
- **A new bin failure.** On four scenes a bin's final approach stopped 2–4 cm short of its place distance three times in a row; the walking policy doesn't make a backward step that small, and after three failures that compartment stays full for the rest of the run. Single failures happen in the ground-truth rows too (19 in `b5_single`), but there the retry recovers.
- **One safety class.** Three violations are the robot moving at 6–7 cm/s for about a second after a stop during a turn (twice turning toward a far-detector flag, once in an escape turn without the far detector); the fourth is the arm hooked on a bin, springing back when a turn freed it. Safety values were not changed during the rows. Covering the run-on after a turning stop in the stop model is the open decision.

Part C ends here: every part was measured alone and together, and the final row is recorded as failed. Both rows and their per-seed results: [`results/results.md`](../results/results.md#row-c_all-per-seed); the setup is the config profile `config/profiles/c_all.yaml`.

## Part D: Isaac Sim

- **D0 Preparation (done 2026-11-14, $1.07 of GPU):** everything before the pipeline can run in NVIDIA Isaac Sim 6.2. Almost all of it was built and tested on a Mac without a GPU (151 tests, including the walking and picking loops against a kinematics-only fake simulator), then checked in two short sessions on a rented RTX 4090.
  - **Scenes (D0a):** the 11 benchmark scenes as USD files; every one opens without errors, renders from the same views as Gazebo, and its trash rests.
  - **Walking (D0b):** the robot imported from our URDF walks with the same `robot_lab` policy file as in Gazebo, run in numpy with the Gazebo controller's exact input and output convention. Flat ground: 0.179 m/s for a 0.2 m/s command (Gazebo 0.216), 0.314 rad/s for 0.3 (Gazebo 0.290); on the dunes of scene 3 similar; no falls.
  - **Picking (D0c):** our own grasp planner's plans, in attach mode: a bottle, a can and a cup from 3 spots each, all 9 stored in the right compartment, the robot never tilting more than 4°.
  - **Three bugs found on the GPU**, each now covered by a Mac test: the URDF importer hides all physics behind an unselected variant; the policy's command was scaled twice; a kinematic carried item (infinite mass) shoved the robot over, so the carried item now has no collisions.
  - The pick video doesn't show the carried item (it isn't rendered while held); it is re-recorded in D1's first GPU session.
- **D1 Port and comparison (done 2026-12-02, ~$5.50 of GPU in total for D1):** the same pipeline runs in Isaac with zero changes outside `sim/` and `sim_bridge_isaac`. All six controllers run in Isaac's in-process controller manager, and the robot walks through the same safety supervisor and walking policy as in Gazebo.
  - **Getting there:** several short rented-GPU sessions. Two causes of an early speed and stability mismatch were found and fixed: the policy ran at the wrong rate (it now runs at Gazebo's rate), and the IMU's orientation was frozen. After that the port was checked bottom-up with probes whose pass rules were fixed in advance. Standing tilt is 0.8° in both simulators; the walk is 22 % slower than in Gazebo; the arm settles only on PhysX's own position drives, so it uses them.
  - **The comparison:** a full row would take about 60 GPU hours at Isaac's 0.15× real time, so D1 ends with a 2-seed demo instead of a row, both simulators on the same commit. Seed 3: by sim 1500 s both had picked 8–9 items and placed 5, with 0 falls and 0 safety violations; Isaac's first place came 63 s later (the slower walk). Seed 6: the Isaac run ended at sim 0.1 s. The robot lands hard at spawn on that seed, and in Isaac the task (and its fall check) starts before the stand-up, while in Gazebo it starts at ~20 s. The robot was upright again by 10 s.
  - Table, causes of each difference and a side-by-side clip (seed 3, sim 0–400 s): [`results/d1/demo/README.md`](../results/d1/demo/README.md).
- **D2 Comparison:** folded into D1's 2-seed demo above.
- **D3 Soft sand:** not done.

**Isaac work ends here for this project.** Open Isaac questions go to a separate follow-up project: the task's start before the stand-up, the slower walk, the arm's controller, a walking policy trained in Isaac Lab, a full row's GPU cost, and soft sand.

## Engineering notes

- **Cross-phase tests.** Unit tests check that the parts fit together physically: the gripper fits every item, the arm reaches every compartment position and both bins, and the arm's sweep clears the bin wall. They were added after a run where the folded arm hit a bin and levered the robot over.
- **Debugging in a slow simulation.** The simulation runs at about 0.4× real time on the laptop CPU. A full scene takes about 15 simulated minutes, or 40 wall-clock minutes. Problems found in Gazebo runs and fixed include wall-clock timeouts that fired too early at that speed, "phantom" items from a gripper TF that lagged behind the camera, falls caused by walking with the arm raised, and the robot being unable to back away from a bin under Nav2. Each fix is backed by a regression test.
- **About 750 unit and node tests** (`make test`, also in the dev container) run against a fake simulator, without Gazebo; another ~350 cover the Isaac side on a Mac (`pytest sim/isaac`).
- **Replays instead of rows.** A full row takes 20–30 hours. For C6 and C5 a rig replays recorded pick moments (scene state and robot pose) through the real grasping node, so every variant is judged on the same picks in a fraction of the time. Its fidelity was checked first on 161 recorded picks: 78 % repeat the recorded outcome (the limit was 90 %; the differences are re-aimed picks, items within millimetres of the reach envelope's edge, and stores that went the other way), and the item's held offset agrees to 0.85 cm (median). It was accepted with those caveats, and every comparison is paired on the same replayed cases.
