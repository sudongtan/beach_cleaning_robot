# Design decisions

The trade-offs that shaped the project, each with the evidence behind it and the alternatives that were rejected. Numbers come from Gazebo runs and tests in this repository; benchmark numbers come only from [`results/results.md`](../results/results.md).

## Safety

### One gate for every motion command
- **Choice:** the rule-based safety supervisor (`packages/safety`) is the only publisher of `/cmd_vel`. Navigation, the task's own final approach and teleop all publish `/cmd_vel_nav`. The arm doesn't pass through the supervisor, so the grasping node holds it still unless `/safety/state == ok`, and any arm planner added later may only plan; execution stays behind that gate.
- **Why:** a safety layer is only as strong as its bypasses. Keeping the rules in plain Python (`safety/supervisor.py`, thresholds in `config/safety.yaml`) makes them small enough to test exhaustively. The supervisor starts in `stop`, and a missing or stale input means stop, never "keep walking".
- **Rejected:** routing arm trajectories through the supervisor (a second command path inside the component that must stay simplest).

### The geofence is enforced by the supervisor, not only by the map
- **Evidence:** in an early integration run, the task's final approach (direct velocity commands, not Nav2) chased a misplaced item past the edge and over the waterline. Only Nav2's map had kept the robot inside, and these commands didn't go through Nav2.
- **Choice:** near or outside the geofence the supervisor removes only the *outward* component of `/cmd_vel`. Turning and moving inward stay allowed, so the robot can always come back. Property tests (2000 random commands each): the output is never faster than the input, and never further out near the edge.
- **Rejected:** stopping completely at the edge (the robot could never return); checks in the task only (the supervisor is the one place every command passes).

### Stop distance grows with speed
- **Evidence:** the first supervisor stopped at exactly 1.5 m and sent zero at once, but the gait coasted for 0.38 s while the person closed to 1.25 m. The problem was the stopping time, not the reaction time.
- **Choice:** speed and separation monitoring after ISO/TS 15066 (built on ISO 13855, S = K·T + C): the stop threshold includes the reaction time, the robot's measured braking (0.15 m/s²) and the person's approach speed (1.6 m/s), so the robot is at rest before the person reaches 1.5 m. Thresholds: 1.86 m standing, 4.86 m at full walking speed.
- **Known gap:** the `b2_bins` row has one violation. The robot kept creeping at 5–6 cm/s for about a second after the stop, so the braking it achieved was weaker than the model assumes. It is reported, not explained away.

### The benchmark measures the robot, not the person
- **Choice:** a person violation is the robot *moving* (commanded, or > 0.05 m/s measured) while a person is within the stop distance. The closest distance is still reported per run.
- **Why:** the simulated person is scripted and walks up to a robot that has already stopped. A "closest distance" rule would fail a correctly stopped robot, and no change to the robot could fix that.

## Sensing and localization

### No SLAM, no lidar; GNSS fusion instead
- **Choice:** RGB-D head camera, IMU, plain GPS (~2 m RMS, not RTK) and leg odometry. Localization upgrade: `robot_localization` dual EKF + `navsat_transform`, plus an EKF of our own for comparison.
- **Why:** scan matching degenerates in open, feature-poor scenes, and a beach is weak along the shoreline. Outdoor ROS robots usually fuse GNSS. Plain GPS keeps the localization problem real: the map gets the robot to ~0.5 m, and the camera finishes the job.
- **Cost, stated openly:** without lidar, only the forward head camera could see a person. Today `/people` comes from ground truth, which hides this ([limitations](limitations.md)).

### Real localization stays on its branch while the other components are measured
- **Choice:** the C1 EKF is selectable (`localization:=ekf`), but its latest fixes and its row live on branch [`c1-localization`](https://github.com/sudongtan/beach_cleaning_robot/tree/c1-localization); `main` keeps ground-truth localization as the default.
- **Why:** each Part C step should show the cost of its own component only. With the EKF on, more than half of C1's pick attempts failed on world-model entries in the wrong place, which would hide what a detector or a physics grasp costs. All components come together in one final row.
- **Rejected:** stacking every step on the previous one (each row would mix several costs), and a second C1 row after more fixes (~30 h; the step is closed once its row is recorded).

### Measure each part alone, then all together, then leave one out
- **Choice:** each Part C part is judged by its own check first (offline data or replayed picks), and only the parts that pass run together in one final row (`c_all`). If that row loses more than 10 items beyond the sum of the parts' single costs, one more row leaves out the part with the largest excess. The rule was written before the row.
- **Evidence:** the single costs added up to about 15 items, and `c_all` lost 60 against the ground-truth row. Leaving out the far detector (`c_all_no_c3`) recovered 29. The final row also found what no single check could: with the far detector, the bins have no camera reference at all.
- **Rejected:** a full row per part (20–30 h each, and each would still miss the interactions), and leave-one-out rows for every part (one per part is another 30 h each; the attribution showed one part dominating).

### Replayed picks instead of rows for grasping
- **Choice:** C6's grasp variants were judged on 71 recorded pick moments, replayed into the same scene state for every variant, against a noise floor from replaying the same seed three times.
- **Why:** pairing removes the scene-to-scene noise of full runs, and the attach baseline plus four physics variants took under three days, where as rows (20–30 h each) they would have taken about a week. The cost: a replay measures a pick and its store, not what a miss costs a whole run. In the final rows physics cost 7.8 and 16 items, against 4.7 replayed.

## Manipulation

### A custom wide gripper, with its costs written down
- **Evidence:** the stock WidowX gripper opens 0.8–5.2 cm between the finger faces (measured from the meshes), and every beach item is 5.5–12 cm on its narrow side.
- **Choice:** long parallel jaws (2–15 cm) and a larger basket as a second robot variant. Cross-phase tests (`sim/common/tests/test_cross_phase.py`) check every item against the jaws, the basket, the payload, the mass budget and the arm's reach on every `make test`.
- **Cost:** no catalogue gripper has this stroke at this mass, and the arm then exceeds its payload rating ([limitations](limitations.md)).

### Simulated attach first, physics grasping as a measured upgrade
- **Choice:** grasping has `grasp_mode:=attach|physics`. Attach goes through simulator-agnostic services (`/sim/attach`, `/sim/detach`), so the pipeline stays identical for an Isaac Sim port.
- **Evidence:** a [physics-grasp study](../results/physics_grasp/) (10 trials per item: lift, wrist turn, 1 m walk) found two items failing for geometric reasons: the gripper bar hit the tall jar and the 1.5 L bottle. The jar was resized to a real 4 oz product and the bottle removed, rather than tuning the simulation until it passed.
- **Result (C6):** the plain scripted pick in physics stored 36 of 71 replayed items against attach's 38. Grasp candidates (ours and `simple_grasping`) and the added checks fixed the misses on long items but lost as many items in the store release, so none beat the plain pick by the noise floor, and the plain pick is what ran in the final row.

### The bin stand-off is set by the arm's sweep, not the head
- **Evidence:** the robot tipped over twice at the bin while standing still. Forward kinematics showed the folded arm sweeping 0.52 m ahead of the body, past the bin wall; the arm pushed the static bin and levered the robot over. The earlier reach check had kept only the *head* clear.
- **Choice:** place distance 0.87 m, and a test that sweeps every arm move at the bin against the wall. It fails at the old distance, as Gazebo did.

### Every arm move checked, and fewer items per trip in exchange (B5)
- **Evidence:** every arm-rule violation in the localization work was a contact the planner never checked: the gripper hooking a bin rim, a bottle swung through the basket wall. Each was found by one more run stopping at its first violation.
- **Choice:** each arm move is checked along its whole path against the robot's body, the basket, the items in it and the bin, with 5 mm of clearance. A move that fails takes another option or is refused.
- **Cost:** the packed basket didn't survive the check. Items land 5–15 mm off their planned spot, and a packed compartment then held an item no checked move could lift out. The basket now holds one item per compartment, stored only where it could still be lifted out. That means a walk to the bins every one or two items, and 10 items left on the beach in row `b5_single` because no checked store existed.

### Our straight-line planner over MoveIt 2 (B6)
- **Evidence:** with MoveIt 2 planning every arm move (`planner:=b6`) and B5's check re-checking each path, every path the robot actually ran was MoveIt's point-to-point plan. That is the same straight joint line our planner takes. The row collected 90/110 against 89 in 14 % more simulated time. Most refused moves fail at the goal itself (lowering into a tight compartment, reaching over a rim), where no path planner helps.
- **Choice:** `planner:=b5` (ours) stays the default; MoveIt stays selectable.

## Locomotion

### An off-the-shelf blind controller, chosen by measurement
- **Choice:** [legubiao/quadruped_ros2_control](https://github.com/legubiao/quadruped_ros2_control) `basic_quadruped_controller`, pinned, with two small patches.
- **Evidence:** with the full payload it walked straight with 0.2° drift over 10 s. CHAMP drifted 12–32°, and another controller in the same repo rolled over after turns.
- **Second implementation:** the pretrained HIMLoco policy didn't fall in our tests, but doesn't move at the slow speeds needed to approach an item. Its training zeroes commands below 0.2 m/s. It stays selectable (`locomotion:=legubiao_rl`), not the default.
- **Cost:** the blind gait fell in 5 to 10 of the 10 runs of every row up to B3. The fixes before B4 removed the triggers (sideways step between the bins, every distractor an obstacle, no turn-in-place at goals).

### A pretrained policy as the default since B4
- **Choice:** the pretrained `robot_lab` Go2 policy from the same controller repo (`locomotion:=legubiao_robot_lab`, CPU libtorch) replaced the basic controller as the default. The basic controller stays selectable (`locomotion:=legubiao`).
- **Evidence:** 0 falls in the 20 runs of its two benchmark rows, against 7 of 10 in the row before, and 75 of 110 items collected instead of 39, with 0 safety violations in the final row.
- **Alternatives:** HIMLoco doesn't move at slow speeds. Tuned gains of the basic controller fell in 2 of 5 screening runs and picked too slowly. OCS2 wasn't tried (a large build, and `robot_lab` passed first).
- **Cost:** it wasn't trained with the arm's weight or very slow commands, so small moves go through speed maps calibrated on one flat, dry-sand scene. In B4's row 3 of 10 runs ended stuck beside a bin (fixed in B5 by the bin-approach changes). It still doesn't make backward steps of 2–4 cm, which blocked a bin in four final-row runs, and after a stop during a turn it can run on for about a second, which caused three person-rule violations in Part C's final rows.

### Leave room to turn before asking Nav2 (B3)
- **Evidence:** the "collision ahead" stalls came from Nav2's controller, which first checks the robot's current pose. Next to a bin or a seaweed patch, the robot's footprint already touched a lethal cell of the inflated map at every heading, so Nav2 refused every move, even the move away (Nav2 Jazzy source and the stall poses on the map grid, checked offline before any Gazebo run).
- **Choice:** before a Nav2 goal from such a spot, the task first steps the robot clear to a pose with room to turn. B3's row ended no run in a navigation stall (B2: 3 of 10).

## Simulation and benchmark

### The simulator is a component
- **Choice:** components talk only through frozen ROS 2 interfaces. Simulator-specific code lives only in `sim/` and `sim_bridge_gazebo`, and ground truth comes through the same topics a real component would publish. Porting to Isaac Sim should need one new bridge package and no other changes.

### Making a laptop CPU fast enough
- **Evidence:** with the whole stack running, the real-time factor was 0.23. Each Python node using sim time spent 25–40 % of a core just on Gazebo's 1 kHz `/clock`.
- **Choice:** a small C++ node republishes the clock at 100 Hz for our nodes; the leg controllers keep the 1 kHz clock. RTF 0.23 → 0.42 with the robot working; physics unchanged. Making distractors static added about +40 %.

### Results only from logs
- **Choice:** `make bench` runs 10 seeded scenes headless with fixed caps (3600 s sim, a stall detector). Metrics come from the final ground truth (is the item really in the bin?), never from the task's own claims. Rows are generated from the run JSONs, never edited by hand, and every upgrade adds a row, including the ones that made things worse (`b1_rim`).
- **Fall cut-off:** safety events from 2 s before a fall onward are listed apart, not counted as violations. A fall is already a result of its own, and counting its effects twice would hide what the supervisor actually did.

## Perception

### Far look proposes, close look decides
- **Choice:** the far look (while searching, 1–4 m) only flags candidates, with no class. A close look from 0.6–1.1 m, standing and facing the item, decides litter or not and measures the pick pose. Why: at range the head camera sees an item as a few dozen pixels, too few to tell a bottle from a shell. Close up, the same camera sees enough of it to decide and to measure it to the centimetre. The cost is an extra stop at every candidate, including rocks.
- **Interface:** an `/inspect` service and an `INSPECT` task state behind `inspect:=off|ground_truth`. Off is the earlier behaviour, and ground-truth rows stay unchanged.

### Depth before learned models for the far look
- **First choice:** a pretrained text-prompted detector (YOLOE) with no training, compared with a classical depth segmentation of our own. The risks were CPU latency next to Gazebo and procedural trash that doesn't look like the photos the model was trained on. Both came true: YOLOE found 11 % of the trash within 4 m.
- **Kept:** the depth detector (`perception:=far_classical`): one sand plane, every blob above it, size limits from the object list. 90 % recall within 4 m, 9.6 % frame-rate cost at 2 Hz. It doesn't need to know what trash looks like, only that something stands out of the sand. Its weakness is real sand (see [limitations](limitations.md)).
- **Pass rules before numbers:** the C3 and C4 limits (recall, bare-sand rate, frame-rate cost; gripper-derived pose limits) were written into the log before any judged number. Each family was tuned on 4 layouts and judged once on 8 others, so the failed C4 pose rule stands as written.
