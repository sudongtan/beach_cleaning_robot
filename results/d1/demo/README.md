# D1 demo: the same pipeline in Gazebo and Isaac Sim (seeds 3 and 6)

The whole pipeline runs unchanged in both simulators: the same ROS 2 nodes, ground-truth inputs, the robot_lab walking policy, the safety supervisor and the task. Only `sim/` and `sim_bridge_*` differ. This is a 2-seed demo, not a benchmark row: a full 10-seed Isaac row would take ~60 GPU hours.

**Result:** on seed 3 Isaac kept pace with Gazebo. By sim 1500 s both had placed 5 items, with 0 falls and 0 safety violations. On seed 6 the robot tipped over at spawn in Isaac. The task's fall check fired at sim 0.1 s, so seed 6 has no Isaac result. The robot did stand up again within 10-30 s; the fall check was live too early (see below). Isaac stepped at about half Gazebo's speed: RTF 0.15 vs 0.29.

## Video (seed 3, sim 0-400 s, 9x)

[`video/d1_demo_side_by_side.mp4`](video/d1_demo_side_by_side.mp4): 44 s, Gazebo on the left, Isaac Sim on the right. Both sides use the same chase camera (2.6 m behind, 1.5 m up) and show the same sim time in every frame.

![frames at sim 28, 73, 118 and 271 s](video/d1_demo_side_by_side_frames.png)

- The clip comes from separate runs of seed 3 with the camera on. Rendering slows both simulators, and the clip's RTF labels (0.14 / 0.13) are those runs' speeds. The table below comes from the measured runs, which had no camera. Within 400 s the two clip runs do not take the same path: Gazebo first picks `wm_003` (67.6 s, residual) and Isaac first picks `wm_001` (62.6 s, recyclable). Small physics differences add up over the run.
- What the clip shows: the walk, the pick, the store into the basket and the first place at the bins. In Isaac's run the first place is at 312 s, in Gazebo's at 243 s.

## Table (measured runs, cap 1500 s sim)

Gazebo ran to 3600 s (it started before the 1500 s cap was chosen). Its numbers at 1500 s come from the task's own events (`--cut 1500`). The full Gazebo run and the earlier `b5_single` row (same seeds, 2026-11-17) are context.

### Seed 3

| | Gazebo `b5_single` (context) | Gazebo `d1_demo_gz` | Isaac `d1_demo_isaac` |
|---|---|---|---|
| picks / stores / places ok by sim 1500 s | 9 / 6 / 5 | 8 / 6 / 5 | **9 / 6 / 5** |
| first pick / store / place (sim s) | 68 / 116 / 253 | 63 / 111 / 253 | 64 / 117 / 316 |
| end (full run) | done 2796 s, 7/9 | done 3001 s, 8/9 | sim cap 1500 s, 5/9 |
| sorting accuracy | 1.00 | 1.00 | 1.00 |
| falls / safety violations | 0 / 0 | 0 / 0 | 0 / 0 |
| RTF (sim / wall) | 0.294 | 0.285 | 0.151 (app stepping 0.152) |
| wall time | 2.64 h | 2.92 h | 2.76 h for 1500 s |
| commit | `1be73b8` | `ebbbdcb` | `d1` `88a06fb` (copied to the host without git; P0 judge fix `fc9d032` applied there) |

### Seed 6

| | Gazebo `b5_single` (context) | Gazebo `d1_demo_gz` | Isaac `d1_demo_isaac` |
|---|---|---|---|
| picks / stores / places ok by sim 1500 s | 8 / 5 / 5 | 8 / 5 / 5 | 0 / 0 / 0 |
| first pick / store / place (sim s) | 100 / 151 / 311 | 75 / 128 / 282 | - |
| end (full run) | done 2661 s, 6/8 | done 2545 s, 6/8 | **fell at spawn** (task fall check at sim 0.1 s) |
| falls / safety violations | 0 / 0 | 0 / 0 | 1 / 0 |
| RTF | 0.301 | 0.295 | 0.149 (app) |

Run files: `results/runs/d1_demo_{gz,isaac}_s{3,6}.json`, logs in `gazebo/` and `isaac/`. Table made with `sim/isaac/tools/demo_compare.py --cut 1500`. Picks are counted as successful pick events, so they include re-picks of the same item.

## Why the two simulators differ

| Difference | Evidence | Status |
|---|---|---|
| **Seed 6 tips over at spawn in Isaac** | Spawn probe (`isaac/s6_spawn_probe/`): the robot is already tilted 23° at the first sample (t = 0.001 s) and peaks at 73° within 0.5 s. IMU and ground truth agree, so the measurement isn't wrong. Spawn height 0.67 m vs 0.58 m on seed 3. As a control, seed 3 stays under 6°. The task's fall check fires at 0.1 s (43.7°). This is reproducible across 2 runs. In Gazebo, seed 6 spawns and runs normally. The robot recovers: by 10-30 s its tilt is ≤ 2.1° and its height is 0.49 m. In Isaac, though, the task starts at sim 0.1 s, while the robot is still settling. In Gazebo the task starts at 19-20 s, after the stand-up. | Most likely cause: the fall check is live during spawn. Seed 6 has a harder landing than seed 3, but the robot does stand up. Why the task starts so early in Isaac, and why seed 6 starts tilted, are not checked yet |
| **The walk is ~22 % slower** | Probe P5 (2026-11-25): 0.164 m/s for a 0.2 m/s command, vs Gazebo's speed. The legs step at 3.3 Hz vs Gazebo's 4.05 Hz. The policy has no velocity input, so walking speed follows the contact physics. On seed 3 it shows up in the first place: 316 s in Isaac vs 253 s in Gazebo. It does not show up by 1500 s. | Known, no fix (D0b's ±30 % rule passes) |
| **The body turns left while the arm reaches down** | Both simulators do it: the base turns +0.06..+0.23 rad in 7 of 9 Gazebo attach checks (2026-12-01) and +0.147 rad in Isaac P6. This makes the grasp land 0.08-0.12 m off the item in both. | Same in both: not a simulator difference |
| **Isaac runs at about half Gazebo's speed** | RTF 0.15 (Isaac on an RTX 4090; physics ~3 ms per step on CPU dynamics, plus the ROS bridge) vs 0.29 (Gazebo on the laptop CPU). Running two Isaac stacks side by side gave no gain (0.265 combined, 2026-11-25). | Known; this is why a full row would take ~60 GPU h |
| **The arm uses PhysX position drives** | Under our torque chain controller (`isaac_pd_chain`) the arm never settled (P3, 2026-11-25). With `controllers.mode: drive` (PhysX joint drives) it settles. Gazebo uses ros2_control's position interface. | Choice for Isaac, `bridge.yaml` |
| **IMU needs PhysX → USD write-back** | With write-back off (a speed fix from D1-2) Isaac's IMU orientation was frozen, so the policy and the fall check were blind. With write-back on, P1/P2 pass: standing tilt 0.8° in both simulators. | Fixed 2026-11-25 |

## Cost

GPU sessions for the demo (vast.ai RTX 4090, ~$0.42-0.44/h; estimates until the invoices arrive):
- the measured runs plus the video run: ~4.7 h, ~$2.10. This includes ~40 min of idle time at the end that was a mistake.
- the seed 6 spawn probe: ~0.5 h, ~$0.21.

Details are in `budget.md`.
