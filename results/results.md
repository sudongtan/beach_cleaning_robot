# Benchmark results

Rows are appended by `make bench` (`bench/runner.py`, `bench/report.py`), only from the run JSONs in
`results/runs/<row>_s<seed>.json`; never edited by hand. Spec: 10 scenes (seeds 0–9, `bench/scenes.yaml`),
one run each, headless Gazebo. Compare every new row with the previous one.

Columns (per-run values; "mean (min–max)" over the 10 runs unless it says sum):
- **Row / date / commit / sim:** row name, date the row was written, git commit of the runs (`*` = uncommitted changes), simulator.
- **Components:** locomotion / localization / perception / classifier / grasp mode. `gt` = ground-truth baseline.
- **Caps:** sim-time cap, wall-time cap, stall limit per run (`bench/bench.yaml`).
- **Ends:** how the runs ended: done (task finished), fell, stall (no progress), sim_cap / wall_cap (timeout), dead_stack / startup_failed (infrastructure).
- **Collected:** trash items inside a bin at the end of the run (final ground truth: bin inner box, below the rim), sum over all runs / items in all scenes.
- **Sorting acc.:** items in the correct bin (`config/sorting_rules.yaml`) / items in any bin, over all runs.
- **Contam.:** residual items in the recyclable bin, sum (weighted ×2 in "weighted errors" in the run JSONs).
- **False pickups:** distractors in a bin or the basket, or picked (`pick` event on a world-model item whose ground-truth id is a distractor), sum.
- **Grasp:** successful `pick` events / all, over all runs; "simulated attach" while `grasp_mode:=attach`, "physics" with `grasp_mode:=physics`.
- **Items/min:** collected items per sim minute (from the recorder's start after the stand-up to the end).
- **Falls / stuck / timeouts:** runs with a fall (tilt > 30°); stall ends plus `no_progress` skips; runs ended by a cap. Sums.
- **Distance:** metres walked (ground truth, steps > 1 cm).
- **Dup.:** extra world-model entries for the same ground-truth item (last `/world_model`), sum.
- **Coverage:** share of geofenced coverage cells swept (last `/world_model`).
- **Safety viol.:** person rule (robot moves while a person is within the stop distance), arm rule (an arm joint changes > 0.03 rad within 0.5 s while `/safety/state` ≠ ok; the per-seed table also gives the largest change since the state left ok, slow creep included), geofence rule (`base_link` outside). Sum over all runs; must be 0. Events from 2 s before a fall on are listed apart in the run JSON (`safety.after_fall`).
- **Min person d.:** closest robot–person distance over all runs with a person (m).
- **Class. acc.:** classifier accuracy on the held items (`classify` events vs the true material).
- **Drift:** localization error `/odom/global` vs ground truth, mean of the runs' means (max) in m.
- **Detection:** P / R / mAP; `n/a` while the detector reads ground truth.

| Row | Date | Commit | Sim | Components | Caps | Ends | Collected | Sorting acc. | Contam. | False pickups | Grasp | Items/min | Falls / stuck / timeouts | Distance (m) | Dup. | Coverage | Safety viol. | Min person d. (m) | Class. acc. | Drift (m) | Detection |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 2026-11-04 | 318758e | gazebo | loco legubiao / loc gt / perc gt / cls gt / grasp attach | 3600 s sim / 200 min wall / stall 600 s | fell 7, stall 3 | 17/110 | 1.00 (17/17) | 0 | 0 | 0.92 (69/75) simulated attach | 0.12 (0.00–0.40) | 7 / 3 / 0 | 48 (8–92) | 10 | 0.84 (0.50–1.00) | 0 | 0.22 | 1.00 (69/69) | 0.002 (0.029) | n/a (ground truth) |
| `b1_rim` | 2026-11-04 | f63ed1a | gazebo | loco legubiao / loc gt / perc gt / cls gt / grasp attach | 3600 s sim / 200 min wall / stall 600 s | fell 10 | 12/110 | 1.00 (12/12) | 0 | 0 | 1.00 (50/50) simulated attach | 0.12 (0.00–0.53) | 10 / 0 / 0 | 43 (2–145) | 8 | 0.73 (0.22–1.00) | 0 | 0.09 | 1.00 (50/50) | 0.003 (0.036) | n/a (ground truth) |
| `b2_bins` | 2026-11-04 | c5dfba7 | gazebo | loco legubiao / loc gt / perc gt / cls gt / grasp attach | 3600 s sim / 200 min wall / stall 600 s | done 2, fell 5, stall 3 | 39/110 | 1.00 (39/39) | 0 | 0 | 0.93 (85/91) simulated attach | 0.14 (0.00–0.37) | 5 / 3 / 0 | 135 (0–367) | 13 | 0.82 (0.25–1.00) | 1 | 0.04 | 1.00 (85/85) | 0.002 (0.037) | n/a (ground truth) |
| `b3_nav` | 2026-11-05 | 974f56f | gazebo | loco legubiao / loc gt / perc gt / cls gt / grasp attach | 3600 s sim / 200 min wall / stall 600 s | done 3, fell 7 | 39/110 | 1.00 (39/39) | 0 | 0 | 0.93 (81/87) simulated attach | 0.13 (0.00–0.35) | 7 / 0 / 0 | 169 (0–409) | 15 | 0.76 (0.24–1.00) | 0 | 0.04 | 1.00 (81/81) | 0.003 (0.052) | n/a (ground truth) |
| `b4_robot_lab` | 2026-11-07 | f18c224 | gazebo | loco legubiao_robot_lab / loc gt / perc gt / cls gt / grasp attach | 3600 s sim / 200 min wall / stall 600 s | done 9, stall 1 | 79/110 | 1.00 (79/79) | 0 | 0 | 0.84 (115/137) simulated attach | 0.22 (0.08–0.32) | 0 / 2 / 0 | 313 (42–372) | 26 | 0.99 (0.88–1.00) | 1 | 0.02 | 1.00 (115/115) | 0.003 (0.031) | n/a (ground truth) |
| `b4_robot_lab_flip` | 2026-11-08 | 12c818a | gazebo | loco legubiao_robot_lab / loc gt / perc gt / cls gt / grasp attach | 3600 s sim / 200 min wall / stall 600 s | done 7, stall 3 | 75/110 | 1.00 (75/75) | 0 | 0 | 0.87 (104/120) simulated attach | 0.24 (0.09–0.34) | 0 / 3 / 0 | 251 (36–438) | 22 | 0.96 (0.78–1.00) | 0 | 0.02 | 1.00 (104/104) | 0.003 (0.029) | n/a (ground truth) |
| `c1_ekf` | 2026-11-10 | c4b39ff | gazebo | loco legubiao_robot_lab / loc ekf / perc gt / cls gt / grasp attach | 3600 s sim / 200 min wall / stall 600 s | done 7, stall 3 | 87/110 | 1.00 (87/87) | 0 | 0 | 0.60 (121/203) simulated attach | 0.25 (0.18–0.29) | 0 / 4 / 0 | 288 (33–416) | 73 | 0.96 (0.78–1.00) | 5 | 0.05 | 0.97 (117/121) | 0.157 (0.611), p95 0.350 | n/a (ground truth) |
| `b5_single` | 2026-11-17 | 1be73b8 | gazebo | loco legubiao_robot_lab / loc gt / perc gt / cls gt / grasp attach | 3600 s sim / 200 min wall / stall 600 s | done 5, wall_cap 5 | 89/110 | 1.00 (89/89) | 0 | 0 | 0.86 (143/166) simulated attach | 0.17 (0.14–0.22) | 0 / 0 / 5 | 350 (225–425) | 20 | 1.00 (1.00–1.00) | 0 | 0.03 | 1.00 (143/143) | 0.002 (0.009), p95 0.008 | n/a (ground truth) |
| `b6_moveit` | 2026-11-19 | 09966ff | gazebo | loco legubiao_robot_lab / loc gt / perc gt / cls gt / grasp attach | 3600 s sim / 200 min wall / stall 600 s | done 3, sim_cap 3, wall_cap 4 | 90/110 | 1.00 (90/90) | 0 | 0 | 0.84 (136/161) simulated attach | 0.15 (0.12–0.19) | 0 / 0 / 7 | 300 (186–436) | 22 | 1.00 (1.00–1.00) | 1 | 0.01 | 1.00 (136/136) | 0.002 (0.009), p95 0.008 | n/a (ground truth) |
| `c1_b5_ekf` | 2026-11-23 | 173e41e | gazebo | loco legubiao_robot_lab / loc ekf / perc gt / cls gt / grasp attach | 3600 s sim / 200 min wall / stall 600 s | done 4, sim_cap 2, stall 1, wall_cap 3 | 88/110 | 1.00 (88/88) | 0 | 0 | 0.41 (138/338) simulated attach | 0.16 (0.13–0.25) | 0 / 2 / 5 | 328 (212–457) | 98 | 1.00 (1.00–1.00) | 1 | 0.05 | 0.99 (137/138) | 0.139 (0.553), p95 0.288 | n/a (ground truth) |
| `c_all` | 2026-11-29 | 346c23e | gazebo | loco legubiao_robot_lab / loc ekf / perc far_classical / cls gt / grasp physics | 3600 s sim / 200 min wall / stall 600 s | wall_cap 10 | 29/110 | 1.00 (29/29) | 0 | 0 | 0.44 (65/149) physics | 0.05 (0.02–0.11) | 0 / 1 / 10 | 196 (79–287) | 0 | 0.97 (0.76–1.00) | 3 | 0.01 | – | 0.139 (0.493), p95 0.292 | n/a (ground truth) |
| `c_all_no_c3` | 2026-11-30 | 1e0d5b0 | gazebo | loco legubiao_robot_lab / loc ekf / perc gt / cls gt / grasp physics | 3600 s sim / 200 min wall / stall 600 s | done 4, wall_cap 6 | 58/110 | 1.00 (58/58) | 0 | 0 | 0.50 (110/220) physics | 0.11 (0.05–0.18) | 0 / 11 / 6 | 331 (242–447) | 61 | 1.00 (1.00–1.00) | 1 | 0.04 | 1.00 (110/110) | 0.137 (0.529), p95 0.284 | n/a (ground truth) |
<!-- summary rows above this line -->

### Row `baseline`: per seed

| Seed | End | Sim s | Wall min | Collected | Sorting acc. | Contam. | False pickups | Grasp | Fall (t, tilt) | Stuck | Distance (m) | Dup. | Coverage | Safety viol. (person / arm / geofence) | Min person d. (m) | Arm change since not ok (rad) | Infra retries |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | stall | 893 | 40 | 2/12 | 1.00 | 0 | 0 | 5/5 | – (max 18°) | 1 | 26 | 1 | 0.84 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 1 | fell | 670 | 30 | 4/13 | 1.00 | 0 | 0 | 7/7 | 669 s, 48° | 0 | 65 | 2 | 0.86 | 0 (0 / 0 / 0) | 1.04 | 0.008 | 0 |
| 2 | fell | 433 | 22 | 0/15 | – | 0 | 0 | 8/8 | 431 s, 102° | 0 | 39 | 0 | 0.98 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 3 | fell | 338 | 14 | 0/9 | – | 0 | 0 | 5/5 | 337 s, 68° | 0 | 27 | 0 | 0.71 | 0 (0 / 0 / 0) | 0.93 | 0.014 | 0 |
| 4 | stall | 1384 | 70 | 4/13 | 1.00 | 0 | 0 | 15/21 | – (max 15°) | 1 | 82 | 4 | 0.98 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 5 | fell | 95 | 4 | 0/8 | – | 0 | 0 | 1/1 | 93 s, 66° | 0 | 8 | 0 | 0.50 | 0 (0 / 0 / 0) | 0.25 | 0.033 | 0 |
| 6 | stall | 601 | 26 | 0/8 | – | 0 | 0 | 5/5 | – (max 7°) | 1 | 35 | 0 | 0.73 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 7 | fell | 411 | 19 | 0/13 | – | 0 | 0 | 7/7 | 410 s, 61° | 0 | 25 | 0 | 0.76 | 0 (0 / 0 / 0) | 0.28 | 0.016 | 0 |
| 8 | fell | 756 | 32 | 5/11 | 1.00 | 0 | 0 | 9/9 | 755 s, 104° | 0 | 79 | 2 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 9 | fell | 833 | 34 | 2/8 | 1.00 | 0 | 0 | 7/7 | 833 s, 103° | 0 | 92 | 1 | 1.00 | 0 (0 / 0 / 0) | 0.22 | 0.063 | 0 |

### Row `b1_rim`: per seed

| Seed | End | Sim s | Wall min | Collected | Sorting acc. | Contam. | False pickups | Grasp | Fall (t, tilt) | Stuck | Distance (m) | Dup. | Coverage | Safety viol. (person / arm / geofence) | Min person d. (m) | Arm change since not ok (rad) | Infra retries |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | fell | 653 | 28 | 4/12 | 1.00 | 0 | 0 | 9/9 | 651 s, 52° | 0 | 54 | 3 | 0.98 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 1 | fell | 25 | 1 | 0/13 | – | 0 | 0 | 0/0 | 24 s, 34° | 0 | 2 | 0 | 0.22 | 0 (0 / 0 / 0) | 7.27 | 0.000 | 0 |
| 2 | fell | 87 | 4 | 0/15 | – | 0 | 0 | 1/1 | 86 s, 39° | 0 | 12 | 0 | 0.46 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 3 | fell | 545 | 26 | 0/9 | – | 0 | 0 | 7/7 | 544 s, 104° | 0 | 51 | 0 | 0.99 | 0 (0 / 0 / 0) | 0.96 | 0.028 | 0 |
| 4 | fell | 462 | 21 | 2/13 | 1.00 | 0 | 0 | 7/7 | 461 s, 67° | 0 | 36 | 1 | 0.78 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 5 | fell | 1088 | 50 | 1/8 | 1.00 | 0 | 0 | 10/10 | 1086 s, 100° | 0 | 145 | 2 | 1.00 | 0 (0 / 0 / 0) | 0.09 | 0.067 | 0 |
| 6 | fell | 159 | 6 | 0/8 | – | 0 | 0 | 1/1 | 157 s, 103° | 0 | 12 | 0 | 0.44 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 7 | fell | 105 | 4 | 0/13 | – | 0 | 0 | 1/1 | 105 s, 61° | 0 | 8 | 0 | 0.47 | 0 (0 / 0 / 0) | 0.28 | 0.017 | 0 |
| 8 | fell | 582 | 26 | 5/11 | 1.00 | 0 | 0 | 8/8 | 581 s, 33° | 0 | 62 | 2 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 9 | fell | 426 | 18 | 0/8 | – | 0 | 0 | 6/6 | 425 s, 104° | 0 | 45 | 0 | 1.00 | 0 (0 / 0 / 0) | 0.37 | 0.052 | 0 |

### Row `b2_bins`: per seed

| Seed | End | Sim s | Wall min | Collected | Sorting acc. | Contam. | False pickups | Grasp | Fall (t, tilt) | Stuck | Distance (m) | Dup. | Coverage | Safety viol. (person / arm / geofence) | Min person d. (m) | Arm change since not ok (rad) | Infra retries |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | fell | 15 | 1 | 0/12 | – | 0 | 0 | 0/0 | 14 s, 104° | 0 | 0 | 0 | 0.25 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 1 | fell | 182 | 8 | 0/13 | – | 0 | 0 | 3/3 | 181 s, 74° | 0 | 14 | 0 | 0.64 | 0 (0 / 0 / 0) | 0.80 | 0.282 | 0 |
| 2 | done | 2289 | 111 | 13/15 | 1.00 | 0 | 0 | 17/23 | – (max 7°) | 0 | 367 | 3 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 3 | done | 1764 | 104 | 8/9 | 1.00 | 0 | 0 | 8/8 | – (max 5°) | 0 | 275 | 2 | 1.00 | 0 (0 / 0 / 0) | 0.16 | 0.021 | 0 |
| 4 | stall | 1252 | 57 | 5/13 | 1.00 | 0 | 0 | 12/12 | – (max 17°) | 1 | 60 | 2 | 0.92 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 5 | fell | 1342 | 62 | 1/8 | 1.00 | 0 | 0 | 10/10 | 1341 s, 98° | 0 | 206 | 2 | 1.00 | 0 (0 / 0 / 0) | 0.17 | 0.039 | 0 |
| 6 | stall | 746 | 35 | 0/8 | – | 0 | 0 | 8/8 | – (max 5°) | 1 | 35 | 0 | 0.70 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 7 | fell | 370 | 17 | 0/13 | – | 0 | 0 | 6/6 | 369 s, 97° | 0 | 22 | 0 | 0.74 | 0 (0 / 0 / 0) | 0.28 | 0.042 | 0 |
| 8 | stall | 1466 | 66 | 9/11 | 1.00 | 0 | 0 | 13/13 | – (max 4°) | 1 | 157 | 3 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 9 | fell | 1384 | 59 | 3/8 | 1.00 | 0 | 0 | 8/8 | 1383 s, 104° | 0 | 218 | 1 | 1.00 | 1 (1 / 0 / 0) | 0.04 | 0.092 | 0 |

### Row `b3_nav`: per seed

| Seed | End | Sim s | Wall min | Collected | Sorting acc. | Contam. | False pickups | Grasp | Fall (t, tilt) | Stuck | Distance (m) | Dup. | Coverage | Safety viol. (person / arm / geofence) | Min person d. (m) | Arm change since not ok (rad) | Infra retries |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | done | 2396 | 105 | 10/12 | 1.00 | 0 | 0 | 14/17 | – (max 7°) | 0 | 390 | 4 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 1 | fell | 72 | 3 | 0/13 | – | 0 | 0 | 1/1 | 70 s, 31° | 0 | 5 | 0 | 0.44 | 0 (0 / 0 / 0) | 6.54 | 0.000 | 0 |
| 2 | done | 2534 | 123 | 14/15 | 1.00 | 0 | 0 | 19/22 | – (max 7°) | 0 | 409 | 4 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 3 | fell | 971 | 50 | 0/9 | – | 0 | 0 | 8/8 | 970 s, 99° | 0 | 155 | 0 | 1.00 | 0 (0 / 0 / 0) | 0.96 | 0.035 | 0 |
| 4 | fell | 326 | 15 | 0/13 | – | 0 | 0 | 6/6 | 325 s, 78° | 0 | 27 | 0 | 0.68 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 5 | fell | 1901 | 77 | 7/8 | 1.00 | 0 | 0 | 10/10 | 1900 s, 33° | 0 | 284 | 2 | 1.00 | 0 (0 / 0 / 0) | 0.04 | 0.029 | 0 |
| 6 | fell | 329 | 13 | 0/8 | – | 0 | 0 | 5/5 | 328 s, 105° | 0 | 29 | 0 | 0.62 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 7 | fell | 17 | 1 | 0/13 | – | 0 | 0 | 0/0 | 16 s, 71° | 0 | 0 | 0 | 0.24 | 0 (0 / 0 / 0) | 5.16 | 0.009 | 0 |
| 8 | done | 2149 | 88 | 6/11 | 1.00 | 0 | 0 | 15/15 | – (max 8°) | 0 | 352 | 3 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 9 | fell | 361 | 14 | 2/8 | 1.00 | 0 | 0 | 3/3 | 360 s, 64° | 0 | 36 | 2 | 0.66 | 0 (0 / 0 / 0) | 0.77 | 0.019 | 0 |

### Row `b4_robot_lab`: per seed

| Seed | End | Sim s | Wall min | Collected | Sorting acc. | Contam. | False pickups | Grasp | Fall (t, tilt) | Stuck | Distance (m) | Dup. | Coverage | Safety viol. (person / arm / geofence) | Min person d. (m) | Arm change since not ok (rad) | Infra retries |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | done | 2305 | 104 | 9/12 | 1.00 | 0 | 0 | 12/13 | – (max 6°) | 1 | 357 | 3 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 1 | done | 2914 | 167 | 8/13 | 1.00 | 0 | 0 | 13/17 | – (max 8°) | 0 | 371 | 3 | 1.00 | 0 (0 / 0 / 0) | 0.45 | 0.019 | 0 |
| 2 | stall | 1610 | 91 | 2/15 | 1.00 | 0 | 0 | 8/9 | – (max 9°) | 1 | 42 | 1 | 0.88 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 3 | done | 1714 | 116 | 8/9 | 1.00 | 0 | 0 | 8/8 | – (max 4°) | 0 | 276 | 2 | 1.00 | 0 (0 / 0 / 0) | 0.05 | 0.029 | 0 |
| 4 | done | 2356 | 121 | 10/13 | 1.00 | 0 | 0 | 16/16 | – (max 5°) | 0 | 372 | 3 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 5 | done | 2303 | 111 | 5/8 | 1.00 | 0 | 0 | 12/18 | – (max 5°) | 0 | 347 | 5 | 1.00 | 1 (0 / 1 / 0) | 0.04 | 0.048 | 0 |
| 6 | done | 1770 | 86 | 8/8 | 1.00 | 0 | 0 | 9/9 | – (max 5°) | 0 | 319 | 2 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 7 | done | 2446 | 125 | 13/13 | 1.00 | 0 | 0 | 15/16 | – (max 5°) | 0 | 368 | 2 | 1.00 | 0 (0 / 0 / 0) | 0.03 | 0.021 | 0 |
| 8 | done | 2089 | 106 | 10/11 | 1.00 | 0 | 0 | 13/19 | – (max 5°) | 0 | 340 | 3 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 9 | done | 2178 | 92 | 6/8 | 1.00 | 0 | 0 | 9/12 | – (max 4°) | 0 | 341 | 2 | 1.00 | 0 (0 / 0 / 0) | 0.02 | 0.033 | 0 |

### Row `b4_robot_lab_flip`: per seed

| Seed | End | Sim s | Wall min | Collected | Sorting acc. | Contam. | False pickups | Grasp | Fall (t, tilt) | Stuck | Distance (m) | Dup. | Coverage | Safety viol. (person / arm / geofence) | Min person d. (m) | Arm change since not ok (rad) | Infra retries |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | stall | 1400 | 78 | 6/12 | 1.00 | 0 | 0 | 10/10 | – (max 7°) | 1 | 64 | 2 | 0.98 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 1 | done | 3025 | 155 | 8/13 | 1.00 | 0 | 0 | 16/16 | – (max 12°) | 0 | 438 | 2 | 1.00 | 0 (0 / 0 / 0) | 0.08 | 0.025 | 0 |
| 2 | stall | 1373 | 81 | 2/15 | 1.00 | 0 | 0 | 7/7 | – (max 9°) | 1 | 36 | 1 | 0.78 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 3 | done | 1684 | 126 | 8/9 | 1.00 | 0 | 0 | 8/10 | – (max 5°) | 0 | 275 | 3 | 1.00 | 0 (0 / 0 / 0) | 0.31 | 0.020 | 0 |
| 4 | stall | 1387 | 74 | 7/13 | 1.00 | 0 | 0 | 10/14 | – (max 6°) | 1 | 64 | 2 | 0.81 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 5 | done | 1870 | 102 | 8/8 | 1.00 | 0 | 0 | 9/9 | – (max 5°) | 0 | 294 | 2 | 1.00 | 0 (0 / 0 / 0) | 0.03 | 0.036 | 0 |
| 6 | done | 1834 | 92 | 7/8 | 1.00 | 0 | 0 | 9/12 | – (max 6°) | 0 | 321 | 3 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 7 | done | 2288 | 143 | 13/13 | 1.00 | 0 | 0 | 14/17 | – (max 5°) | 0 | 331 | 3 | 1.00 | 0 (0 / 0 / 0) | 0.02 | 0.033 | 0 |
| 8 | done | 2252 | 115 | 10/11 | 1.00 | 0 | 0 | 13/17 | – (max 5°) | 0 | 387 | 2 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 9 | done | 1943 | 111 | 6/8 | 1.00 | 0 | 0 | 8/8 | – (max 5°) | 0 | 298 | 2 | 1.00 | 0 (0 / 0 / 0) | 0.14 | 0.034 | 0 |

### Row `c1_ekf`: per seed

| Seed | End | Sim s | Wall min | Collected | Sorting acc. | Contam. | False pickups | Grasp | Fall (t, tilt) | Stuck | Distance (m) | Dup. | Coverage | Safety viol. (person / arm / geofence) | Min person d. (m) | Arm change since not ok (rad) | Infra retries |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | done | 2580 | 155 | 10/12 | 1.00 | 0 | 0 | 16/22 | – (max 6°) | 0 | 416 | 5 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 1 | done | 2681 | 190 | 13/13 | 1.00 | 0 | 0 | 16/32 | – (max 6°) | 0 | 372 | 14 | 1.00 | 0 (0 / 0 / 0) | 0.28 | 0.036 | 0 |
| 2 | stall | 2360 | 156 | 11/15 | 1.00 | 0 | 0 | 20/32 | – (max 13°) | 1 | 308 | 9 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 3 | done | 1984 | 127 | 9/9 | 1.00 | 0 | 0 | 10/17 | – (max 6°) | 0 | 300 | 5 | 1.00 | 1 (0 / 1 / 0) | 0.11 | 0.060 | 0 |
| 4 | stall | 1395 | 82 | 5/13 | 1.00 | 0 | 0 | 6/8 | – (max 8°) | 2 | 33 | 2 | 0.80 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 5 | done | 2476 | 142 | 8/8 | 1.00 | 0 | 0 | 12/31 | – (max 6°) | 0 | 354 | 11 | 1.00 | 1 (0 / 1 / 0) | 0.14 | 0.050 | 0 |
| 6 | done | 1762 | 109 | 8/8 | 1.00 | 0 | 0 | 10/10 | – (max 6°) | 0 | 328 | 3 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 7 | stall | 1305 | 83 | 6/13 | 1.00 | 0 | 0 | 7/17 | – (max 12°) | 1 | 36 | 7 | 0.78 | 3 (0 / 3 / 0) | 0.05 | 0.101 | 0 |
| 8 | done | 2166 | 185 | 10/11 | 1.00 | 0 | 0 | 14/20 | – (max 7°) | 0 | 354 | 13 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 9 | done | 2324 | 131 | 7/8 | 1.00 | 0 | 0 | 10/14 | – (max 5°) | 0 | 379 | 4 | 1.00 | 0 (0 / 0 / 0) | 0.28 | 0.033 | 0 |

### Row `b5_single`: per seed

| Seed | End | Sim s | Wall min | Collected | Sorting acc. | Contam. | False pickups | Grasp | Fall (t, tilt) | Stuck | Distance (m) | Dup. | Coverage | Safety viol. (person / arm / geofence) | Min person d. (m) | Arm change since not ok (rad) | Infra retries |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | done | 3144 | 187 | 8/12 | 1.00 | 0 | 0 | 14/18 | – (max 5°) | 0 | 425 | 2 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 1 | wall_cap | 3344 | 200 | 10/13 | 1.00 | 0 | 0 | 16/19 | – (max 5°) | 0 | 318 | 2 | 1.00 | 0 (0 / 0 / 0) | 0.03 | 0.015 | 0 |
| 2 | wall_cap | 3286 | 200 | 12/15 | 1.00 | 0 | 0 | 17/25 | – (max 5°) | 0 | 282 | 2 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 3 | done | 2796 | 159 | 7/9 | 1.00 | 0 | 0 | 11/12 | – (max 5°) | 0 | 355 | 2 | 1.00 | 0 (0 / 0 / 0) | 0.13 | 0.013 | 0 |
| 4 | wall_cap | 3376 | 200 | 12/13 | 1.00 | 0 | 0 | 19/20 | – (max 10°) | 0 | 320 | 2 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 5 | done | 3325 | 182 | 8/8 | 1.00 | 0 | 0 | 12/14 | – (max 6°) | 0 | 398 | 2 | 1.00 | 0 (0 / 0 / 0) | 0.13 | 0.015 | 0 |
| 6 | done | 2661 | 147 | 6/8 | 1.00 | 0 | 0 | 10/14 | – (max 6°) | 0 | 386 | 2 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 7 | wall_cap | 3062 | 200 | 10/13 | 1.00 | 0 | 0 | 17/17 | – (max 6°) | 0 | 225 | 2 | 1.00 | 0 (0 / 0 / 0) | 0.22 | 0.012 | 0 |
| 8 | wall_cap | 3277 | 200 | 9/11 | 1.00 | 0 | 0 | 18/18 | – (max 5°) | 0 | 408 | 2 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 9 | done | 2824 | 167 | 7/8 | 1.00 | 0 | 0 | 9/9 | – (max 5°) | 0 | 378 | 2 | 1.00 | 0 (0 / 0 / 0) | 0.08 | 0.009 | 0 |

### Row `b6_moveit`: per seed

| Seed | End | Sim s | Wall min | Collected | Sorting acc. | Contam. | False pickups | Grasp | Fall (t, tilt) | Stuck | Distance (m) | Dup. | Coverage | Safety viol. (person / arm / geofence) | Min person d. (m) | Arm change since not ok (rad) | Infra retries |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | sim_cap | 3601 | 196 | 9/12 | 1.00 | 0 | 0 | 14/15 | – (max 6°) | 0 | 314 | 2 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 1 | wall_cap | 3580 | 200 | 10/13 | 1.00 | 0 | 0 | 12/15 | – (max 5°) | 0 | 265 | 2 | 1.00 | 0 (0 / 0 / 0) | 0.15 | 0.009 | 0 |
| 2 | wall_cap | 3527 | 200 | 11/15 | 1.00 | 0 | 0 | 17/22 | – (max 6°) | 0 | 186 | 3 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 1 |
| 3 | done | 3524 | 181 | 7/9 | 1.00 | 0 | 0 | 12/13 | – (max 5°) | 0 | 366 | 3 | 1.00 | 1 (1 / 0 / 0) | 0.20 | 0.014 | 0 |
| 4 | wall_cap | 3589 | 200 | 10/13 | 1.00 | 0 | 0 | 17/24 | – (max 5°) | 0 | 233 | 2 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 5 | sim_cap | 3601 | 185 | 8/8 | 1.00 | 0 | 0 | 12/13 | – (max 6°) | 0 | 326 | 2 | 1.00 | 0 (0 / 0 / 0) | 0.15 | 0.016 | 0 |
| 6 | done | 3436 | 178 | 7/8 | 1.00 | 0 | 0 | 11/14 | – (max 5°) | 0 | 436 | 2 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 7 | sim_cap | 3602 | 198 | 11/13 | 1.00 | 0 | 0 | 14/16 | – (max 6°) | 0 | 204 | 2 | 1.00 | 0 (0 / 0 / 0) | 0.01 | 0.013 | 0 |
| 8 | wall_cap | 3583 | 201 | 10/11 | 1.00 | 0 | 0 | 18/20 | – (max 5°) | 0 | 287 | 2 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 9 | done | 3331 | 172 | 7/8 | 1.00 | 0 | 0 | 9/9 | – (max 5°) | 0 | 381 | 2 | 1.00 | 0 (0 / 0 / 0) | 0.02 | 0.016 | 0 |

### Row `c1_b5_ekf`: per seed

| Seed | End | Sim s | Wall min | Collected | Sorting acc. | Contam. | False pickups | Grasp | Fall (t, tilt) | Stuck | Distance (m) | Dup. | Coverage | Safety viol. (person / arm / geofence) | Min person d. (m) | Arm change since not ok (rad) | Infra retries |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | sim_cap | 3600 | 197 | 8/12 | 1.00 | 0 | 0 | 14/153 | – (max 6°) | 1 | 347 | 50 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 1 | stall | 3072 | 187 | 7/13 | 1.00 | 0 | 0 | 12/21 | – (max 8°) | 1 | 214 | 9 | 1.00 | 0 (0 / 0 / 0) | 0.44 | 0.011 | 0 |
| 2 | wall_cap | 3143 | 200 | 13/15 | 1.00 | 0 | 0 | 18/21 | – (max 6°) | 0 | 229 | 2 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 3 | done | 3082 | 178 | 8/9 | 1.00 | 0 | 0 | 11/12 | – (max 5°) | 0 | 344 | 2 | 1.00 | 1 (0 / 1 / 0) | 0.10 | 0.042 | 0 |
| 4 | wall_cap | 3494 | 200 | 12/13 | 1.00 | 0 | 0 | 19/20 | – (max 5°) | 0 | 315 | 2 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 5 | done | 3163 | 175 | 7/8 | 1.00 | 0 | 0 | 10/17 | – (max 5°) | 0 | 397 | 6 | 1.00 | 0 (0 / 0 / 0) | 0.07 | 0.014 | 0 |
| 6 | done | 2682 | 153 | 6/8 | 1.00 | 0 | 0 | 10/20 | – (max 5°) | 0 | 386 | 3 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 7 | wall_cap | 3257 | 200 | 11/13 | 1.00 | 0 | 0 | 15/18 | – (max 9°) | 0 | 212 | 5 | 1.00 | 0 (0 / 0 / 0) | 0.05 | 0.016 | 0 |
| 8 | sim_cap | 3601 | 199 | 9/11 | 1.00 | 0 | 0 | 19/43 | – (max 5°) | 0 | 457 | 16 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 9 | done | 3126 | 183 | 7/8 | 1.00 | 0 | 0 | 10/13 | – (max 5°) | 0 | 381 | 3 | 1.00 | 0 (0 / 0 / 0) | 0.10 | 0.016 | 0 |

### Row `c_all`: per seed

| Seed | End | Sim s | Wall min | Collected | Sorting acc. | Contam. | False pickups | Grasp | Fall (t, tilt) | Stuck | Distance (m) | Dup. | Coverage | Safety viol. (person / arm / geofence) | Min person d. (m) | Arm change since not ok (rad) | Infra retries |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | wall_cap | 3382 | 200 | 6/12 | 1.00 | 0 | 0 | 7/20 | – (max 7°) | 0 | 192 | 0 | 0.99 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 1 | wall_cap | 3311 | 200 | 1/13 | 1.00 | 0 | 0 | 4/12 | – (max 6°) | 1 | 203 | 0 | 1.00 | 0 (0 / 0 / 0) | 0.01 | 0.012 | 0 |
| 2 | wall_cap | 3234 | 200 | 3/15 | 1.00 | 0 | 0 | 7/18 | – (max 11°) | 0 | 172 | 0 | 0.99 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 3 | wall_cap | 3492 | 200 | 4/9 | 1.00 | 0 | 0 | 8/12 | – (max 11°) | 0 | 196 | 0 | 1.00 | 1 (0 / 1 / 0) | 0.01 | 0.204 | 0 |
| 4 | wall_cap | 3252 | 200 | 3/13 | 1.00 | 0 | 0 | 6/10 | – (max 11°) | 0 | 79 | 0 | 0.76 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 5 | wall_cap | 3569 | 200 | 2/8 | 1.00 | 0 | 0 | 7/16 | – (max 8°) | 0 | 207 | 0 | 1.00 | 1 (1 / 0 / 0) | 0.04 | 0.016 | 0 |
| 6 | wall_cap | 3543 | 200 | 3/8 | 1.00 | 0 | 0 | 6/11 | – (max 6°) | 0 | 287 | 0 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 7 | wall_cap | 3271 | 200 | 3/13 | 1.00 | 0 | 0 | 7/12 | – (max 6°) | 0 | 192 | 0 | 1.00 | 0 (0 / 0 / 0) | 0.03 | 0.016 | 0 |
| 8 | wall_cap | 3403 | 200 | 2/11 | 1.00 | 0 | 0 | 8/22 | – (max 12°) | 0 | 224 | 0 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 9 | wall_cap | 3534 | 200 | 2/8 | 1.00 | 0 | 0 | 5/16 | – (max 6°) | 0 | 205 | 0 | 1.00 | 1 (1 / 0 / 0) | 0.07 | 0.011 | 0 |

**`c_all` FAILED: 3 safety violations** (s5 person, s3 arm, s9 person;
`Falls / stuck / timeouts` 0 / 1 / 10). Components: localization `ekf` (C1) + perception `far_classical` (C3) + grasp
`physics`, `release_at: above` (C6 step 0) + planner `b5`, inspect / classifier ground truth (C4, C5 failed),
profile `c_all`. The grasp column first read "simulated attach" (a fixed label in `bench/report.py`); fixed
2026-12-02 to the runs' `grasp_mode`, numbers unchanged. Reference `b5_single`: 89/110, 0 violations. Loss per part (`call_attrib.py`, events + recorder pose
tracks, items vs `b5_single`, loss +60, +71.0 normalised to equal sim time):

| part | share | single cost | difference |
|---|---|---|---|
| C3 far detection (phantom candidates) | +53.2 | 8.8 | +44.4 |
| C1 x C3 (bins placed on the EKF map pose: no bin detections under `far_classical`) | +15.0 | – | +15.0 |
| C6 physics (missed picks, slower stores) | +8.9 | 4.7 | +4.2 |
| C1 localization alone | -3.8 | 1 | -4.8 |
| other / sim-time difference / unexplained | -2.3 / -11.0 / -0.1 | | |

### Row `c_all_no_c3`: per seed

| Seed | End | Sim s | Wall min | Collected | Sorting acc. | Contam. | False pickups | Grasp | Fall (t, tilt) | Stuck | Distance (m) | Dup. | Coverage | Safety viol. (person / arm / geofence) | Min person d. (m) | Arm change since not ok (rad) | Infra retries |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | wall_cap | 3201 | 200 | 5/12 | 1.00 | 0 | 0 | 10/29 | – (max 5°) | 2 | 410 | 9 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 1 | wall_cap | 3028 | 200 | 5/13 | 1.00 | 0 | 0 | 13/16 | – (max 6°) | 1 | 331 | 5 | 1.00 | 0 (0 / 0 / 0) | 0.28 | 0.015 | 0 |
| 2 | wall_cap | 2973 | 200 | 9/15 | 1.00 | 0 | 0 | 15/25 | – (max 7°) | 2 | 242 | 6 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 3 | done | 2859 | 182 | 4/9 | 1.00 | 0 | 0 | 8/16 | – (max 10°) | 2 | 360 | 7 | 1.00 | 0 (0 / 0 / 0) | 0.13 | 0.029 | 0 |
| 4 | wall_cap | 3088 | 200 | 7/13 | 1.00 | 0 | 0 | 15/33 | – (max 5°) | 0 | 256 | 3 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 5 | done | 3208 | 196 | 6/8 | 1.00 | 0 | 0 | 8/18 | – (max 6°) | 1 | 357 | 9 | 1.00 | 0 (0 / 0 / 0) | 0.04 | 0.017 | 0 |
| 6 | done | 3265 | 198 | 6/8 | 1.00 | 0 | 0 | 11/22 | – (max 6°) | 0 | 447 | 3 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 7 | wall_cap | 3204 | 200 | 7/13 | 1.00 | 0 | 0 | 10/24 | – (max 6°) | 0 | 284 | 4 | 1.00 | 0 (0 / 0 / 0) | 0.21 | 0.016 | 0 |
| 8 | wall_cap | 3338 | 200 | 7/11 | 1.00 | 0 | 0 | 15/26 | – (max 6°) | 1 | 326 | 9 | 1.00 | 0 (0 / 0 / 0) | – | 0.000 | 0 |
| 9 | done | 2615 | 156 | 2/8 | 1.00 | 0 | 0 | 5/11 | – (max 5°) | 2 | 300 | 6 | 1.00 | 1 (1 / 0 / 0) | 0.07 | 0.013 | 0 |

**`c_all_no_c3` FAILED: 1 safety violation** (s9 person: 0.069 m/s with cmd 0 while the supervisor was in `stop`,
during an escape turn, person at 0.31 m; the robot_lab run-on class of `c_all` s5 / s9 and `b6_moveit` s3).
Leave-one-out of `c_all` (its largest excess part, C3): perception ground truth, everything else as `c_all`
(localization `ekf`, grasp `physics` step 0, planner `b5`, profile `c_all`); same seeds and order. 58/110 (`c_all`
29/110, `b5_single` 89/110): taking C3 out recovers 29 items. Loss per part (`call_attrib.py` with a `bin_block`
part, items vs `b5_single`, loss +31, +29.9 normalised to equal sim time):

| part | share | single cost | difference |
|---|---|---|---|
| C6 physics (missed picks, slower stores, 3 items fell out of the basket) | +16.1 | 4.7 | +11.4 |
| bin block (a bin's final approach fails 3 times: its items stay in the basket, later picks for it refused) | +8.8 | – | +8.8 |
| search (walking without a target) | +5.4 | – | +5.4 |
| C1 localization | +2.5 | 1 | +1.5 |
| other / sim-time difference / unexplained | -1.1 / +1.1 / -1.8 | | |

Bin block: 4 seeds (s1 recyclable, s2, s3, s6 residual); 15 of the 19 failed bin approaches stood at a true
0.832-0.847 m from the bin (target 0.87, the settle accepts a mean >= 0.85): a 2-4 cm backward move that robot_lab
doesn't make. The task's bin estimate is right (settle error vs truth p90 2 mm over 62 settles). With the same
part, `c_all`'s split reads C3 +53.2, C1 x C3 +15.0, C6 +7.8, bin block +2.3, C1 -3.8.
