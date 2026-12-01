# sim/isaac: the beach scenes in USD (D0a)

`load_scene.py` builds one OpenUSD stage per seed of `bench/scenes.yaml`: the same scene as the
Gazebo world (`sim/gazebo/load_scene.py`), with no robot and no person. It's plain OpenUSD
(UsdGeom, UsdPreviewSurface, UsdLux, UsdPhysics), so it builds and is tested on any machine with
`usd-core`. Only `render_check.py` and `tools/gpu_session.sh` need Isaac Sim (`# REQUIRES_GPU`).

| File | What |
|---|---|
| `load_scene.py` | `python sim/isaac/load_scene.py --seed N [--out PATH]` → `scenes/generated/scene_N.usda` (git-ignored) |
| `render.yaml` | light intensities, camera views, build limits, render-check thresholds |
| `render_checks.py` | pure helpers for the render check (images, trash motion, Kit log scan, verdict) |
| `render_check.py` | GPU: captures every scene camera, 2 s physics rest check → `checks.json`, `timing.json` |
| `tools/gpu_session.sh` | GPU: the whole session, restartable, ends in a tarball |
| `tests/` | `pytest sim/isaac -q` (Mac / laptop, no GPU) |

## Set up (Mac or laptop, no ROS)

```bash
uv venv --python 3.12 ~/venvs/beach_isaac
source ~/venvs/beach_isaac/bin/activate
uv pip install -r sim/isaac/requirements-mac.txt
pytest sim/isaac -q
for s in 0 1 2 3 4 5 6 7 8 9 101; do python sim/isaac/load_scene.py --seed $s; done
```

## Stage layout

```
/World                      defaultPrim; metersPerUnit 1, kilogramsPerUnit 1, upAxis Z; map frame
  PhysicsScene              gravity -z 9.81, default solver
  Looks/                    UsdPreviewSurface materials (textures relative to the .usda)
  PhysicsMaterials/         dry_sand, wet_sand (friction from scenes.yaml)
  Environment/terrain       mesh from terrain.height_grid, exact triangle collider, dry sand
  Environment/wet_zone      box collider (wet sand) + textured visual
  Environment/water         visual only
  Bins/ Landmarks/ Distractors/   static colliders (primitives, purpose guide)
  Trash/                    rigid bodies, MassAPI, primitive colliders
  Lights/sun, Lights/sky    DistantLight + DomeLight
  Cameras/top, oblique, robot_eye
```

Every object prim has `customData` `beach:class` and `beach:class_id` (from `objects.yaml`).

## GPU session (vast.ai), see `notes/briefs/D0_prep.md` §6–§8

Never rent without the user's go-ahead. Before session 1 (the user): cap and billing alert set,
credit topped up to the session budget **plus ~$1** (at a zero balance vast.ai stops the instance,
and with no card on file destroys it with its data), a row started in `budget.md`, NGC key ready.
On the Mac: `uv pip install vastai`, `vastai set api-key KEY`, and register the ssh key **before**
any create: `vastai create ssh-key "$(cat ~/.ssh/id_ed25519.pub)"`.

1. **Search** (fields from vast.ai's `search offers` reference). `-o 'dph'` sorts ascending.
   `driver_version` is a string field: **read the driver column** of each result rather than trusting `>=`.
   ```bash
   vastai search offers 'gpu_name=RTX_4090 num_gpus=1 gpu_ram>=20 cpu_ram>=32 disk_space>=100 reliability>0.98 inet_down>=500 verified=true rentable=true driver_version>=580.95.05' -o 'dph'
   vastai search offers 'gpu_name=L40S num_gpus=1 cpu_ram>=32 disk_space>=100 reliability>0.98 inet_down>=500 verified=true rentable=true driver_version>=580.95.05' -o 'dph'
   ```
   Pick the cheapest with the highest driver (595.58.03 is NVIDIA's listed driver for 6.2).
2. **Create** (the user approves this exact command first). Storage bills from creation, GPU from `running`.
   `--ssh` replaces the image's entrypoint, which Isaac doesn't need.
   ```bash
   vastai create instance OFFER_ID --image nvcr.io/nvidia/isaac-sim:6.2.0 --disk 100 --ssh --direct \
     --env '-e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e OMNI_KIT_ALLOW_ROOT=1 -e NVIDIA_DRIVER_CAPABILITIES=all -e NVIDIA_VISIBLE_DEVICES=all'
   vastai show instance INSTANCE_ID      # wait for running; exited / offline: destroy, next host
   vastai ssh-url INSTANCE_ID            # -> ssh://root@HOST:PORT
   ```
   `ACCEPT_EULA` / `PRIVACY_CONSENT`: only after the user has read and accepted NVIDIA's terms.
   Try without a registry login first. If the pull fails with an auth error, destroy and create
   again with the NGC key, kept out of shell history (`\$oauthtoken` is NGC's literal user name):
   ```bash
   read -s NGC_API_KEY
   vastai create instance OFFER_ID ...same as above... --login "-u \$oauthtoken -p $NGC_API_KEY nvcr.io"
   ```
   If ssh never comes up on the Isaac image, it's not the host: stop and ask, don't try a second host.
3. **Upload** the branch's `sim/` with the generated scenes (Mac, repo root). `/workspace` is
   only a folder name, so create it:
   ```bash
   ssh -p PORT root@HOST 'mkdir -p /workspace/beach'
   rsync -az -e "ssh -p PORT" --exclude '__pycache__' --exclude 'generated/scene_*/' sim root@HOST:/workspace/beach/
   ```
4. **Run** inside the instance, under `tmux` so a dropped ssh doesn't stop it:
   ```bash
   cd /workspace/beach && bash sim/isaac/tools/gpu_session.sh /workspace/d0_s1 0          # session 1
   cd /workspace/beach && bash sim/isaac/tools/gpu_session.sh /workspace/d0_s2 0 1 2 3 4 5 6 7 8 9 101   # session 2
   ```
   **Download after each step that writes files** (not only at the end), from the Mac:
   `rsync -az -e "ssh -p PORT" root@HOST:/workspace/d0_s1/ results/d0_prep/d0_s1/`.
   Session 2 compiles shaders again (the cache dies with session 1's instance).
5. **Download, then destroy** (not stop: a stopped instance still bills its disk):
   ```bash
   rsync -az -e "ssh -p PORT" root@HOST:/workspace/d0_s1.tar.gz root@HOST:/workspace/d0_s1/ results/d0_prep/
   vastai destroy instance INSTANCE_ID
   ```
   Then fill in `budget.md`.

## D0b / D0c results (2026-11-14)

Custom variant, one RTX 4090 instance, $0.93: walks on flat ground (0.179 m/s for 0.2, 0.314 rad/s for 0.3; Gazebo 0.216 / 0.290) and on seed 3 (0.156 / 0.316; Gazebo 0.210 / 0.302), no falls; 9/9 picks stored in the right compartment, max tilt 4°. Per-run results in `results/d0/final/`, videos in `results/d0/videos/`.

**Known issue: the pick video** (re-recorded in D1's first GPU session). In `results/d0/videos/d0_pick_bottle.mp4` the carried bottle isn't rendered moving with the gripper (it stays on the sand while the arm lifts). The physics run itself stored the item (its end state is on the compartment floor), but the held item is a kinematic body teleported with the tensor API while physics is stepped manually, and the renderer doesn't see those poses. Fix before re-recording: author the held item's pose in USD (or try `SimulationManager.step(..., update_fabric=True)`, or attach with a runtime fixed joint), render a few frames around the lift and look at them, then capture. Note also that the carry's "lifted" height in `result.json` reads back the pose the code wrote; only the end state is independent evidence.

## D0b / D0c: the robot walks and picks (one GPU instance)

Brief: `notes/briefs/D0.md`. The laptop's files (robot URDF + meshes, the robot_lab policy, the Gazebo
reference walks, the pick plans) are in `~/d0_from_laptop` (private repo branch `data`,
`notes/briefs/D0_laptop.md`); they never go into this repo (third-party meshes).

| File | What |
|---|---|
| `robot.yaml` | every D0b/D0c setting: import options, joints, stand, walk sequence, pick timing, pass thresholds |
| `walk.py` | the policy as Gazebo runs it: numpy network, StateRL.cpp's observation / action convention, the adapter's command shaping |
| `robot_model.py` | URDF facts: fixed transforms, basket compartments (= `grasping.arm`), drive gains |
| `pick.py` | the planner's pick + store steps as a timed schedule, and the per-case checks |
| `d0_runner.py` | the stand / walk / pick loops against any simulator (`io`), and the walk verdict |
| `check_robot_usd.py` | imported USD vs URDF; writes the joint drives (per-degree angular gains) |
| `compose.py` | test stage: a scene + the robot at `robot_start` + pick items + view cameras, 200 Hz physics |
| `import_robot.py`, `run_d0.py` | `# REQUIRES_GPU`: Isaac's URDF importer; the Isaac side of the loops |
| `tools/gpu_session_d0.sh` | `# REQUIRES_GPU`: the whole D0b/D0c session on one instance, restartable |

Mac: `uv pip install -r sim/isaac/requirements-mac.txt` (adds Pinocchio for the planner checks), then
`pytest sim/isaac -q` (the D0 tests skip without `~/d0_from_laptop` or `$BEACH_D0_LAPTOP_DIR`).

**Session** (one instance; same host, image and create command as above):
```bash
# from the Mac, repo root: the code (no git history, no private notes, no results) and the laptop files
ssh -p PORT root@HOST 'mkdir -p /workspace/beach'
rsync -az -e "ssh -p PORT" --exclude .git --exclude .git-private --exclude notes --exclude CLAUDE.md \
  --exclude results --exclude __pycache__ --exclude 'generated/' ./ root@HOST:/workspace/beach/
rsync -az -e "ssh -p PORT" --exclude 'c7/*/bag' --exclude gazebo_ref ~/d0_from_laptop root@HOST:/workspace/
# on the host, in tmux
cd /workspace/beach && BEACH_D0_LAPTOP_DIR=/workspace/d0_from_laptop bash sim/isaac/tools/gpu_session_d0.sh /workspace/d0
# from the Mac, after each step that writes files and before destroying
rsync -az -e "ssh -p PORT" root@HOST:/workspace/d0/ results/d0/
```
Steps: host checks → laptop files' md5s → URDF import → USD check + drives → compose 3 stages → walk on
flat ground (if it falls with the API's angular velocity, again with the finite-difference gyro) →
walk on seed 3 → 9 picks on flat ground → frame sequences (not judged) → summary + tarball.
Each step's verdict is the `ok` in its JSON; `summary.txt` lists them.

## D1: the pipeline in Isaac (`sim_bridge_isaac`)

Brief: `notes/briefs/D1.md`. Isaac runs the same ROS nodes as Gazebo; only `sim/isaac/` and
`packages/sim_bridge_isaac/` are new. How the pieces fit:

| Piece | Where | What |
|---|---|---|
| Isaac app | `isaac_app.py` (`# REQUIRES_GPU`) | the run stage, IMU, Isaac's in-process `ros2_control` (`Ros2ControlManager.setup`), then one physics step per loop + `BridgeLoop.step` |
| run stage | `d1_stage.py` | the seed's scene + the robot at the manifest spawn, zero-gain drives (= effort interfaces), the person stand-in |
| ROS side of the app | `bridge_loop.py`, `isaac_world.py` | `/clock` (every step), `/sim/clock_throttled`, `/sim/ground_truth/pose`, item poses, `/imu`, attach handling |
| controllers | `packages/sim_bridge_isaac/src/isaac_pd_chain.cpp` | chained joint PD with Gazebo's formula: legubiao's controller and the JTCs run unchanged on Isaac's effort interfaces (decisions 2026-11-23) |
| ROS nodes | `packages/sim_bridge_isaac/scripts/` | ground truth (Gazebo's code), attach server, GNSS |
| launch | `packages/sim_bridge_isaac/launch/isaac.launch.py` | app + nodes + Gazebo's spawner chain; `isaac_ros_env:=bundled\|system` |
| settings | `packages/sim_bridge_isaac/config/bridge.yaml` | rates, topics, physics rate, camera, controller mode |
| host | `tools/setup_ros_host.sh`, `tools/stop_sim.sh`, `tools/gpu_session_d1.sh` | Jazzy + workspace (restartable), stop by PID (`remaining: N`), session D1-1 |

**Mac tests:** `pytest sim/isaac -q`. **ROS-side tests** (Jazzy container, arm64; gtest of the chain, the chain
in a real controller manager on mock hardware, the bridge contract against a fake Isaac, the app on stub
Isaac, the launch file with the stub app):
```bash
docker build -t beach-jazzy-test sim/isaac/tools/jazzy_test
docker run --rm -v "$PWD":/src:ro -v ~/d0_from_laptop:/laptop:ro beach-jazzy-test bash /src/sim/isaac/tools/jazzy_test/run_all.sh
```

**Session D1-1** (one instance; host, image and create command as above):
```bash
# Mac, repo root: build the visual-check stage, then upload the code, the stage and the laptop files
python sim/isaac/visual_check.py build
ssh -p PORT root@HOST 'mkdir -p /workspace/beach/results/d1/visual_check'
rsync -az -e "ssh -p PORT" --exclude .git --exclude .git-private --exclude notes --exclude CLAUDE.md \
  --exclude results --exclude __pycache__ --exclude 'generated/' ./ root@HOST:/workspace/beach/
rsync -az -e "ssh -p PORT" results/d1/visual_check/visual_check.usda root@HOST:/workspace/beach/results/d1/visual_check/
rsync -az -e "ssh -p PORT" --exclude 'c7/*/bag' --exclude gazebo_ref ~/d0_from_laptop root@HOST:/workspace/
# host, in tmux
cd /workspace/beach && BEACH_D0_LAPTOP_DIR=/workspace/d0_from_laptop bash sim/isaac/tools/gpu_session_d1.sh /workspace/d1
# Mac: download the pick frames, look at them, then on the host record the video with the mode that works
scp -P PORT root@HOST:/workspace/d1/pick_frames.tgz results/d1/
#   PICK_SYNC=usd bash sim/isaac/tools/gpu_session_d1.sh /workspace/d1   # D1-1: usd works; fabric/both raise
# Mac, before destroying: everything (one tarball; D0 lesson: no rsync of thousands of PNGs)
scp -P PORT root@HOST:/workspace/d1.tgz results/d1/
```
Steps: host facts → laptop md5s → robot import + check → pick frames per render-sync mode (look!) →
[pick video] → trash visual check render + sheets → `setup_ros_host.sh` (timed) → NVIDIA's `ros2_control`
smoke test → controller check on dev scene 101 for both `isaac_ros_env` values (controller states, loaded
libraries) → tarball.

Slow apt (D1-1: archive.ubuntu.com 15-45 kB/s from the vast.ai host, 220 MB of debs): first measure,
then prefix the session command with `APT_MIRROR=http://mirrors.edge.kernel.org/ubuntu` (~470 kB/s there);
`setup_ros_host.sh` rewrites the deb822 `ubuntu.sources` and keeps a `.orig`.
```bash
f=ubuntu/pool/main/a/adwaita-icon-theme/adwaita-icon-theme_46.0-1_all.deb
for m in http://archive.ubuntu.com http://mirrors.edge.kernel.org; do curl -s -o /dev/null -m 20 -w "$m %{speed_download}\n" $m/$f; done
```

**The rest of D1 in one GPU session** (the user, 2026-11-23: all Mac work first; `notes/briefs/D1_questions.md` 13).
Mac first: `pytest sim/isaac` and both container suites pass (`run_all.sh` in `beach-jazzy-test` incl. the host
rehearsal; `run_full_rehearsal.sh` in `beach-jazzy-full`, built by `make_full_image.sh`). Upload as above (plus
the rebuilt `results/d1/visual_check/visual_check.usda`), then on the host, in tmux, one after the other:
```bash
cd /workspace/beach
# measure the Ubuntu mirror first (see above); set APT_MIRROR if archive.ubuntu.com is slow
SKIP=pick_frames,pick_video,controllers_system BEACH_D0_LAPTOP_DIR=/workspace/d0_from_laptop \
  bash sim/isaac/tools/gpu_session_d1.sh /workspace/d1        # setup, import, smoke, visual re-render, controllers (~25 min)
BEACH_D0_LAPTOP_DIR=/workspace/d0_from_laptop bash sim/isaac/tools/gpu_session_d1_2.sh /workspace/d1_2   # walks x3 + attach (~1 h)
bash sim/isaac/tools/gpu_session_d1_3.sh /workspace/d1_3       # full stack 101 + 3, parallel RTF 1-3 (~1.5-2 h)
```
Download `/workspace/d1.tgz`, `/workspace/d1_2.tgz`, `/workspace/d1_3.tgz`; look at the visual sheet; then the
user decides about the instance. Each script is restartable (markers); a failed step is debugged on the Mac, not
on the running instance, unless it takes minutes.

**D1 check session after 2026-11-25** (policy rate, IMU write-back, attach in both arm modes; `notes/logs/D1.md`
"2026-11-25"). Mac first as above. On a fresh host, in tmux:
```bash
cd /workspace/beach
# step A without what already passed (visual check) or isn't needed (pick frames / video, system ROS env)
SKIP=pick_frames,pick_video,visual,controllers_system bash sim/isaac/tools/gpu_session_d1.sh /workspace/d1    # ~20 min
bash sim/isaac/tools/gpu_session_d1_2.sh /workspace/d1_2   # walks c7_rate / row_rate / c7_rate_no_writeback (+ IMU check,
                                                           # gait) and attach chain / drive (~50 min)
PAR="1" bash sim/isaac/tools/gpu_session_d1_3.sh /workspace/d1_3   # full stack 101 + 3 (ground truth), 1-stack RTF (~1.2 h)
```
Read after B: `walk_compare` PASS for `c7_rate` (D0b rules), `IMU PASS` for `c7_rate` and `row_rate` and `IMU FAIL` for
`c7_rate_no_writeback` (confirms the cause), `gait.json` thigh frequency near Gazebo's 4.05 Hz, attach `PASS` (both
modes, or the base-pose lines say why not). The scripts export `BEACH_D0_LAPTOP_DIR` themselves (default
`/workspace/d0_from_laptop`). Parallel stacks gave no gain on an RTX 4090 host (2026-11-25: 1 stack 0.255, 2 sum 0.265).

**D1 probe session** (replaces the check session above; method and pass rules: `notes/briefs/D1_probes.md`).
Mac first: `pytest sim/isaac`, `run_all.sh` (incl. `run_probe_test.sh`: the arm and timing probes and the health check
against a real `ros2_control` manager on mock hardware) and `run_full_rehearsal.sh`. Upload as above; on a fresh host:
```bash
cd /workspace/beach && bash sim/isaac/tools/gpu_session_probes.sh /workspace/probes      # P0..P6, stops at the first FAIL
# after a fix:   bash sim/isaac/tools/gpu_session_probes.sh /workspace/probes            # passed probes are skipped
# one probe:     PROBES=p3 bash ...        run on after a FAIL:  CONTINUE=1 bash ...
```
Every walk / probe run starts with `tools/health_check.py` (IMU vs ground truth, manager cycle, PhysX errors) and skips
its tool on FAIL. Download `/workspace/probes.tgz` (bags included: the Mac analyses read them).

**D1 2-seed demo** (`notes/briefs/D1_demo.md`; Gazebo `d1_demo_gz` on the laptop, Isaac `d1_demo_isaac` here, seeds 3
and 6, `b5_single`'s components with ground-truth localization). Needs the user's go-ahead (question 23: `SIM_CAP=3600`
full or `1500` short) and question 10's patch applied (`git apply notes/briefs/D1_q10.patch`: Isaac's wall limits
scaled by its RTF; the script refuses without it). Mac first: `pytest sim/isaac`, `run_all.sh`,
`run_full_rehearsal.sh` (`-e PATCH=notes/briefs/D1_q10.patch -e STARTUP_S=120` until the patch is committed) and
`run_demo_rehearsal.sh` (beach-jazzy-full). Upload as above; on a fresh host:
```bash
cd /workspace/beach && SIM_CAP=3600 bash sim/isaac/tools/gpu_session_demo.sh /workspace/demo   # P0, then seeds 3 and 6
# one seed per instance (two in parallel):  SEEDS=6 SIM_CAP=3600 bash ...
# then the video run (seed 3, frames on; window end = the Gazebo clip's first store + ~10 s, from the laptop's log):
VIDEO_SIM_S=<s> SIM_CAP=3600 bash sim/isaac/tools/gpu_session_demo.sh /workspace/demo    # finished steps are skipped
```
Each run is gated by `tools/health_check.py` in its first sim minute (HEALTH FAIL stops the run and the session). The
app's RTF is logged every 5 min (`=== ... RTF` lines). Look at `/workspace/demo/video_sheet.png` before the destroy.
Download `/workspace/demo.tgz` and `/workspace/demo/video_frames.tgz` (md5 printed). On the Mac:
`tools/demo_compare.py --app 3=.../app_3/result.json --app 6=.../app_6/result.json --usd-per-h <$/h>` (the table),
`tools/demo_video.py compose --gazebo <clip.mp4> --gz-t0 <s> --gz-rtf <r> --isaac-frames <dir> --isaac-rtf <r>
--start <s> --end <s> --out results/d1/demo/video/d1_demo_side_by_side.mp4` (the video).
