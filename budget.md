# GPU budget

Cap: `$10` (set by the user 2026-11-23; also in `CLAUDE.md` Status and `notes/scope.md`). Set a billing
alert before the first session. One row per session; destroy the instance at the end (a stopped
instance still bills its disk).

| Date (UTC) | Provider | Host / instance ID | GPU, driver | Start–end (UTC) | Hours | $/h | Cost | What was done |
|---|---|---|---|---|---|---|---|---|
| 2026-11-13 | vast.ai (on-demand) | instance 60562810, host 136.56.33.107 | RTX 4090 24 GB, driver 595.99.02 | first ssh 23:43Z, sessions 23:44–23:58Z, destroyed by the user after 23:59Z | ~0.33 (from the cost) | $0.428 | $0.14 (vast.ai, from the user) | D0 prep sessions 1 and 2 on one instance: host checks, NVIDIA example, seed 0 (4 bugs found, fixed on the Mac), then all 11 seeds pass |
| 2026-11-14 | vast.ai (on-demand) | instance 60662620, host 62550 (115.73.210.129) | RTX 4090 24 GB, driver 595.71.05 | first ssh 15:26Z; destroyed 17:37:54Z (`vastai destroy instance`, the user's go-ahead) | ~1.95 (GPU charge / rate) | $0.417 | **$0.933** (vast.ai invoice: GPU 0.813, storage 0.106, transfer 0.014) | D0b/D0c on one instance: import, 3 bugs fixed on the Mac (physics variant, command scaling, kinematic item), walks pass (flat, seed 3), 9/9 picks pass, 3 videos |
| 2026-11-23 | vast.ai (on-demand) | instance ID: ask the user; host 115.73.210.129 (ssh port 55258) | RTX 4090, driver 595.99.02 | first ssh ~10:30Z (upload), session 10:34–13:00Z, then D1-2 part 1; destroyed by the user (reported 2026-11-25) | ~3.2 (cost / ~$0.43/h) | ask the user | **$1.37** (vast.ai, from the user) | D1-1: robot import, pick video (fixed), trash visual check, ROS setup (412 s), smoke test PASS, controller check: bundled + Isaac's torch = all 6 controllers active; 9 GPU bugs fixed with Mac tests |
| 2026-11-25 | vast.ai (on-demand) | instance 62515023, host 115.75.223.236 (ssh port 57259) | RTX 4090, driver 595.58.03 | created 11:59:47Z, first ssh 12:11Z, destroyed 14:20:00Z (`vastai destroy instance`, the user's go-ahead) | ~2.34 | $0.417 | ~$0.97 (estimate; invoice to come) | Rest of D1 (brief `D1_rest.md`): step A pass (setup 527 s, smoke, MDL see-through fixed, 6 controllers active); step B walks fail on speed (+35..+71 %), falls in 2/3, attach fails (arm never settles under the chain; drive mode settles); step C: robot falls in both dev runs, RTF 0.255 for 1 stack, 2 stacks sum 0.265; 4 host bugs |

**Spent:** $2.44 invoiced (vast.ai: $0.139 + $0.933 + $1.37) + ~$0.97 for 2026-11-25 (estimate) = ~$3.41
