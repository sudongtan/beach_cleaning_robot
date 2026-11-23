# GPU budget

Cap: `$10` (set by the user 2026-11-23; also in `CLAUDE.md` Status and `notes/scope.md`). Set a billing
alert before the first session. One row per session; destroy the instance at the end (a stopped
instance still bills its disk).

| Date (UTC) | Provider | Host / instance ID | GPU, driver | Start–end (UTC) | Hours | $/h | Cost | What was done |
|---|---|---|---|---|---|---|---|---|
| 2026-11-13 | vast.ai (on-demand) | instance 60562810, host 136.56.33.107 | RTX 4090 24 GB, driver 595.99.02 | first ssh 23:43Z, sessions 23:44–23:58Z, destroyed by the user after 23:59Z | ~0.33 (from the cost) | $0.428 | $0.14 (vast.ai, from the user) | D0 prep sessions 1 and 2 on one instance: host checks, NVIDIA example, seed 0 (4 bugs found, fixed on the Mac), then all 11 seeds pass |
| 2026-11-14 | vast.ai (on-demand) | instance 60662620, host 62550 (115.73.210.129) | RTX 4090 24 GB, driver 595.71.05 | first ssh 15:26Z; destroyed 17:37:54Z (`vastai destroy instance`, the user's go-ahead) | ~1.95 (GPU charge / rate) | $0.417 | **$0.933** (vast.ai invoice: GPU 0.813, storage 0.106, transfer 0.014) | D0b/D0c on one instance: import, 3 bugs fixed on the Mac (physics variant, command scaling, kinematic item), walks pass (flat, seed 3), 9/9 picks pass, 3 videos |
| 2026-11-23 | vast.ai (on-demand) | instance ID: ask the user; host 115.73.210.129 (ssh port 55258) | RTX 4090, driver 595.99.02 | first ssh ~10:30Z (upload), session 10:34–13:00Z; **still running** (destroy / keep for D1-2: the user's call) | ~2.5 so far | ask the user | ~$1.1 at ~$0.43/h (estimate; invoice to come) | D1-1: robot import, pick video (fixed), trash visual check, ROS setup (412 s), smoke test PASS, controller check: bundled + Isaac's torch = all 6 controllers active; 9 GPU bugs fixed with Mac tests |

**Spent:** $1.07 (vast.ai invoices: $0.139 + $0.933)
