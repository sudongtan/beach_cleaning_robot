#!/usr/bin/env python3
"""C4 close views: where the robot stands when Nav2 hands over to the final approach, from a recorded row.

For every PICK in the row's runs: the first 1 Hz pose-track sample of its APPROACH that is within 1.1 m of
the target and moving slower than the final approach's max_vx (0.15 m/s, config/task.yaml) plus 0.02, i.e.
Nav2 is done and the final approach has begun. Written: the target in base_link (forward, left), its
distance and bearing. detection_dataset.py --close draws the close cameras' distances from this file.

    approach_poses.py --runs ~/wt/beach/results/runs --bench ~/wt/beach/results/bench/b6_moveit \
        --row b6_moveit --out sim/gazebo/tools/data/approach_poses_b6_moveit.json
"""
import argparse
import glob
import json
import math
from pathlib import Path


def arrivals(events, poses, near_m=1.1, slow_mps=0.17):
    targets = {e['item']: (e['x'], e['y']) for e in events if e['event'] == 'target'}
    out, seen = [], set()
    for e in events:
        if e['event'] != 'state' or e['state'] != 'PICK' or e['item'] not in targets:
            continue
        tx, ty = targets[e['item']]
        seg = [p for p in poses if p[6] == f"APPROACH {e['item']}" and p[0] < e['t']]
        for a, b in zip(seg, seg[1:]):
            if (math.hypot(tx - b[1], ty - b[2]) < near_m
                    and math.hypot(b[1] - a[1], b[2] - a[2]) < slow_mps * (b[0] - a[0])):
                if (e['item'], b[0]) in seen:       # a retried PICK after the same arrival
                    break
                seen.add((e['item'], b[0]))
                c, s = math.cos(b[3]), math.sin(b[3])
                fwd, left = c * (tx - b[1]) + s * (ty - b[2]), -s * (tx - b[1]) + c * (ty - b[2])
                out.append({'t': b[0], 'item': e['item'], 'forward_m': round(fwd, 3), 'left_m': round(left, 3),
                            'distance_m': round(math.hypot(fwd, left), 3),
                            'bearing_rad': round(math.atan2(left, fwd), 3)})
                break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True)
    ap.add_argument('--bench', required=True)
    ap.add_argument('--row', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rows = []
    for jl in sorted(glob.glob(f'{a.runs}/{a.row}_s*.jsonl')):
        seed = Path(jl).stem.rsplit('_s', 1)[1]
        tracks = sorted(glob.glob(f'{a.bench}/{a.row}_s{seed}_*/recorder_poses.jsonl'))
        if not tracks:
            continue
        events = [json.loads(line) for line in open(jl) if line.strip()]
        poses = [json.loads(line) for line in open(tracks[-1]) if line.strip()]
        rows += [dict(r, seed=int(seed)) for r in arrivals(events, poses)]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({'row': a.row, 'n': len(rows), 'arrivals': rows}, indent=1))
    print(f'{len(rows)} arrivals -> {a.out}')


if __name__ == '__main__':
    main()
