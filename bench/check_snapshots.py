#!/usr/bin/env python3
"""R1 pass rules (notes/briefs/replay.md R1.5) on one run's replay records:

  check_snapshots.py results/runs/<run>.json [--ref-row b5_single]

(a) one enter and one exit line per entry of a snapshot state in the task events (the run's last state
may lack its exit); (b) scene_id resolved in every PICK line; (c) each snapshot's robot pose within
0.02 m / 0.02 rad of the nearest pose-track sample; (d) item_pose present and fresh in >= 95 % of PICK
lines. Reported, not judged: the person's snapshot position minus the scripted timeline
(sim/gazebo/load_scene.py person_timeline) at the message time, RTF against the reference row, file sizes."""
import argparse
import bisect
import json
import math
import statistics
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'sim' / 'gazebo'))
from load_scene import person_timeline  # noqa: E402

POS_TOL, YAW_TOL, POSE_SHARE = 0.02, 0.02, 0.95
TOL = 0.05                     # s: half a task tick (event times round to 0.01; the recorder's clock
                               # reads /task/state up to a tick apart from the task's)


def jsonl(path):
    return [json.loads(line) for line in open(path) if line.strip()] if path.exists() else []


def entries(events, states):
    """[(t, state, item, t_next)] per entry of a snapshot state, from the task's state events (repeats
    collapsed); t_next: the next state event of another value (inf for the last)."""
    out, last = [], None
    for e in events:
        if e.get('event') != 'state':
            continue
        key = (e['state'], e.get('item') or None)
        if key != last:
            if out and out[-1][3] is None:
                out[-1][3] = e['t']
            if key[0] in states:
                out.append([e['t'], *key, None])
        last = key
    return [(t, s, i, math.inf if n is None else n) for t, s, i, n in out]


def check_edges(ent, snaps, places, end_state):
    """(a) The recorder takes an edge per /task/state value, and the task's state string carries the item
    the PLACE action works on (fsm.state_place sets it without a state event): one state event entry is
    then several snapshot entries. Pass: enter / exit lines alternate with the same (state, item); every
    event entry is covered from its own time to the next state event by snapshot entries of that state
    (the first entering at the event's time); an entry's item is the event's, or in PLACE none or the
    item of a place event inside it (or the open last entry, cut by the run's end); every place event lies inside a PLACE entry of its item; only the
    run's last state may lack its exit."""
    errs, segs, open_ = [], [], None
    for s in snaps:
        key = (s['state'], s['item'])
        if s['edge'] == 'enter':
            if open_ is not None:
                errs.append(f"enter {key} at {s['t']} while {open_[1:]} open")
            open_ = (s['t'], *key)
        else:
            if open_ is None or open_[1:] != key:
                errs.append(f"exit {key} at {s['t']} without its enter")
            else:
                segs.append((open_[0], s['t'], *key))
            open_ = None
    if open_ is not None:
        if open_[1] != end_state:
            errs.append(f'{open_[1:]} open at the end, run ended in {end_state}')
        segs.append((open_[0], math.inf, *open_[1:]))
    used = set()
    for t, state, item, t_next in ent:
        mine = [k for k, sg in enumerate(segs) if sg[2] == state and t - TOL <= sg[0] < t_next - TOL]
        if not mine or abs(segs[mine[0]][0] - t) > TOL:
            errs.append(f'entry {state} {item} at {t}: no snapshot entry at its time')
        for k in mine:
            a, b, _, it = segs[k]
            if it != item and not (state == 'PLACE' and item is None and
                                   (it is None or b == math.inf or any(a - TOL <= pt <= b + TOL and pi == it for pt, pi in places))):
                errs.append(f'entry {state} {item} at {t}: snapshot item {it} at {a}')
            used.add(k)
    errs += [f'snapshot entry {segs[k][2:]} at {segs[k][0]} outside every event entry'
             for k in range(len(segs)) if k not in used]
    errs += [f'place {pi} at {pt} outside a PLACE {pi} entry' for pt, pi in places
             if not any(sg[2] == 'PLACE' and sg[3] == pi and sg[0] - TOL <= pt <= sg[1] + TOL for sg in segs)]
    return errs, len(segs)


def timeline_at(tl, loop, t):
    """The ground-truth bridge's interpolation (packages/sim_bridge_gazebo/scripts/ground_truth.py)."""
    times = [s[0] for s in tl]
    if loop and times[-1] > 0:
        t = t % times[-1]
    if t >= times[-1]:
        return tl[-1][1:]
    k = max(0, bisect.bisect_right(times, t) - 1)
    f = 0.0 if times[k + 1] == times[k] else (t - times[k]) / (times[k + 1] - times[k])
    a, b = tl[k], tl[k + 1]
    return [a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2])]


def rtf(run):
    return run['metrics']['sim_s'] / run['wall_s'] if run['metrics'].get('sim_s') and run.get('wall_s') else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_json')
    ap.add_argument('--ref-row', default='b5_single')
    a = ap.parse_args()
    run = json.loads(Path(a.run_json).read_text())
    log = REPO / run['log_dir']
    states = yaml.safe_load(open(REPO / 'bench' / 'bench.yaml'))['recorder']['snapshot_states']
    events = jsonl(log / f'{run["run_id"]}.jsonl')
    snaps = jsonl(log / 'recorder_snapshots.jsonl')
    poses = jsonl(log / 'recorder_poses.jsonl')
    res = {}

    # (a)
    ent = entries(events, states)
    places = [(e['t'], e['item']) for e in events if e.get('event') == 'place']
    end_state = run.get('recorder', {}).get('task_state', '').split(' ', 1)[0]
    errs, n_segs = check_edges(ent, snaps, places, end_state)
    res['a'] = {'pass': not errs and bool(ent), 'event_entries': len(ent), 'snapshot_entries': n_segs,
                'enter_lines': sum(s['edge'] == 'enter' for s in snaps),
                'exit_lines': sum(s['edge'] == 'exit' for s in snaps), 'place_events': len(places),
                'errors': errs[:10], 'n_errors': len(errs)}
    # (b), (d)
    picks = [s for s in snaps if s['state'] == 'PICK']
    resolved = sum(1 for s in picks if s['scene_id'])
    res['b'] = {'pass': bool(picks) and resolved == len(picks), 'pick_lines': len(picks), 'resolved': resolved,
                'unmapped_at_enter': sum(1 for s in picks if s['edge'] == 'enter' and not s['scene_id'])}
    fresh = sum(1 for s in picks if s['item_pose'] is not None and not s['stale'])
    res['d'] = {'pass': bool(picks) and fresh / len(picks) >= POSE_SHARE, 'fresh_item_pose': fresh,
                'share': round(fresh / len(picks), 4) if picks else None,
                'stale_lines_all_states': sum(1 for s in snaps if s['stale'])}
    # (c)
    ts = [p[0] for p in poses]
    worst_d = worst_y = 0.0
    bad = []
    for s in snaps:
        k = bisect.bisect_left(ts, s['t'])
        cand = [j for j in (k - 1, k) if 0 <= j < len(ts)]
        j = min(cand, key=lambda j: abs(ts[j] - s['t']))
        p = poses[j]
        d = math.hypot(p[1] - s['robot']['x'], p[2] - s['robot']['y'])
        dy = abs(math.atan2(math.sin(p[3] - s['robot']['yaw']), math.cos(p[3] - s['robot']['yaw'])))
        worst_d, worst_y = max(worst_d, d), max(worst_y, dy)
        if d > POS_TOL or dy > YAW_TOL:
            bad.append({'t': s['t'], 'edge': s['edge'], 'state': s['state'], 'dt': round(ts[j] - s['t'], 3),
                        'd': round(d, 4), 'dyaw': round(dy, 4)})
    res['c'] = {'pass': not bad and bool(snaps), 'lines': len(snaps), 'max_d_m': round(worst_d, 4),
                'max_dyaw_rad': round(worst_y, 4), 'over': bad[:10], 'n_over': len(bad)}

    # reported: person vs the scripted timeline
    scene = next(s for s in yaml.safe_load(open(REPO / 'bench' / 'scenes.yaml'))['scenes'] if s['seed'] == run['seed'])
    if scene.get('person'):
        tl = person_timeline(scene['person'], scene['terrain'])
        dev = [math.hypot(*(v - w for v, w in zip((s['person']['x'], s['person']['y']),
                                                   timeline_at(tl, scene['person']['loop'], s['person']['t']))))
               for s in snaps if s['person']]
        res['person_vs_timeline_m'] = ({'n': len(dev), 'median': round(statistics.median(dev), 4),
                                        'max': round(max(dev), 4)} if dev else None)
    ref = [rtf(json.loads(p.read_text())) for p in sorted((REPO / 'results' / 'runs').glob(f'{a.ref_row}_s*.json'))]
    ref = [v for v in ref if v]
    res['rtf'] = {'run': round(rtf(run), 4) if rtf(run) else None,
                  f'{a.ref_row}_median': round(statistics.median(ref), 4) if ref else None}
    res['sizes_kb'] = {f.name: round(f.stat().st_size / 1024, 1) for f in sorted(log.glob('recorder*'))}
    res['sim_s'] = run['metrics'].get('sim_s')
    print(json.dumps(res, indent=1))
    return 0 if all(res[k]['pass'] for k in 'abcd') else 1


if __name__ == '__main__':
    sys.exit(main())
