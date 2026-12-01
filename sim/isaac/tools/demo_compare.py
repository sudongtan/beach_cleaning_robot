#!/usr/bin/env python3
"""D1 demo comparison (notes/briefs/D1_demo.md §3.3): Gazebo `d1_demo_gz` vs Isaac `d1_demo_isaac` per seed, with
`b5_single` as context. Numbers only from the run files (CLAUDE.md: never invent numbers).

    demo_compare.py [--runs results/runs] [--rows b5_single,d1_demo_gz,d1_demo_isaac] [--seeds 3,6]
                    [--app 3=results/d1/demo/isaac/app_3/result.json ...] [--usd-per-h 0.45 [--usd-row d1_demo_isaac]]
                    [--cut S] [--md OUT.md] [--json OUT.json]

Per run (results/runs/<row>_s<seed>.json, the bench runner's; metrics from bench/metrics.py):
end reason, sim time, items collected / total and sorting accuracy (final ground truth), falls, safety violations
by type (person / arm / geofence episodes), items per sim minute, wall time, RTF = sim / wall (incl. startup),
the Isaac app's stepping RTF (--app: isaac_app.py's result.json), cost = wall h x --usd-per-h (the Isaac row).
From the event log (<row>_s<seed>.jsonl, if present): first pick / store / place sim times (the video window).

--cut S: the same numbers at sim time S from the event log (bench/metrics.event_metrics on events with t <= S):
picks, stores and places the task reports as successful (the task's own claims, not ground truth: labelled so),
and the safety violations recorded up to S. For the 1 500 s option when the two sides weren't capped alike.
"""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'bench'))
import metrics  # noqa: E402

LABELS = {'b5_single': 'Gazebo b5_single (2026-11-17, older code, context)',
          'd1_demo_gz': 'Gazebo d1_demo_gz', 'd1_demo_isaac': 'Isaac d1_demo_isaac'}


def first_t(events, name, success=True):
    for e in events:
        if e.get('event') == name and (e.get('success') if success else True):
            return e.get('t')
    return None


def _t(v):
    """Start time of a violation episode (bench/recording.py: t_start; older entries t)."""
    if isinstance(v, dict):
        return v.get('t_start', v.get('t'))
    return v[0] if isinstance(v, (list, tuple)) and v else None


def run_summary(run, events=None, app=None, usd_per_h=None):
    m = run['metrics']
    s = m.get('safety') or {}
    sim = run.get('sim_end_t') or m.get('sim_s')
    out = {
        'run_id': run['run_id'], 'commit': run.get('commit'), 'sim': run.get('sim', 'gazebo'),
        'end_reason': run['end_reason'], 'sim_s': round(sim, 1) if sim is not None else None,
        'items': f"{m['items_collected']}/{m['items_total']}", 'items_collected': m['items_collected'],
        'items_total': m['items_total'], 'sorting_accuracy': m.get('sorting_accuracy'),
        'falls': m.get('falls'), 'violations': s.get('violations'),
        'person_violations': len(s.get('person_violations') or []),
        'arm_violations': len(s.get('arm_violations') or []),
        'geofence_episodes': len(s.get('geofence_episodes') or []),
        'items_per_sim_min': round(m['items_per_min'], 3) if m.get('items_per_min') is not None else None,
        'wall_h': round(run['wall_s'] / 3600, 2), 'rtf': round(sim / run['wall_s'], 3) if sim else None,
        'limits': run.get('limits'), 'components': run.get('components'),
    }
    if app:
        out['app_rtf'] = app.get('rtf')
    if usd_per_h is not None:
        out['usd'] = round(run['wall_s'] / 3600 * usd_per_h, 2)
    if events:
        out.update(first_pick_t=first_t(events, 'pick'), first_store_t=first_t(events, 'store'),
                   first_place_t=first_t(events, 'place'))
    return out


def cut_summary(run, events, t_cut):
    """The run up to sim time t_cut: the task's event log (its own claims) and the recorded violations."""
    ev = [e for e in events if e.get('t') is not None and e['t'] <= t_cut]
    em = metrics.event_metrics(ev, (run.get('recorder') or {}).get('wm_ids') or {}, {'trash': [], 'distractors': []})
    s = run['metrics'].get('safety') or {}
    n = {k: sum(1 for v in (s.get(k) or []) if _t(v) is not None and _t(v) <= t_cut)
         for k in ('person_violations', 'arm_violations', 'geofence_episodes')}
    return {'cut_s': t_cut, 'picks_ok': em['picks_ok'], 'stores_ok': em['stores_ok'], 'places_ok': em['places_ok'],
            'task_fell': any(e.get('event') == 'fell' for e in ev), **n,
            'note': "the task's own events up to the cut (not ground truth)"}


def load(runs, row, seed):
    j = Path(runs) / f'{row}_s{seed}.json'
    if not j.exists():
        return None, None
    run = json.loads(j.read_text())
    ev_path = j.with_suffix('.jsonl')
    return run, (metrics.load_events(ev_path) if ev_path.exists() else None)


ROWS_MD = [('end reason', 'end_reason'), ('sim time (s)', 'sim_s'), ('items collected', 'items'),
           ('sorting accuracy', 'sorting_accuracy'), ('falls', 'falls'), ('safety violations', 'violations'),
           ('  person / arm / geofence', 'by_type'), ('items per sim minute', 'items_per_sim_min'),
           ('first pick / store / place (sim s)', 'firsts'), ('wall (h)', 'wall_h'),
           ('RTF (sim / wall, incl. startup)', 'rtf'), ('RTF (Isaac app, stepping)', 'app_rtf'), ('cost (USD)', 'usd'),
           ('commit', 'commit')]


def cell(d, key):
    if d is None:
        return 'not run'
    if key == 'by_type':
        return f"{d['person_violations']} / {d['arm_violations']} / {d['geofence_episodes']}"
    if key == 'firsts':
        f = [d.get(k) for k in ('first_pick_t', 'first_store_t', 'first_place_t')]
        return ' / '.join('-' if v is None else f'{v:.0f}' for v in f) if any(v is not None for v in f) else 'no event log'
    v = d.get(key)
    if v is None:
        return '-'
    return f'{v:.2f}' if isinstance(v, float) and key == 'sorting_accuracy' else str(v)


def markdown(table, rows, seeds, cut=None):
    lines = []
    for seed in seeds:
        lines += [f'### Seed {seed}', '', '| | ' + ' | '.join(LABELS.get(r, r) for r in rows) + ' |',
                  '|---|' + '---|' * len(rows)]
        for name, key in ROWS_MD:
            lines.append(f'| {name} | ' + ' | '.join(cell(table[seed].get(r), key) for r in rows) + ' |')
        if cut is not None:
            for name, key in (('picks / stores / places ok by sim ' + f'{cut:g} s (task events)', 'cut'),):
                vals = []
                for r in rows:
                    c = (table[seed].get(r) or {}).get('cut')
                    vals.append(f"{c['picks_ok']} / {c['stores_ok']} / {c['places_ok']}" if c else '-')
                lines.append(f'| {name} | ' + ' | '.join(vals) + ' |')
        lines.append('')
    return '\n'.join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--runs', default=str(REPO / 'results' / 'runs'))
    ap.add_argument('--rows', default='b5_single,d1_demo_gz,d1_demo_isaac')
    ap.add_argument('--seeds', default='3,6')
    ap.add_argument('--app', action='append', default=[], help='SEED=isaac_app result.json (the Isaac row)')
    ap.add_argument('--app-row', default='d1_demo_isaac')
    ap.add_argument('--usd-per-h', type=float, default=None)
    ap.add_argument('--usd-row', default='d1_demo_isaac')
    ap.add_argument('--cut', type=float, default=None)
    ap.add_argument('--md')
    ap.add_argument('--json')
    a = ap.parse_args(argv)
    rows = a.rows.split(',')
    seeds = [int(s) for s in a.seeds.split(',')]
    apps = {int(k): json.loads(Path(v).read_text()) for k, v in (x.split('=', 1) for x in a.app)}
    table = {}
    for seed in seeds:
        table[seed] = {}
        for row in rows:
            run, events = load(a.runs, row, seed)
            if run is None:
                table[seed][row] = None
                continue
            d = run_summary(run, events, apps.get(seed) if row == a.app_row else None,
                            a.usd_per_h if row == a.usd_row else None)
            if a.cut is not None:
                d['cut'] = cut_summary(run, events, a.cut) if events else None
            table[seed][row] = d
    md = markdown(table, rows, seeds, a.cut)
    print(md)
    if a.md:
        Path(a.md).write_text(md + '\n')
    if a.json:
        Path(a.json).write_text(json.dumps(table, indent=1, default=str))
    return table


if __name__ == '__main__':
    main()
