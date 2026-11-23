#!/usr/bin/env python3
"""Watch a bench / dev run; exit at the first alert (the caller is woken by the exit).

  python3 bench/watch.py <runner log> <bench work dir (results/bench/<row>)> [--frozen-min 10] [--state FILE]

Alerts: a runner log line with an end or a retry; FALL: / Traceback / "process has died" in any
launch.log under the work dir; a new safety violation (arm, person, geofence) in any
recorder.json under the work dir (the bench recorder's snapshot); no growth of the runner log, launch logs and status.json for
--frozen-min minutes. File offsets are kept in --state between re-arms, so nothing is missed
or reported twice.
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

RUNNER = re.compile(r'end_reason|ended|finished|retry|row .* appended|no row written|Traceback|ERROR|stop_sim')
LAUNCH = re.compile(r'FALL:|Traceback|process has died')

ap = argparse.ArgumentParser()
ap.add_argument('runner_log')
ap.add_argument('work_dir')
ap.add_argument('--frozen-min', type=float, default=10.0)
ap.add_argument('--state', default=None, help='offsets between re-arms (default: <work_dir>/watch_state.json)')
ap.add_argument('--poll-s', type=float, default=10.0)
a = ap.parse_args()

state_path = Path(a.state) if a.state else Path(a.work_dir) / 'watch_state.json'
offsets = json.loads(state_path.read_text()) if state_path.exists() else {}


def new_lines(path):
    path = str(path)
    try:
        size = os.path.getsize(path)
    except OSError:
        return []
    off = offsets.get(path, 0)
    if size < off:
        off = 0
    if size == off:
        return []
    with open(path, errors='replace') as f:
        f.seek(off)
        data = f.read()
    keep = data.rfind('\n') + 1
    offsets[path] = off + len(data[:keep].encode())
    return data[:keep].splitlines()


last_growth = time.time()
while True:
    alerts, grew = [], False
    files = [Path(a.runner_log)] + sorted(Path(a.work_dir).glob('*/launch.log'))
    for f in files:
        lines = new_lines(f)
        grew |= bool(lines)
        pat = RUNNER if f == Path(a.runner_log) else LAUNCH
        alerts += [f'{f.parent.name if f.name == "launch.log" else "runner"}: {ln.strip()[:300]}'
                   for ln in lines if pat.search(ln)]
    for rec in sorted(Path(a.work_dir).glob('*/recorder.json')):
        try:
            snap = json.loads(rec.read_text())
        except (OSError, ValueError):                   # replaced mid-read: next poll
            continue
        for key in ('arm_violations', 'person_violations', 'outside_geofence'):
            items, seen_key = snap.get(key) or [], f'{rec}:{key}'
            if len(items) > offsets.get(seen_key, 0):
                alerts += [f'{rec.parent.name}: VIOLATION {key}: {json.dumps(v)[:300]}'
                           for v in items[offsets.get(seen_key, 0):]]
                offsets[seen_key] = len(items)
    status = Path(a.work_dir) / 'status.json'
    if status.exists() and time.time() - status.stat().st_mtime < a.poll_s * 2:
        grew = True
    if grew:
        last_growth = time.time()
    elif time.time() - last_growth > a.frozen_min * 60:
        alerts.append(f'frozen: no log growth for {a.frozen_min} min')
    state_path.write_text(json.dumps(offsets))
    if alerts:
        print('\n'.join(alerts))
        sys.exit(0)
    time.sleep(a.poll_s)
