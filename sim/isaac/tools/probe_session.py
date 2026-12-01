#!/usr/bin/env python3
"""Verdict per D1 probe from the files a probe left (notes/briefs/D1_probes.md §2). Plain Python: Mac-tested.

    python3 sim/isaac/tools/probe_session.py PROBE OUT [--d1 /workspace/d1] [--gz-summary FILE]

PROBE p0..p6; prints 'PROBE <p> PASS|FAIL <details>' and exits 0 on PASS. gpu_session_probes.sh calls it
after each probe and stops at the first FAIL.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import yaml

ISAAC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ISAAC))
import probe_logic  # noqa: E402

STAND_TILT = re.compile(r'cmd \(\+0\.00,\+0\.00,\+0\.00\)\s+passed.*tilt\s+([\d.]+)')
MOVED = re.compile(r'moved ([\d.]+) m \(dz')


def _json(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def p0(out, d1, **_):
    c = Path(d1) / 'controllers_bundled'
    try:
        ctrl = (c / 'controllers.txt').read_text()
        itf = (c / 'interfaces.txt').read_text()
    except OSError as e:
        return False, {'reason': str(e)}
    active = sum(1 for line in ctrl.splitlines() if line.rstrip().endswith(' active'))
    # hardware interfaces claimed (not the chain's own): every one of the 20 joints once, effort or position. The
    # legs always on effort (the policy through isaac_pd_chain); arm + gripper on effort in chain mode, on position in
    # drive mode (PhysX position drives, bridge.yaml controllers.mode: drive since the 2026-11-25 P3 fix). The first
    # rule (20 effort claims) was written in chain mode: drive mode failed it on 2026-12-01 with all 20 claimed.
    claims = {}
    for line in itf.splitlines():
        m = re.match(r'\s*([^/\s]+)/(effort|position) \[available\] \[claimed\]', line)
        if m and 'isaac_pd_chain/' not in line:
            claims.setdefault(m.group(1), []).append(m.group(2))
    legs = [j for j in claims if re.match(r'(FL|FR|RL|RR)_(hip|thigh|calf)_joint$', j)]
    legs_effort = sum(1 for j in legs if claims[j] == ['effort'])
    once = all(len(v) == 1 for v in claims.values())
    by_type = {t: sum(1 for v in claims.values() if v == [t]) for t in ('effort', 'position')}
    ok = active == 6 and len(claims) == 20 and once and legs_effort == 12
    return ok, {'controllers_active': active, 'joints_claimed': len(claims), 'legs_effort': legs_effort,
                'claimed_once': once, 'hardware_claims': by_type}


def p1(out, **_):
    on, off = _json(Path(out) / 'p1' / 'on' / 'result.json'), _json(Path(out) / 'p1' / 'off' / 'result.json')
    d = {'writeback_on': on and on.get('judge'), 'writeback_off_pass': off and off.get('pass'),
         'exception': (on or {}).get('exception', '')[-500:] or None}
    return bool(on and on.get('pass')), d


def _run_dir(out, probe, name):
    return Path(out) / probe / name


def p2(out, **_):
    d = _run_dir(out, 'p2', 'timing')
    t, h = _json(d / 'timing_probe.json'), _json(d / 'health.json')
    return bool(t and t.get('pass') and h and h.get('pass')), {'timing': t and t.get('judge'),
                                                               'health': h and {k: h.get(k) for k in ('pass', 'imu_frozen', 'tilt_err_max_deg', 'physx_errors')}}


def bridge_mode():
    """The arm mode the stack runs with by default (bridge.yaml controllers.mode): P3 judges that run."""
    b = yaml.safe_load((ISAAC.parents[1] / 'packages' / 'sim_bridge_isaac' / 'config' / 'bridge.yaml').read_text())
    return b['controllers']['mode']


def p3(out, mode=None, **_):
    res = {}
    for m in ('chain', 'drive'):
        r = _json(_run_dir(out, 'p3', f'arm_{m}') / 'arm_probe.json')
        res[m] = None if r is None else {j: v['ok'] for j, v in r.items()}
    judged = mode or bridge_mode()
    res['judged'] = judged
    ok = bool(res[judged]) and all(res[judged].values())
    return ok, res


def _walk(out):
    return _run_dir(out, 'p45', 'walk_seed3_c7_rate')


def p4(out, gz_summary, **_):
    d = _walk(out)
    h = _json(d / 'health.json')
    try:
        tilt = float(STAND_TILT.search((d / 'test.log').read_text()).group(1))
    except (OSError, AttributeError):
        tilt = None
    try:
        hi = yaml.safe_load((d / 'summary.yaml').read_text())['standing']['trunk_above_ground_m']['mean']
        hg = yaml.safe_load(Path(gz_summary).read_text())['standing']['trunk_above_ground_m']['mean']
    except (OSError, KeyError, TypeError):
        hi, hg = None, None
    imu_ok = (d / 'imu_check.log').is_file() and 'IMU PASS' in (d / 'imu_check.log').read_text()
    ok_s, ds = probe_logic.judge_standing(tilt, hi, hg if hg is not None else 0.0)
    return bool(h and h.get('pass')) and imu_ok and ok_s, {'health': bool(h and h.get('pass')), 'imu_check': imu_ok, **ds}


def p5(out, gz_summary, **_):
    import subprocess
    d = _walk(out)
    r = subprocess.run([sys.executable, str(ISAAC / 'walk_compare.py'), str(d / 'summary.yaml'), str(gz_summary),
                        '--test-log', str(d / 'test.log')], capture_output=True, text=True)
    g = _json(d / 'gait.json') or {}
    ok_g, dg = probe_logic.judge_gait((g.get('thigh_mean') or {}).get('freq_hz'))
    return r.returncode == 0 and ok_g, {'walk_compare': r.stdout.strip().splitlines()[-5:], **dg}


def p6(out, **_):
    log = _run_dir(out, 'p6', 'attach_seed3_chain') / 'attach.log'
    try:
        text = log.read_text()
    except OSError as e:
        return False, {'reason': str(e)}
    m = MOVED.search(text)
    moved = float(m.group(1)) if m else None
    passed = any(line.startswith('PASS') for line in text.splitlines())
    return passed and moved is not None and moved < 0.05, {'attach_pass': passed, 'base_moved_m': moved}


PROBES = {'p0': p0, 'p1': p1, 'p2': p2, 'p3': p3, 'p4': p4, 'p5': p5, 'p6': p6}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('probe', choices=sorted(PROBES))
    ap.add_argument('out')
    ap.add_argument('--d1', default='/workspace/d1')
    ap.add_argument('--gz-summary', default='/workspace/d0_from_laptop/c7/seed3/summary.yaml')
    a = ap.parse_args(argv)
    ok, d = PROBES[a.probe](a.out, d1=a.d1, gz_summary=a.gz_summary)
    print(f"PROBE {a.probe} {'PASS' if ok else 'FAIL'} {json.dumps(d, default=str)[:4000]}", flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
