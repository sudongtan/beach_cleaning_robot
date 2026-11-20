"""replay_fidelity.py: agreement (pick, refusal class, store), offset median, skip share."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import replay_fidelity as rf  # noqa: E402


def case(n, ok=True, cls='ok', nxt='store', offset=(0.045, 0.0, 0.005)):
    row = {'pick': {'success': ok, 'message': cls, 'class': cls},
           'next': {'action': nxt, 'success': True} if nxt == 'store' else {'action': nxt}}
    if ok:
        row['offset'] = list(offset)
    return {'seed': 5, 'case': n, 'scene_id': f'trash_0{n}', 'row': row}


def rec(n, ok=True, cls='ok', store=True, offset=(0.045, 0.0, 0.005), status='ran'):
    r = {'seed': 5, 'case': n, 'status': status, 'wall_s': 60.0, 'drift': {'xy_m': 0.01, 'yaw_rad': 0.01},
         'pick': {'success': ok, 'message': cls, 'class': cls}}
    if status != 'ran':
        r['reason'] = 'not_standing'
    if ok:
        r['offset'] = list(offset)
        r['next'] = {'action': 'store', 'success': store}
    return r


def test_all_agree_pass():
    cases = [case(i) for i in range(10)]
    r = rf.evaluate(cases, [rec(i, offset=(0.05, 0.0, 0.005)) for i in range(10)])
    assert r['agreement'] == 1.0 and abs(r['offset_median_m'] - 0.005) < 1e-9 and r['pass']


def test_refusal_class_and_store_mismatch():
    cases = [case(0, ok=False, cls='no_ik', nxt='none'), case(1)] + [case(i) for i in range(2, 10)]
    recs = [rec(0, ok=False, cls='collision'), rec(1, store=False)] + [rec(i) for i in range(2, 10)]
    r = rf.evaluate(cases, recs)
    assert r['agreement'] == 0.8 and not r['F1'] and len(r['misses']) == 2


def test_offset_over_limit_fails_f2():
    cases = [case(i) for i in range(10)]
    r = rf.evaluate(cases, [rec(i, offset=(0.06, 0.0, 0.005)) for i in range(10)])
    assert r['F1'] and not r['F2'] and not r['pass']


def test_skips_over_ten_percent_fail():
    cases = [case(i) for i in range(10)]
    recs = [rec(i, status='skipped' if i < 2 else 'ran') for i in range(10)]
    r = rf.evaluate(cases, recs)
    assert r['skip_share'] == 0.2 and not r['skips_ok'] and not r['pass']
