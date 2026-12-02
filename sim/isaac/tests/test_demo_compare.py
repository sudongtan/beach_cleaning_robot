"""tools/demo_compare.py (D1_demo.md §3.3) on the real b5_single s3 / s6 run JSONs, and the sim-time cut on a run
with an event log and violations."""

import json
import sys

import pytest

from conftest import ISAAC, REPO

sys.path.insert(0, str(ISAAC / 'tools'))
import demo_compare as dc  # noqa: E402

RUNS = REPO / 'results' / 'runs'


def test_b5_single_s3_s6_from_the_files(tmp_path):
    table = dc.main(['--rows', 'b5_single,d1_demo_gz', '--seeds', '3,6', '--md', str(tmp_path / 't.md')])
    for seed in (3, 6):
        ref = json.loads((RUNS / f'b5_single_s{seed}.json').read_text())
        d = table[seed]['b5_single']
        assert d['end_reason'] == ref['end_reason'] == 'done'
        assert d['items_collected'] == ref['metrics']['items_collected']
        assert d['items_total'] == ref['metrics']['items_total']
        assert d['sim_s'] == round(ref['sim_end_t'], 1)
        assert d['rtf'] == round(ref['sim_end_t'] / ref['wall_s'], 3)
        assert d['violations'] == 0 and d['falls'] == 0
        if not (RUNS / f'd1_demo_gz_s{seed}.json').exists():             # not run: shown, not invented
            assert table[seed]['d1_demo_gz'] is None
    assert (table[3]['b5_single']['items'], table[6]['b5_single']['items']) == ('7/9', '6/8')
    md = (tmp_path / 't.md').read_text()
    gz = '8/9' if (RUNS / 'd1_demo_gz_s3.json').exists() else 'not run'
    assert f'| items collected | 7/9 | {gz} |' in md and '| RTF (sim / wall, incl. startup) | 0.294 |' in md


def test_isaac_row_with_app_rtf_cost_and_cut(tmp_path):
    ref = json.loads((RUNS / 'b5_single_s3.json').read_text())
    run = dict(ref, run_id='d1_demo_isaac_s3', row='d1_demo_isaac', sim='isaac', wall_s=7200.0, sim_end_t=1000.0)
    run['metrics'] = dict(ref['metrics'], safety=dict(ref['metrics']['safety'], violations=2,
                          person_violations=[{'t_start': 400.0, 't_end': 401.0}, {'t_start': 1200.0, 't_end': 1201.0}],
                          arm_violations=[]))
    (tmp_path / 'd1_demo_isaac_s3.json').write_text(json.dumps(run))
    ev = [{'t': 5.0, 'event': 'run_start'}, {'t': 100.0, 'event': 'pick', 'item': 'wm_1', 'success': True},
          {'t': 120.0, 'event': 'store', 'item': 'wm_1', 'success': True},
          {'t': 300.0, 'event': 'place', 'item': 'wm_1', 'success': True},
          {'t': 900.0, 'event': 'pick', 'item': 'wm_2', 'success': True},
          {'t': 920.0, 'event': 'store', 'item': 'wm_2', 'success': False}]
    (tmp_path / 'd1_demo_isaac_s3.jsonl').write_text('\n'.join(json.dumps(e) for e in ev) + '\n')
    app = tmp_path / 'result.json'
    app.write_text(json.dumps({'rtf': 0.1431}))
    t = dc.main(['--runs', str(tmp_path), '--rows', 'd1_demo_isaac', '--seeds', '3', '--app', f'3={app}',
                 '--usd-per-h', '0.45', '--cut', '500'])[3]['d1_demo_isaac']
    assert (t['app_rtf'], t['usd'], t['rtf'], t['wall_h']) == (0.1431, 0.9, 0.139, 2.0)
    assert (t['first_pick_t'], t['first_store_t'], t['first_place_t']) == (100.0, 120.0, 300.0)
    assert t['person_violations'] == 2
    c = t['cut']
    assert (c['picks_ok'], c['stores_ok'], c['places_ok'], c['person_violations']) == (1, 1, 1, 1)
    assert 'not ground truth' in c['note']
