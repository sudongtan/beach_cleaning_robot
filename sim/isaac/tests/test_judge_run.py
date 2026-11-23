"""judge_run.py: D1-3's pass rule on a bench run JSON."""

import json
import subprocess
import sys

from conftest import ISAAC

sys.path.insert(0, str(ISAAC / 'tools'))
import judge_run as jr  # noqa: E402

OK = {'run_id': 'd1_3_dev_s101', 'end_reason': 'sim_cap', 'end_detail': 'sim time 300 s', 'recorder_final': True,
      'tracebacks_in_launch_log': 0, 'sim_end_t': 300.0, 'wall_s': 2100.0}


def test_rules():
    assert jr.judge(OK)[1]
    for bad in ({'end_reason': 'stall'}, {'end_reason': 'dead_stack'}, {'end_reason': 'startup_failed'},
                {'recorder_final': False}, {'tracebacks_in_launch_log': 2}):
        assert not jr.judge(dict(OK, **bad))[1], bad


def test_cli(tmp_path):
    p = tmp_path / 'r.json'
    p.write_text(json.dumps(OK))
    r = subprocess.run([sys.executable, str(ISAAC / 'tools' / 'judge_run.py'), str(p)], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip().splitlines()[-1].startswith('PASS d1_3_dev_s101')
    r = subprocess.run([sys.executable, str(ISAAC / 'tools' / 'judge_run.py'), str(tmp_path / 'none.json')],
                       capture_output=True, text=True)
    assert r.returncode == 1
