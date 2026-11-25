"""gpu_session_d1_3.sh on the Mac with a stub runner (2026-11-25 step C: after clearing a seed's marker, the
bench runner skipped the seed because the earlier run JSON still existed)."""

import os
import shutil
import subprocess

from conftest import ISAAC

RUNNER = '''import sys, pathlib
seed = sys.argv[sys.argv.index('--seeds') + 1]
pathlib.Path('components.txt').write_text(sys.argv[sys.argv.index('--components') + 1])
j = pathlib.Path('results/runs') / f'd1_3_dev_s{seed}.json'
log = pathlib.Path('runner_calls.txt')
if j.exists():
    log.open('a').write(f'skipped {seed}\\n')
else:
    j.parent.mkdir(parents=True, exist_ok=True)
    j.write_text('{"end_reason": "stall"}')
    log.open('a').write(f'ran {seed}\\n')
'''


def _session(tmp_path):
    repo = tmp_path / 'repo'
    (repo / 'bench').mkdir(parents=True)
    (repo / 'bench' / 'runner.py').write_text(RUNNER)
    tools = repo / 'sim' / 'isaac' / 'tools'
    tools.mkdir(parents=True)
    shutil.copy(ISAAC / 'tools' / 'gpu_session_d1_3.sh', tools)
    (tools / 'judge_run.py').write_text('import sys; sys.exit(1)\n')       # every run "not passed": marked anyway
    ws = tmp_path / 'ws'
    (ws / 'install').mkdir(parents=True)
    (ws / 'install' / 'setup.bash').write_text('')
    (tmp_path / 'ros.bash').write_text('')
    out = tmp_path / 'out'
    (out / '.done').mkdir(parents=True)
    (out / '.done' / 'build').write_text('x')
    env = dict(os.environ, REPO=str(repo), WS=str(ws), ROS_SETUP=str(tmp_path / 'ros.bash'), SEEDS='7', PAR='')
    return repo, out, env


def _run(repo, out, env):
    subprocess.run(['bash', str(repo / 'sim' / 'isaac' / 'tools' / 'gpu_session_d1_3.sh'), str(out)],
                   env=env, cwd=repo, capture_output=True, text=True, timeout=60)


def test_failed_run_is_marked_and_a_cleared_marker_reruns(tmp_path):
    repo, out, env = _session(tmp_path)
    _run(repo, out, env)
    assert (out / '.done' / 'run_7').exists()                              # not passed, still marked
    _run(repo, out, env)                                                   # marker set: nothing runs
    assert (repo / 'runner_calls.txt').read_text().split('\n')[:-1] == ['ran 7']
    (out / '.done' / 'run_7').unlink()                                     # the operator asks for a rerun
    _run(repo, out, env)
    assert (repo / 'runner_calls.txt').read_text().split('\n')[:-1] == ['ran 7', 'ran 7']   # not "skipped 7"
    prev = list((repo / 'results' / 'runs').glob('d1_3_dev_s7.json.prev_*'))
    assert len(prev) == 1                                                  # the earlier result kept apart


def test_dev_runs_use_b5_single_components(tmp_path):
    """b5_single ran ground-truth localization; bench.yaml's default is ekf (2026-11-25 dev runs: ekf by mistake)."""
    import json
    repo, out, env = _session(tmp_path)
    _run(repo, out, env)
    assert (repo / 'components.txt').read_text() == 'localization=ground_truth'
    ref = json.loads((ISAAC.parents[1] / 'results' / 'runs' / 'b5_single_s0.json').read_text())['components']
    assert ref['localization'] == 'ground_truth'
