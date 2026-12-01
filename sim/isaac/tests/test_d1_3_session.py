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
    shutil.copy(ISAAC.parents[1] / 'bench' / 'bench.yaml', repo / 'bench')   # the session reads the runner's domain
    tools = repo / 'sim' / 'isaac' / 'tools'
    tools.mkdir(parents=True)
    shutil.copy(ISAAC / 'tools' / 'gpu_session_d1_3.sh', tools)
    (tools / 'judge_run.py').write_text('import sys; sys.exit(1)\n')       # every run "not passed": marked anyway
    (tools / 'parallel_rtf.sh').write_text('echo "par $1" >> "$REPO/par_calls.txt"\n')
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


# --- health gate (D1_demo.md §3.2, D1_probes.md §1.4) --------------------------------------------------------
# A stub runner that behaves like bench/runner.py in time: creates its log dir, stands up, runs ~20 s, then
# writes the run JSON. The stub health check reports its domain and passes or fails per STUB_HEALTH.
# The stub runner blocks on a FIFO until the stub health check has run (and passed), instead of sleeping: a sleeping
# background framework Python on macOS can be App-Napped (a 20 s sleep loop took 16 min, 2026-12-01).
SLOW_RUNNER = '''import os, sys, pathlib, datetime
a = sys.argv
seed, row = a[a.index('--seeds') + 1], a[a.index('--row') + 1]
d = pathlib.Path('results/bench') / row / f'{row}_s{seed}_{datetime.datetime.now(datetime.timezone.utc):%Y%m%dT%H%M%SZ}'
d.mkdir(parents=True)
(d / 'launch.log').write_text('isaac_app: stepping\\n[task] stand-up done\\n')
if os.environ.get('STUB_RUNNER_WAIT', '1') == '1':
    open(os.environ['STUB_FIFO']).read()          # blocks until the health check passes (or the runner is killed)
j = pathlib.Path('results/runs') / f'{row}_s{seed}.json'
j.parent.mkdir(parents=True, exist_ok=True)
j.write_text('{"end_reason": "sim_cap"}')
'''
HEALTH = '''import os, sys, pathlib
pathlib.Path('health_domain.txt').write_text(os.environ.get('ROS_DOMAIN_ID', '') + ' ' + sys.argv[sys.argv.index('--log') + 1])
ok = os.environ.get('STUB_HEALTH', '0') == '0'
print('HEALTH ' + ('PASS' if ok else 'FAIL') + ' {}')
if ok:
    open(os.environ['STUB_FIFO'], 'w').write('go')   # lets the stub runner finish its run
sys.exit(0 if ok else 1)
'''
STOP = '''#!/bin/bash
echo stopped >> "$(dirname "$0")/../../../stop_calls.txt"
echo "remaining: 0"
'''


def _gate_session(tmp_path, health):
    repo, out, env = _session(tmp_path)
    (repo / 'bench' / 'runner.py').write_text(SLOW_RUNNER)
    (repo / 'bench' / 'bench.yaml').write_text('bench:\n  env:\n    ROS_DOMAIN_ID: "75"\n')
    tools = repo / 'sim' / 'isaac' / 'tools'
    (tools / 'health_check.py').write_text(HEALTH)
    (tools / 'stop_sim.sh').write_text(STOP)
    (tools / 'judge_run.py').write_text('import sys; sys.exit(0)\n')
    fifo = tmp_path / 'go.fifo'
    os.mkfifo(fifo)
    env.update(STUB_HEALTH=health, ROW='d1_demo_isaac', APP_RUNS=str(tmp_path / 'app_runs'), STUB_FIFO=str(fifo))
    shim = tmp_path / 'bin'                                               # the Mac has no GNU timeout (the host has)
    shim.mkdir()
    (shim / 'timeout').write_text('#!/bin/bash\nshift\nexec "$@"\n')
    (shim / 'timeout').chmod(0o755)
    env['PATH'] = f'{shim}:{env["PATH"]}'
    app = tmp_path / 'app_runs' / 'seed_7' / 'app'
    app.mkdir(parents=True)
    (app / 'result.json').write_text('{"sim_s": 12.0, "rtf": 0.143, "stopped_by": "signal 15"}')
    (app / 'status.json').write_text('{}')
    return repo, out, env


def _run_gate(repo, out, env):
    return subprocess.run(['bash', str(repo / 'sim' / 'isaac' / 'tools' / 'gpu_session_d1_3.sh'), str(out)],
                          env=env, cwd=repo, capture_output=True, text=True, timeout=120)


def test_health_fail_stops_the_run_and_the_session(tmp_path):
    import time
    repo, out, env = _gate_session(tmp_path, health='1')
    t0 = time.time()
    p = _run_gate(repo, out, env)
    assert p.returncode == 1
    assert time.time() - t0 < 60                                          # the runner was stopped (it never ends itself)
    assert not (repo / 'results' / 'runs' / 'd1_demo_isaac_s7.json').exists()
    assert (out / 'health_fail_7').exists() and not (out / '.done' / 'run_7').exists()   # a rerun redoes it
    assert (repo / 'stop_calls.txt').read_text().count('stopped') == 1
    domain, log = (repo / 'health_domain.txt').read_text().split(' ')
    assert domain == '75' and log.endswith('launch.log') and '/d1_demo_isaac_s7_' in log   # the runner's domain + log
    assert json_load(out / 'app_7' / 'result.json')['rtf'] == 0.143       # the app's numbers kept
    assert 'HEALTH FAIL' in (out / 'session.log').read_text()


def test_health_pass_lets_the_run_finish(tmp_path):
    repo, out, env = _gate_session(tmp_path, health='0')
    p = _run_gate(repo, out, env)
    assert p.returncode == 0, p.stdout + p.stderr
    assert json_load(repo / 'results' / 'runs' / 'd1_demo_isaac_s7.json')['end_reason'] == 'sim_cap'
    assert (out / '.done' / 'run_7').exists() and not (out / 'health_fail_7').exists()
    assert not (repo / 'stop_calls.txt').exists()
    assert 'app: sim_s 12.0 rtf 0.143' in (out / 'session.log').read_text()


def test_health_gate_off(tmp_path):
    repo, out, env = _gate_session(tmp_path, health='1')
    env.update(HEALTH='0', STUB_RUNNER_WAIT='0')
    assert _run_gate(repo, out, env).returncode == 0
    assert not (repo / 'health_domain.txt').exists()


def json_load(p):
    import json
    return json.loads(p.read_text())


def test_empty_par_means_no_parallel_step(tmp_path):
    """gpu_session_demo.sh passes PAR="" (2026-12-01 rehearsal: PAR=${PAR:-...} ran the 1-3 stack RTF step anyway)."""
    repo, out, env = _session(tmp_path)
    _run(repo, out, env)                                                  # env PAR=''
    assert not (repo / 'par_calls.txt').exists()
    repo2, out2, env2 = _session(tmp_path / 'b')
    env2.pop('PAR')
    _run(repo2, out2, env2)                                               # unset: the D1-3 default 1 2 3
    assert (repo2 / 'par_calls.txt').read_text().split('\n')[:-1] == ['par 1', 'par 2', 'par 3']
