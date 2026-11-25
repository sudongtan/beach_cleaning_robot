"""gpu_session_probes.sh control flow (D1_probes.md §1.1): bottom-up, stop at the first FAIL, passed probes marked
and skipped on a rerun, CONTINUE=1 runs on. Stub judge and stub session scripts (no Isaac)."""

import os
import shutil
import subprocess

from conftest import ISAAC

JUDGE = '''import sys, pathlib
p = sys.argv[1]
pathlib.Path(sys.argv[2], 'judged.txt').open('a').write(p + '\\n')
sys.exit(0 if p not in pathlib.Path(sys.argv[2], 'fail.txt').read_text().split() else 1)
'''


def _repo(tmp_path, fail):
    repo = tmp_path / 'repo'
    tools = repo / 'sim' / 'isaac' / 'tools'
    tools.mkdir(parents=True)
    shutil.copy(ISAAC / 'tools' / 'gpu_session_probes.sh', tools)
    (tools / 'probe_session.py').write_text(JUDGE)
    for s in ('gpu_session_d1.sh', 'gpu_session_d1_2.sh'):
        (tools / s).write_text('echo "$0 $@ PROBE_RUNS=${PROBE_RUNS-} VARIANTS=${VARIANTS-}" >> "$OUT_LOG"\n')
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'fail.txt').write_text(' '.join(fail))
    env = dict(os.environ, REPO=str(repo), ISAAC_PYTHON='true', OUT_LOG=str(tmp_path / 'calls.log'),
               PROBES='p0,p2,p3,p4,p5,p6')
    return repo, out, env


def _run(repo, out, env):
    subprocess.run(['bash', str(repo / 'sim' / 'isaac' / 'tools' / 'gpu_session_probes.sh'), str(out)],
                   env=env, cwd=repo, capture_output=True, text=True, timeout=60)
    judged = (out / 'judged.txt').read_text().split()
    (out / 'judged.txt').unlink()
    return judged


def test_stops_at_first_fail_and_resumes(tmp_path):
    repo, out, env = _repo(tmp_path, fail=['p3'])
    assert _run(repo, out, env) == ['p0', 'p2', 'p3']                    # stopped at P3
    assert sorted(p.name for p in (out / '.done').iterdir()) == ['p0', 'p2']
    calls = (tmp_path / 'calls.log').read_text()
    assert 'arm_chain=arm=' in calls and 'hold_base_m' in calls          # P3 ran with the held base
    (out / 'fail.txt').write_text('')                                    # "fixed"
    assert _run(repo, out, env) == ['p3', 'p4', 'p5', 'p6']              # passed probes skipped
    assert "policy_rate_hz\":100" in (tmp_path / 'calls.log').read_text()  # P4's walk at Gazebo's c7 rate


def test_continue_runs_on(tmp_path):
    repo, out, env = _repo(tmp_path, fail=['p2'])
    env['CONTINUE'] = '1'
    assert _run(repo, out, env) == ['p0', 'p2', 'p3', 'p4', 'p5', 'p6']
    assert not (out / '.done' / 'p2').exists()
