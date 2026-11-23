"""No bare `wait` in a host script that logs through `exec > >(tee ...)`.

GPU session D1-1 (2026-11-23): step 4 ran three pick runs in the background and then `wait`ed. Bash
>= 5.1 also waits for the last process substitution, the `tee` that never exits while the script
runs, so the session hung after the three runs ended. Wait on the job PIDs instead.
"""

import re
import shutil
import subprocess

import pytest

from conftest import ISAAC

TOOLS = ISAAC / 'tools'
TEE_SCRIPTS = sorted(p for p in TOOLS.glob('*.sh') if 'exec > >(tee' in p.read_text())
BARE_WAIT = re.compile(r'^\s*wait\s*(#.*)?$|[;&]\s*wait\s*(;|$)', re.M)


def test_there_are_tee_scripts():
    assert any(p.name == 'gpu_session_d1.sh' for p in TEE_SCRIPTS)


@pytest.mark.parametrize('script', TEE_SCRIPTS, ids=lambda p: p.name)
def test_no_bare_wait(script):
    bad = [m.group(0).strip() for m in BARE_WAIT.finditer(script.read_text())]
    assert not bad, f'{script.name}: bare wait blocks on the tee process substitution (bash >= 5.1)'


def _bash51():
    for b in ('bash', '/opt/homebrew/bin/bash', '/usr/local/bin/bash'):
        exe = shutil.which(b)
        if not exe:
            continue
        v = subprocess.run([exe, '-c', 'echo ${BASH_VERSINFO[0]} ${BASH_VERSINFO[1]}'],
                           capture_output=True, text=True).stdout.split()
        if v and (int(v[0]), int(v[1])) >= (5, 1):
            return exe
    return None


@pytest.mark.skipif(_bash51() is None, reason='needs bash >= 5.1 (the Mac has 3.2; run in the Jazzy container)')
def test_pid_wait_returns_under_tee(tmp_path):
    """The pattern the scripts use returns; a bare wait would hit the timeout."""
    script = tmp_path / 's.sh'
    script.write_text(f'exec > >(tee -a {tmp_path}/log) 2>&1\n'
                      'pids=(); for i in 1 2 3; do sleep 0.1 & pids+=($!); done\n'
                      'wait "${pids[@]}"; echo done\n')
    out = subprocess.run([_bash51(), str(script)], capture_output=True, text=True, timeout=10)
    assert 'done' in out.stdout
