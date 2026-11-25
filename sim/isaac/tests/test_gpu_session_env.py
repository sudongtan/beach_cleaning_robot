"""gpu_session.sh takes the Isaac flags from PID 1's environment when the ssh shell lacks them
(GPU session 1, 2026-11-13: vast.ai ssh shells don't inherit the container's --env)."""

import os
import subprocess

from conftest import ISAAC

SCRIPT = ISAAC / 'tools' / 'gpu_session.sh'
KEYS = ('ACCEPT_EULA', 'PRIVACY_CONSENT', 'OMNI_KIT_ALLOW_ROOT', 'NVIDIA_DRIVER_CAPABILITIES')


def _run(tmp_path, environ, shell_env):
    f = tmp_path / 'environ'
    f.write_bytes(b'\0'.join(f'{k}={v}'.encode() for k, v in environ.items()) + b'\0')
    env = {k: v for k, v in os.environ.items() if k not in KEYS}
    env.update(shell_env, INIT_ENVIRON=str(f), ENV_ONLY='1')
    out = subprocess.run(['bash', str(SCRIPT), 'x', '0'], env=env, capture_output=True, text=True, check=True)
    return dict(line.split('=', 1) for line in out.stdout.split())


def test_flags_taken_from_pid1(tmp_path):
    got = _run(tmp_path, {'ACCEPT_EULA': 'Y', 'PRIVACY_CONSENT': 'Y', 'OMNI_KIT_ALLOW_ROOT': '1',
                          'NVIDIA_DRIVER_CAPABILITIES': 'all', 'OTHER': 'no'}, {})
    assert got == {'ACCEPT_EULA': 'Y', 'PRIVACY_CONSENT': 'Y', 'OMNI_KIT_ALLOW_ROOT': '1',
                   'NVIDIA_DRIVER_CAPABILITIES': 'all'}


def test_shell_values_win_and_nothing_invented(tmp_path):
    got = _run(tmp_path, {'NVIDIA_DRIVER_CAPABILITIES': 'all'}, {'NVIDIA_DRIVER_CAPABILITIES': 'graphics'})
    assert got == {'NVIDIA_DRIVER_CAPABILITIES': 'graphics'}     # no EULA unless the instance had it


def test_d1_session_scripts_export_the_laptop_dir():
    """2026-11-25 step C: gpu_session_d1_3.sh left BEACH_D0_LAPTOP_DIR unset, the stage looked in
    /root/d0_from_laptop and every run failed at start-up. Every D1 GPU script exports it (default on the host)."""
    for name in ('gpu_session_d1.sh', 'gpu_session_d1_2.sh', 'gpu_session_d1_3.sh', 'parallel_rtf.sh'):
        text = (ISAAC / 'tools' / name).read_text()
        assert 'export BEACH_D0_LAPTOP_DIR=${BEACH_D0_LAPTOP_DIR:-/workspace/d0_from_laptop}' in text, name


def test_d1_3_exports_laptop_dir_to_children(tmp_path):
    """The exported default reaches a child process (what the bench runner / launch see)."""
    script = ISAAC / 'tools' / 'gpu_session_d1_3.sh'
    head = []
    for line in script.read_text().splitlines():
        head.append(line)
        if line.startswith('export BEACH_D0_LAPTOP_DIR'):
            break
    probe = tmp_path / 'probe.sh'
    probe.write_text('\n'.join(head) + '\nbash -c \'echo "$BEACH_D0_LAPTOP_DIR"\'\n')
    env = {k: v for k, v in os.environ.items() if k != 'BEACH_D0_LAPTOP_DIR'}
    out = subprocess.run(['bash', str(probe)], env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == '/workspace/d0_from_laptop'
