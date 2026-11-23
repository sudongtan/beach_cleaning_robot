"""setup_ros_host.sh APT_MIRROR: rewrites the deb822 Ubuntu sources (GPU session D1-1: archive.ubuntu.com
gave 15-45 kB/s from the vast.ai host, mirrors.edge.kernel.org ~470 kB/s)."""

import os
import subprocess

from conftest import ISAAC

SCRIPT = ISAAC / 'tools' / 'setup_ros_host.sh'
NOBLE = """Types: deb
URIs: http://archive.ubuntu.com/ubuntu/
Suites: noble noble-updates noble-backports
Components: main universe restricted multiverse
Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg

## Ubuntu security updates. Aside from URIs and Suites,
Types: deb
URIs: http://security.ubuntu.com/ubuntu/
Suites: noble-security
Components: main universe restricted multiverse
Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg
"""


def _run(tmp_path, mirror):
    src = tmp_path / 'ubuntu.sources'
    src.write_text(NOBLE)
    env = dict(os.environ, MIRROR_ONLY='1', APT_MIRROR=mirror, APT_SOURCES=str(src), STATE=str(tmp_path / 's'))
    r = subprocess.run(['bash', str(SCRIPT)], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr + r.stdout
    return src


def test_mirror_rewrites_both_uris(tmp_path):
    src = _run(tmp_path, 'http://mirrors.edge.kernel.org/ubuntu')
    uris = [line for line in src.read_text().splitlines() if line.startswith('URIs:')]
    assert uris == ['URIs: http://mirrors.edge.kernel.org/ubuntu/'] * 2
    assert (tmp_path / 'ubuntu.sources.orig').read_text() == NOBLE
    assert src.read_text() == (NOBLE.replace('http://archive.ubuntu.com/ubuntu/', 'http://mirrors.edge.kernel.org/ubuntu/')
                               .replace('http://security.ubuntu.com/ubuntu/', 'http://mirrors.edge.kernel.org/ubuntu/'))
    assert not (tmp_path / 's').exists()                    # MIRROR_ONLY does nothing else


def test_no_mirror_leaves_sources(tmp_path):
    src = _run(tmp_path, '')
    assert src.read_text() == NOBLE
    assert not (tmp_path / 'ubuntu.sources.orig').exists()
