"""ROS node scripts installed with install(PROGRAMS) are executable in git.

GPU session D1-1 (2026-11-23): the host builds with `colcon build --symlink-install`, so
lib/sim_bridge_isaac/*.py are symlinks to the sources; the three Isaac nodes were 100644 and
`ros2 launch` reported "executable 'isaac_ground_truth.py' not found". The Jazzy container test
builds without --symlink-install (install(PROGRAMS) copies and sets +x), so it didn't see this.
"""

import re
import subprocess

import pytest

from conftest import ISAAC

REPO = ISAAC.parents[1]


def _programs():
    out = []
    for cm in sorted((REPO / 'packages').glob('*/CMakeLists.txt')):
        text = cm.read_text()
        if re.search(r'file\(GLOB\s+\w+\s+\$\{CMAKE_CURRENT_SOURCE_DIR\}/scripts/\*\.py\)', text) and 'install(PROGRAMS' in text:
            out += sorted((cm.parent / 'scripts').glob('*.py'))
    return out


def test_found_isaac_scripts():
    assert any(p.name == 'isaac_ground_truth.py' for p in _programs())


@pytest.mark.parametrize('script', _programs(), ids=lambda p: f'{p.parent.parent.name}/{p.name}')
def test_executable_in_git(script):
    rel = script.relative_to(REPO)
    mode = subprocess.run(['git', 'ls-files', '-s', str(rel)], cwd=REPO, capture_output=True, text=True).stdout.split()
    if not mode:
        pytest.skip(f'{rel} not tracked')
    assert mode[0] == '100755', f'{rel} is {mode[0]}: chmod +x (symlink-install keeps the source mode)'
    assert script.read_text().startswith('#!'), f'{rel}: no shebang'
