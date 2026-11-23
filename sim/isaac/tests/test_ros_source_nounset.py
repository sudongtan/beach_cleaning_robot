"""ROS setup files are sourced with nounset off.

GPU session D1-1 (2026-11-23): gpu_session_d1.sh runs with `set -u`; step 8's subshell sourced
/opt/ros/jazzy/setup.bash, which reads AMENT_TRACE_SETUP_FILES unset and died ("unbound variable"),
so neither controller check started. Reproduced in the Jazzy container.
"""

import os
import re
import subprocess
from pathlib import Path

import pytest

from conftest import ISAAC

NOUNSET = re.compile(r'^set -[a-z]*u', re.M)
SOURCE = re.compile(r'(source|\.)\s+(/opt/ros/\S+/setup\.bash|"\$WS/install/setup\.bash")')
SCRIPTS = sorted(p for p in (ISAAC / 'tools').glob('*.sh') if NOUNSET.search(p.read_text()))


@pytest.mark.parametrize('script', SCRIPTS, ids=lambda p: p.name)
def test_set_plus_u_before_ros_source(script):
    lines = script.read_text().splitlines()
    bad = []
    for i, line in enumerate(lines):
        m = SOURCE.search(line)
        if m and 'set +u' not in line[:m.start()] and 'set +u' not in (lines[i - 1] if i else ''):
            bad.append(f'{script.name}:{i + 1}: {line.strip()}')
    assert not bad, 'ROS setup.bash sourced under set -u: ' + '; '.join(bad)


def test_d1_session_is_covered():
    assert any(p.name == 'gpu_session_d1.sh' for p in SCRIPTS)


@pytest.mark.skipif(not Path('/opt/ros/jazzy/setup.bash').exists(), reason='needs ROS Jazzy (Jazzy container)')
def test_jazzy_setup_needs_nounset_off():
    run = lambda body: subprocess.run(['bash', '-c', body], capture_output=True, text=True,
                                      env={k: v for k, v in os.environ.items() if not k.startswith('AMENT')})
    assert run('set -u; source /opt/ros/jazzy/setup.bash').returncode != 0      # the D1-1 failure
    assert run('set -u; ( set +u; source /opt/ros/jazzy/setup.bash && echo ok )').stdout.strip() == 'ok'


def test_controller_check_marks_only_with_output():
    """D1-1: the failed step 8 still left its markers (and controllers.txt can hold only the CLI's error), so a rerun would have skipped it."""
    body = (ISAAC / 'tools' / 'gpu_session_d1.sh').read_text().split('controller_check() {', 1)[1].split('\n}\n', 1)[0]
    import subprocess
    marks = [line.strip() for line in body.splitlines() if 'mark "controllers_$env"' in line]
    assert len(marks) == 1
    i = body.index("grep -qE '^[a-z_]+ +[A-Za-z_/]+ +active'")
    rule = body[i:body.index('&& mark "controllers_$env"', i)] + '&& echo MARK'
    rule = rule.replace('\\\n', ' ')

    def marked(text, tmp):
        f = tmp / 'controllers.txt'
        f.write_text(text)
        return subprocess.run(['bash', '-c', rule.replace('"$dir/controllers.txt"', str(f))],
                              capture_output=True, text=True).stdout.strip() == 'MARK'

    import tempfile
    from pathlib import Path
    tmp = Path(tempfile.mkdtemp())
    ok = 'arm_controller  joint_trajectory_controller/JointTrajectoryController  active\nisaac_pd_chain  sim_bridge_isaac/IsaacPdChain  active\n'
    part = ('joint_state_broadcaster joint_state_broadcaster/JointStateBroadcaster active\n'
            'rl_robot_lab_controller rl_quadruped_controller/LeggedGymController unconfigured\n')
    assert marked(ok, tmp)
    assert not marked(part, tmp)                                  # D1-1 12:28: two broadcasters active
    assert not marked('waiting for service /controller_manager/list_controllers\n', tmp)
