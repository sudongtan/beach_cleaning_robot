"""isaac.launch.py's app command runs for both isaac_ros_env values (GPU session D1-1: with `bundled`
it was `env ... exec python.sh`, and env can't run the builtin exec: exit 127)."""

import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'packages' / 'sim_bridge_isaac'))
from sim_bridge_isaac import app_command as ac  # noqa: E402


@pytest.mark.parametrize('ros_env', ['bundled', 'system'])
def test_command_runs_and_execs_the_app(tmp_path, ros_env):
    py = tmp_path / 'py with space.sh'           # stub python.sh: logs its argv and the ROS variables it saw
    log = tmp_path / 'log'
    py.write_text(f'#!/bin/bash\necho "$$ ${{ROS_DISTRO:-unset}} ${{AMENT_PREFIX_PATH:-}} $*" >> "{log}"\n')
    py.chmod(py.stat().st_mode | stat.S_IXUSR)
    environ = {'AMENT_PREFIX_PATH': '/ws/install/a:/opt/ros/jazzy', 'LD_LIBRARY_PATH': '/x', 'Torch_DIR': '/t'}
    cmd = ac.app_command(py, '/repo', 101, '/d1/robot.usda', '/m.yaml', tmp_path / 'st.usda', 'chain',
                         tmp_path / 'app', ros_env, environ)
    env = dict(os.environ, ROS_DISTRO='jazzy', AMENT_PREFIX_PATH='/ws/install/a:/opt/ros/jazzy')
    r = subprocess.run(cmd + [], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    lines = log.read_text().splitlines()
    assert len(lines) == 2
    assert '/repo/sim/isaac/d1_stage.py --seed 101 --robot /d1/robot.usda' in lines[0]
    assert f'/repo/sim/isaac/isaac_app.py --stage {tmp_path}/st.usda --out {tmp_path}/app' in lines[1]
    distro = {'bundled': 'unset', 'system': 'jazzy'}[ros_env]
    assert all(line.split()[1] == distro for line in lines)
    assert all('/ws/install/a:/opt/ros/jazzy' in line for line in lines)


def test_bundled_prefix_execs_env_not_exec():
    cmd = ac.app_command('/isaac-sim/python.sh', '/r', 1, 'u', 's', 'o', 'chain', 'a', 'bundled', {})[2]
    assert 'exec env -u ROS_DISTRO' in cmd and 'env -u ROS_DISTRO -u ROS_VERSION -u ROS_PYTHON_VERSION -u PYTHONPATH AMENT_PREFIX_PATH=' in cmd
    assert ' exec /isaac' not in cmd.split('&&')[1].replace('exec env', '')


def test_unknown_env():
    with pytest.raises(ValueError):
        ac.app_env_prefix('nope')
