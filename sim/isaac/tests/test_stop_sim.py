"""sim/isaac/tools/stop_sim.sh: kills the run's processes by PID, spares everything else, and prints
`remaining: N` last (bench/runner.py's contract with sim/gazebo/tools/stop_sim.sh)."""

import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'tools' / 'stop_sim.sh'


def fake(argv0, *args):
    """A sleeping process whose command line reads like `argv0 args...` (bash exec -a)."""
    cmd = 'exec -a "$0" sleep 300'
    return subprocess.Popen(['bash', '-c', cmd, ' '.join((argv0,) + args)], start_new_session=True)


def alive(p):
    return p.poll() is None


@pytest.fixture
def env(tmp_path):
    return dict(os.environ, STOP_SIM_WS=str(tmp_path / 'ws' / 'install'), STOP_SIM_ISAAC=str(tmp_path / 'isaac-sim'))


def test_contract(env, tmp_path):
    ws, isaac = env['STOP_SIM_WS'], env['STOP_SIM_ISAAC']
    run = [fake(f'{isaac}/kit/python/bin/python3', '/workspace/beach/sim/isaac/isaac_app.py', '--scene', 'x'),
           fake('/usr/bin/python3', '/opt/ros/jazzy/bin/ros2', 'launch', 'bringup', 'sim.launch.py'),
           fake('/opt/ros/jazzy/lib/nav2_controller/controller_server'),
           fake('/opt/ros/jazzy/lib/robot_state_publisher/robot_state_publisher'),
           fake('/usr/bin/python3', f'{ws}/task/lib/task/task_node'),
           fake(f'{ws}/safety/lib/safety/supervisor')]
    keep = [fake('/usr/bin/python3', 'bench/runner.py', '--sim', 'isaac'),         # the runner itself
            fake('/usr/bin/python3', 'bench/watch.py', 'log'),
            fake(f'{isaac}/kit/python/bin/python3', 'sim/isaac/render_check.py')]   # not the app
    time.sleep(0.5)
    try:
        out = subprocess.run(['bash', str(SCRIPT)], env=env, capture_output=True, text=True, timeout=60).stdout
        assert out.strip().splitlines()[-1] == 'remaining: 0'
        time.sleep(0.3)
        assert not any(alive(p) for p in run), [p.args for p in run if alive(p)]
        assert all(alive(p) for p in keep)
    finally:
        for p in run + keep:
            if alive(p):
                p.kill()


def test_nothing_running(env):
    out = subprocess.run(['bash', str(SCRIPT)], env=env, capture_output=True, text=True, timeout=60).stdout
    assert out.strip() == 'remaining: 0'


@pytest.mark.skipif(shutil.which('shellcheck') is None, reason='shellcheck not installed')
def test_shellcheck():
    r = subprocess.run(['shellcheck', '-S', 'warning', str(SCRIPT)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout


@pytest.mark.skipif(not Path('/proc/self/environ').exists(), reason='needs /proc (Linux: the GPU host, Jazzy container)')
def test_domain_scope_spares_other_stacks(env):
    """D1-3: 2-3 stacks run in parallel, each with its own ROS_DOMAIN_ID; STOP_SIM_DOMAIN stops only that one."""
    ws = env['STOP_SIM_WS']

    def in_domain(d, *argv):
        return subprocess.Popen(['bash', '-c', 'exec -a "$0" sleep 300', ' '.join(argv)], start_new_session=True,
                                env=dict(os.environ, ROS_DOMAIN_ID=str(d)))
    mine = [in_domain(81, f'{ws}/safety/lib/safety/supervisor'),
            in_domain(81, '/usr/bin/python3', '/opt/ros/jazzy/bin/ros2', 'launch', 'bringup', 'sim.launch.py')]
    other = [in_domain(82, f'{ws}/safety/lib/safety/supervisor'),
             in_domain(82, '/usr/bin/python3', '/opt/ros/jazzy/bin/ros2', 'launch', 'bringup', 'sim.launch.py')]
    time.sleep(0.5)
    try:
        out = subprocess.run(['bash', str(SCRIPT)], env=dict(env, STOP_SIM_DOMAIN='81'), capture_output=True,
                             text=True, timeout=60).stdout
        assert out.strip().splitlines()[-1] == 'remaining: 0'
        time.sleep(0.3)
        assert not any(alive(p) for p in mine) and all(alive(p) for p in other)
    finally:
        for p in mine + other:
            if alive(p):
                p.kill()


def test_parallel_rtf_staggers_the_starts():
    """2026-11-25: two Isaac apps starting together needed 344 s, past the attach server's 240 s limit, and
    stack 2 never stepped. parallel_rtf.sh starts stack k+1 only once stack k steps."""
    text = (SCRIPT.parent / 'parallel_rtf.sh').read_text()
    loop = text[text.index('for k in $(seq "$N"); do\n    start "$k"'):]
    loop = loop[:loop.index('\ndone\n')]
    assert 'isaac_app: stepping' in loop and 'sleep 5' in loop        # waits inside the start loop
    assert 'for k in $(seq "$N"); do start "$k"; done' not in text     # no all-at-once start
