"""The Isaac app's shell command for isaac.launch.py (pure Python, Mac-tested).

GPU session D1-1 (2026-11-23): the command was `env ... exec python.sh ...`; `env` can't run the shell
builtin `exec` ("env: 'exec': No such file or directory", exit 127) with isaac_ros_env:=bundled. The
container launch test ran only `system` (empty prefix). Now `exec env ... python.sh ...`.
"""

import os
import shlex


def app_env_prefix(ros_env, environ=None):
    """`env ...` for the Isaac app's process (D1-1 tries both; the app records the ROS libraries it loaded).

    system:  the launch shell's environment (system Jazzy sourced): Isaac's python.sh keeps an existing ROS
             environment (6.2 docs), so Isaac's ROS 2 bridge uses /opt/ros/jazzy.
    bundled: no ROS_DISTRO / PYTHONPATH, so python.sh sets up Isaac's own Jazzy build (the one its in-process
             controller manager is linked against); AMENT_PREFIX_PATH and the library path keep our workspace,
             /opt/ros/jazzy and libtorch reachable for pluginlib and the controller plugins."""
    if ros_env not in ('bundled', 'system'):
        raise ValueError(f'isaac_ros_env:={ros_env}: bundled | system')
    if ros_env == 'system':
        return ''
    environ = os.environ if environ is None else environ
    torch = os.path.join(environ.get('Torch_DIR', '/workspace/libtorch'), 'lib')
    ld = ':'.join(p for p in [environ.get('LD_LIBRARY_PATH', ''), torch] if p)
    return ('env -u ROS_DISTRO -u ROS_VERSION -u ROS_PYTHON_VERSION -u PYTHONPATH '
            f'AMENT_PREFIX_PATH={shlex.quote(environ.get("AMENT_PREFIX_PATH", ""))} '
            f'LD_LIBRARY_PATH={shlex.quote(ld)} ')


def app_command(py, repo, seed, robot_usd, scene, stage, mode, out_dir, ros_env, environ=None):
    """['bash', '-c', ...]: build the stage, then exec the app (both with the chosen ROS environment)."""
    env = app_env_prefix(ros_env, environ)
    def q(v):
        return shlex.quote(str(v))
    build = (f'{env}{q(py)} {q(os.path.join(repo, "sim/isaac/d1_stage.py"))} --seed {int(seed)} '
             f'--robot {q(str(robot_usd))} --manifest {q(str(scene))} --out {q(str(stage))} --mode {q(mode)}')
    run = f'exec {env}{q(py)} {q(os.path.join(repo, "sim/isaac/isaac_app.py"))} --stage {q(str(stage))} --out {q(str(out_dir))}'
    return ['bash', '-c', f'{build} && {run}']
