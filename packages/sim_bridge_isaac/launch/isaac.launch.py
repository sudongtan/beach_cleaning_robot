"""Isaac Sim 6.2 bridge (D1): the Isaac app (stage, physics, in-process controllers, bridge loop) and the
ROS-side nodes, with the same topics as sim_bridge_gazebo (notes/architecture.md, D1 brief §3).

  ros2 launch sim_bridge_isaac isaac.launch.py scene:=<scene_N.manifest.yaml> [locomotion:=legubiao_robot_lab]
      [robot_usd:=/workspace/d1/robot/beach_robot.usd] [run_dir:=/workspace/d1/runs/<seed>] [mode:=chain|drive]

Same arguments as gazebo.launch.py, so bringup's sim.launch.py can pass the same set (world / headless /
basket_load_kg are accepted; Isaac always runs headless and needs a scene). Order, as Gazebo's:
1. the run stage (d1_stage.py, under Isaac's python: pxr) and then the app (isaac_app.py), one process;
   the app waits for the attach server before stepping (Gazebo: the paused world);
2. robot_state_publisher (beach_description's xacro: the frames Gazebo's robot has), ground truth
   (Gazebo's code, isaac_ground_truth.py), attach server, GNSS;
3. spawners, chained like Gazebo's: broadcasters -> isaac_pd_chain -> the leg controller (Gazebo's remaps)
   -> arm + gripper. They wait for the in-process controller manager's services.
The launch ends when the app ends (Gazebo: on_exit_shutdown).

Environment: ISAAC_PYTHON (default /isaac-sim/python.sh), BEACH_D0_LAPTOP_DIR (the robot URDF; D0).
"""
import importlib.util
import os

import xacro
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess, OpaqueFunction,
                            RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch_ros.actions import Node

from sim_bridge_isaac import controllers_config as cc
from sim_bridge_isaac import kinematics as kin

SHARE = get_package_share_directory('sim_bridge_isaac')


def gazebo_launch_module():
    """sim_bridge_gazebo's launch file as a module: its spawner() and LEG_CONTROLLER_REMAPS (no gz imports)."""
    path = os.path.join(get_package_share_directory('sim_bridge_gazebo'), 'launch', 'gazebo.launch.py')
    spec = importlib.util.spec_from_file_location('gazebo_launch', path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def repo_root():
    """The source tree (sim/isaac/ runs from it under Isaac's python): the symlinked repo in the workspace."""
    env = os.environ.get('BEACH_REPO')
    if env:
        return env
    here = os.path.realpath(os.path.join(get_package_share_directory('sim_bridge_isaac'), 'package.xml'))
    return os.path.dirname(os.path.dirname(os.path.dirname(here)))   # <repo>/packages/sim_bridge_isaac


def app_env_prefix(ros_env):
    """`env ...` for the Isaac app's process (D1-1 tries both; the app records the ROS libraries it loaded).

    system:  the launch shell's environment (system Jazzy sourced): Isaac's python.sh keeps an existing ROS
             environment (6.2 docs), so Isaac's ROS 2 bridge uses /opt/ros/jazzy.
    bundled: no ROS_DISTRO / PYTHONPATH, so python.sh sets up Isaac's own Jazzy build (the one its in-process
             controller manager is linked against); AMENT_PREFIX_PATH and the library path keep our workspace,
             /opt/ros/jazzy and libtorch reachable for pluginlib and the controller plugins."""
    if ros_env == 'system':
        return ''
    torch = os.path.join(os.environ.get('Torch_DIR', '/workspace/libtorch'), 'lib')
    ld = ':'.join(p for p in [os.environ.get('LD_LIBRARY_PATH', ''), torch] if p)
    return (f'env -u ROS_DISTRO -u ROS_VERSION -u ROS_PYTHON_VERSION -u PYTHONPATH '
            f'AMENT_PREFIX_PATH="{os.environ.get("AMENT_PREFIX_PATH", "")}" LD_LIBRARY_PATH="{ld}" ')


def launch_setup(context):
    cfg = context.launch_configurations
    scene = cfg['scene']
    if not scene:
        raise RuntimeError('sim:=isaac needs scene:= (a scene manifest; Isaac has no empty-world mode)')
    with open(scene) as f:
        manifest = yaml.safe_load(f)
    variant = manifest.get('variant', 'custom')
    if cfg['variant'] and cfg['variant'] != variant:
        raise RuntimeError(f"variant:={cfg['variant']} but the scene manifest was built for {variant!r}")
    loco = cfg['locomotion']
    if loco not in cc.LEG_CONTROLLERS:
        raise RuntimeError(f'locomotion:={loco} not available in Isaac ({", ".join(cc.LEG_CONTROLLERS)})')
    with open(os.path.join(SHARE, 'config', 'bridge.yaml')) as f:
        bridge = yaml.safe_load(f)
    if cfg['mode']:
        bridge['controllers']['mode'] = cfg['mode']
    seed = int(manifest['seed'])
    run_dir = cfg['run_dir'] or f'/workspace/d1/runs/seed_{seed}'
    os.makedirs(run_dir, exist_ok=True)
    repo = repo_root()
    py = os.environ.get('ISAAC_PYTHON', '/isaac-sim/python.sh')
    stage = os.path.join(run_dir, f'd1_{seed}.usda')
    ros_env = cfg['isaac_ros_env']
    if ros_env not in ('bundled', 'system'):
        raise RuntimeError(f'isaac_ros_env:={ros_env}: bundled | system')
    app = ExecuteProcess(
        cmd=['bash', '-c',
             f'{app_env_prefix(ros_env)}"{py}" "{repo}/sim/isaac/d1_stage.py" --seed {seed} --robot "{cfg["robot_usd"]}" '
             f'--manifest "{scene}" --out "{stage}" --mode {bridge["controllers"]["mode"]} && '
             f'{app_env_prefix(ros_env)}exec "{py}" "{repo}/sim/isaac/isaac_app.py" --stage "{stage}" --out "{run_dir}/app"'],
        name='isaac_app', output='screen')

    urdf = xacro.process_file(
        os.path.join(get_package_share_directory('beach_description'), 'urdf', 'beach_robot.urdf.xacro'),
        mappings={'basket_load_kg': cfg['basket_load_kg'], 'variant': variant}).toxml()
    gnss_offset = [float(v) for v in kin.urdf_fixed_transform(urdf, 'base_link', bridge['gnss']['frame'])[:3, 3]]
    gt = bridge['ground_truth']
    att = bridge['attach']
    gz = gazebo_launch_module()
    order = cc.spawn_order(bridge, loco)
    spawners = [gz.spawner(*order[0]), gz.spawner(*order[1]),
                gz.spawner(*order[2], ros_args=gz.LEG_CONTROLLER_REMAPS), gz.spawner(*order[3])]
    chain = [RegisterEventHandler(OnProcessExit(target_action=a, on_exit=[b]))
             for a, b in zip(spawners, spawners[1:])]
    return [
        app,
        RegisterEventHandler(OnProcessExit(target_action=app, on_exit=[EmitEvent(event=Shutdown(
            reason='isaac_app exited'))])),
        Node(package='robot_state_publisher', executable='robot_state_publisher', output='screen',
             parameters=[{'robot_description': urdf, 'use_sim_time': True}]),     # as Gazebo's
        # like Gazebo's: stamps from the messages, no 1 kHz /clock
        Node(package='sim_bridge_isaac', executable='isaac_ground_truth.py', output='screen',
             parameters=[{'manifest': scene, 'objects_rate_hz': float(gt['objects_hz']),
                          'people_rate_hz': float(gt['people_hz']), 'robot_pose_topic': gt['pose_topic'],
                          'item_poses_topic': gt['item_poses_topic']}]),
        Node(package='sim_bridge_isaac', executable='isaac_attach_server.py', output='screen',
             parameters=[{'manifest': scene, 'command_topic': att['command_topic'],
                          'state_topic': att['state_topic'], 'confirm_timeout_s': float(att['confirm_timeout_s'])}]),
        Node(package='sim_bridge_isaac', executable='isaac_gnss.py', output='screen',
             parameters=[{'sensors_file': os.path.join(repo, 'config', 'sensors.yaml'),
                          'scenes_file': os.path.join(repo, 'bench', 'scenes.yaml'), 'seed': seed,
                          'gnss_offset_xyz': gnss_offset, 'frame': bridge['gnss']['frame'],
                          'topic': bridge['gnss']['raw_topic']}]),
        spawners[0],
        *chain,
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('scene', default_value='', description='scene manifest (sim/gazebo/load_scene.py)'),
        DeclareLaunchArgument('world', default_value='empty', description='ignored (Isaac needs a scene)'),
        DeclareLaunchArgument('headless', default_value='true', description='ignored (always headless)'),
        DeclareLaunchArgument('basket_load_kg', default_value='0.0'),
        DeclareLaunchArgument('variant', default_value='', description='empty = from the manifest'),
        DeclareLaunchArgument('locomotion', default_value='legubiao_robot_lab'),
        DeclareLaunchArgument('robot_usd', default_value='/workspace/d1/robot/beach_robot.usd',
                              description='the imported robot (import_robot.py)'),
        DeclareLaunchArgument('run_dir', default_value='', description='default /workspace/d1/runs/seed_<N>'),
        DeclareLaunchArgument('mode', default_value='', description='chain | drive (default bridge.yaml)'),
        DeclareLaunchArgument('isaac_ros_env', default_value='bundled',
                              description="the Isaac app's ROS 2 libraries: bundled (Isaac's Jazzy build) | system"),
        OpaqueFunction(function=launch_setup),
    ])
