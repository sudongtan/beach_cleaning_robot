"""Top-level simulation bring-up.

  ros2 launch bringup sim.launch.py sim:=gazebo world:=empty [headless:=false] [basket_load_kg:=0.0]
      [variant:=custom|stock]
  ros2 launch bringup sim.launch.py sim:=gazebo scene:=<scene_N.manifest.yaml>    (`make scene SEED=N`)
  ros2 launch bringup sim.launch.py sim:=gazebo scene:=<...> skeleton:=true        (`make run SEED=N`)

Starts the simulator bridge (world, robot, controllers) and the locomotion adapter
(/cmd_vel -> controller, controller odometry -> /leg_odom; the leg_odometry node for a
controller without odometry). sim:=gazebo | isaac (sim_bridge_isaac, D1: needs scene:=).
"""
import os

import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

SIMS = ('gazebo', 'isaac')
LOCOMOTION = {'gazebo': ('legubiao', 'legubiao_rl', 'legubiao_robot_lab', 'legubiao_tuned'),   # *_rl / *_robot_lab: learned policies
              'isaac': ('legubiao_robot_lab',)}   # D1: the row's controller only
SKELETON_COMPONENTS = ('localization', 'perception', 'classifier')   # passed on to skeleton.launch.py (C1)
CLOCK = '/sim/clock_throttled'   # 100 Hz sim-time clock for our nodes (sim_bridge_gazebo clock_throttle)


def launch_setup(context):
    cfg = context.launch_configurations
    sim, loco = cfg['sim'], cfg['locomotion']
    if sim not in SIMS:
        raise RuntimeError(f"sim:={sim} is not supported (available: {', '.join(SIMS)})")
    if loco not in LOCOMOTION[sim]:
        raise RuntimeError(f"locomotion:={loco} is not available for sim:={sim} ({', '.join(LOCOMOTION[sim])})")

    bridge = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory(f'sim_bridge_{sim}'), 'launch', f'{sim}.launch.py')),
        launch_arguments={k: cfg[k] for k in ('world', 'scene', 'headless', 'basket_load_kg', 'variant',
                                              'locomotion', 'wrist_ft')}.items())

    skeleton = cfg['skeleton'] == 'true'
    if skeleton and not cfg['scene']:
        raise RuntimeError('skeleton:=true needs scene:= (a scene manifest with its seed)')
    adapter = Node(
        package='locomotion', executable='legubiao_adapter', namespace='locomotion', output='screen',
        parameters=[os.path.join(get_package_share_directory('locomotion'), 'config', f'{loco}_adapter.yaml'),
                    # with the skeleton, localization owns odom -> base_link
                    {'use_sim_time': True, 'publish_tf': cfg['publish_odom_tf'] == 'true' and not skeleton}],
        remappings=[('/clock', CLOCK), ('imu', '/imu_sensor_broadcaster/imu')])
    nodes = [bridge, adapter]
    share = get_package_share_directory('locomotion')
    with open(os.path.join(share, 'config', f'{loco}_adapter.yaml')) as f:
        adapter_params = next(iter(yaml.safe_load(f).values()))['ros__parameters']
    if adapter_params.get('state_source') == 'imu':     # the controller publishes no odometry (C1.1)
        nodes.append(Node(package='locomotion', executable='leg_odometry', output='screen',
                          parameters=[os.path.join(share, 'config', 'leg_odometry.yaml'), {'use_sim_time': True}],
                          remappings=[('/clock', CLOCK)]))
    if skeleton:
        with open(cfg['scene']) as f:
            seed = yaml.safe_load(f)['seed']
        nodes.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(get_package_share_directory('bringup'), 'launch', 'skeleton.launch.py')),
            launch_arguments={'seed': str(seed), 'run_id': cfg['run_id'], 'clock_topic': CLOCK,
                              'locomotion': loco, 'planner': cfg['planner'], 'grasp_mode': cfg['grasp_mode'], 'inspect': cfg['inspect'],
                              **{c: cfg[c] for c in SKELETON_COMPONENTS}}.items()))
    if cfg['rviz'] == 'true':
        nodes.append(Node(package='rviz2', executable='rviz2', output='log',
                          arguments=['-d', os.path.join(get_package_share_directory('sim_bridge_gazebo'),
                                                        'rviz', 'sensors.rviz')],
                          parameters=[{'use_sim_time': True}]))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('sim', default_value='gazebo', description='gazebo | isaac (D1)'),
        DeclareLaunchArgument('world', default_value='empty'),
        DeclareLaunchArgument('scene', default_value='',
                              description='scene manifest (sim/gazebo/load_scene.py); overrides world'),
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument('basket_load_kg', default_value='0.0'),
        DeclareLaunchArgument('variant', default_value='',
                              description='custom | stock robot; empty = from the scene manifest, else custom'),
        DeclareLaunchArgument('locomotion', default_value='legubiao_robot_lab',
                              description='legubiao (basic controller) | legubiao_rl (HIMLoco policy) | legubiao_robot_lab (robot_lab policy, default) | '
                                          'legubiao_tuned (basic, tuned gains)'),
        DeclareLaunchArgument('rviz', default_value='false', description='RViz with robot, TF, camera images'),
        *[DeclareLaunchArgument(c, default_value='ground_truth', description=f'{c} implementation (skeleton)')
          for c in SKELETON_COMPONENTS],
        DeclareLaunchArgument('planner', default_value='b5', description='arm paths: b5 | b6 (skeleton)'),
        DeclareLaunchArgument('grasp_mode', default_value='attach',
                              description='attach | physics (C6; skeleton)'),
        DeclareLaunchArgument('wrist_ft', default_value='false',
                              description='true: wrist force/torque sensor on /arm/wrist_ft (C6 step 2)'),
        DeclareLaunchArgument('inspect', default_value='off', description='close look: off | ground_truth (skeleton, C4)'),
        DeclareLaunchArgument('skeleton', default_value='false',
                              description='true: also start the A2 skeleton (skeleton.launch.py) for the scene'),
        DeclareLaunchArgument('run_id', default_value='', description='task event log name (skeleton only)'),
        DeclareLaunchArgument('publish_odom_tf', default_value='true',
                              description='adapter publishes odom -> base_link (false once localization runs)'),
        OpaqueFunction(function=launch_setup),
    ])
