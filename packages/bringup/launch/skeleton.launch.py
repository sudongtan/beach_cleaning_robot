"""A2 walking skeleton: every component, without a simulator.

  ros2 launch bringup skeleton.launch.py seed:=3 [repo:=<repository root>]
      [localization:=ground_truth] [mapping:=ground_truth] [perception:=ground_truth]
      [classifier:=ground_truth] [navigation:=nav2] [grasp_mode:=attach] [planner:=b5] [inspect:=off]

Starts localization, mapping, perception, classifier, world model, safety supervisor,
navigation (Nav2), grasping and task, all with use_sim_time. The simulator side (sim.launch.py)
provides /clock, /sim/ground_truth/*, /people, the controllers and /sim/attach; run it with
publish_odom_tf:=false so only localization owns odom -> base_link (A2b merges the two).
`repo` defaults to $BEACH_REPO (exported by the Makefile). Implementations are chosen with
launch arguments; each upgrade adds its name to IMPLEMENTATIONS (CLAUDE.md rules).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node, SetRemap

# component -> {implementation: (package, executable[, extra parameters[, 'venv']])},
# or (package, 'launch/<file>') for several nodes
IMPLEMENTATIONS = {
    'localization': {'ground_truth': ('localization', 'ground_truth'),
                     'ekf': ('localization', 'launch/ekf.launch.py'),
                     'own_ekf': ('localization', 'launch/own_ekf.launch.py')},
    'mapping': {'ground_truth': ('mapping', 'ground_truth')},
    'perception': {'ground_truth': ('perception', 'ground_truth_detector'),
                   # C3: camera detector in the perception venv (ultralytics, openvino)
                   'yoloe': ('perception', 'yoloe_detector', {'mode': 'yoloe'}, 'venv'),
                   # C3: depth-only far detector, class-agnostic candidates (needs inspect:=..., C4)
                   'far_classical': ('perception', 'far_classical_detector')},
    'classifier': {'ground_truth': ('perception', 'ground_truth_classifier'),
                   # C5 (was C4): camera classifiers (clip needs open_clip from the perception venv)
                   'clip': ('perception', 'material_classifier', {'mode': 'clip'}, 'venv'),
                   'own': ('perception', 'material_classifier', {'mode': 'own'})},
}
# C4 close look before each pick (/inspect; the task's INSPECT state): off = none (today)
INSPECT = {'off': None, 'ground_truth': ('perception', 'ground_truth_inspector')}
CANDIDATES_ONLY = ('far_classical',)   # perception implementations whose detections are all `candidate`
NAVIGATION = ('nav2',)
GRASP_MODES = ('attach', 'physics')   # physics: C6 (contact grasps, planner b5 only)
# arm paths -> grasping executable: b5 = B5's node (straight moves), b6 = MoveIt 2 paths (grasping.moveit_node);
# scripted / moveit: the names rows b5_single and b6_moveit ran with
PLANNERS = {'b5': 'grasping', 'b6': 'grasping_moveit', 'scripted': 'grasping', 'moveit': 'grasping_moveit'}


def launch_setup(context):
    cfg = context.launch_configurations
    repo = cfg['repo'] or os.environ.get('BEACH_REPO', '')
    if not repo or not os.path.isfile(os.path.join(repo, 'bench', 'scenes.yaml')):
        raise RuntimeError(f'repo:={repo!r} is not the repository root (set repo:= or BEACH_REPO)')
    seed = int(cfg['seed'])
    common = {'use_sim_time': True}
    scene = {'repo': repo, 'seed': seed, **common}

    nodes = []
    for comp, impls in IMPLEMENTATIONS.items():
        choice = cfg[comp]
        if choice not in impls:
            raise RuntimeError(f'{comp}:={choice} unknown (available: {", ".join(impls)})')
        entry = impls[choice]
        pkg, exe = entry[:2]
        if exe.startswith('launch/'):
            nodes.append(IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(get_package_share_directory(pkg), exe)),
                launch_arguments={'repo': repo, 'seed': str(seed)}.items()))
            continue
        extra, env = (entry[2] if len(entry) > 2 else {}), (entry[3] if len(entry) > 3 else '')
        params = scene if comp != 'localization' else common
        prefix = None
        if env == 'venv':        # a Python with the perception dependencies (VERSIONS.md, C3)
            prefix = os.environ.get('BEACH_PERCEPTION_PYTHON',
                                    os.path.expanduser('~/venvs/beach_perception/bin/python'))
        nodes.append(Node(package=pkg, executable=exe, name=comp, output='screen', parameters=[{**params, **extra}],
                          prefix=prefix))
    if cfg['navigation'] not in NAVIGATION:
        raise RuntimeError(f"navigation:={cfg['navigation']} unknown (available: {', '.join(NAVIGATION)})")
    if cfg['grasp_mode'] not in GRASP_MODES:
        raise RuntimeError(f"grasp_mode:={cfg['grasp_mode']} not available ({', '.join(GRASP_MODES)})")
    if cfg['planner'] not in PLANNERS:
        raise RuntimeError(f"planner:={cfg['planner']} unknown (available: {', '.join(PLANNERS)})")
    if cfg['grasp_mode'] == 'physics' and PLANNERS[cfg['planner']] != 'grasping':
        raise RuntimeError('grasp_mode:=physics runs with planner:=b5 only (C6)')

    if cfg['inspect'] not in INSPECT:
        raise RuntimeError(f"inspect:={cfg['inspect']} unknown (available: {', '.join(INSPECT)})")
    if cfg['perception'] in CANDIDATES_ONLY and cfg['inspect'] == 'off':
        raise RuntimeError(f"perception:={cfg['perception']} sends only candidates: it needs inspect:= other than off")
    if INSPECT[cfg['inspect']]:
        pkg, exe = INSPECT[cfg['inspect']]
        nodes.append(Node(package=pkg, executable=exe, name='inspector', output='screen', parameters=[scene]))
    task_extra = {'inspect': cfg['inspect']} if cfg['inspect'] != 'off' else {}

    safety_cfg = os.path.join(get_package_share_directory('safety'), 'config', 'safety.yaml')
    nodes += [
        Node(package='world_model', executable='world_model', output='screen', parameters=[scene]),
        Node(package='safety', executable='supervisor', name='safety_supervisor', output='screen',
             parameters=[safety_cfg, common,
                         {'speed_scale': 1.0} if cfg['localization'] == 'ground_truth' else {}]),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('navigation'), 'launch', 'navigation.launch.py'))),
        Node(package='grasping', executable=PLANNERS[cfg['planner']], output='screen',
             parameters=[{'repo': repo, 'grasp_mode': cfg['grasp_mode'], **common}]),
        Node(package='task', executable='task', output='screen',
             parameters=[{**scene, 'run_id': cfg['run_id'], 'locomotion': cfg['locomotion'], **task_extra}]),
    ]
    # all our nodes (and Nav2) take the 100 Hz sim-time clock from sim_bridge_gazebo's clock_throttle
    # instead of the 1 kHz /clock (CPU; decisions 2026-10-31). Empty clock_topic = /clock.
    if cfg['clock_topic']:
        return [GroupAction([SetRemap('/clock', cfg['clock_topic']), *nodes])]
    return nodes


def generate_launch_description():
    args = [DeclareLaunchArgument(c, default_value='ground_truth', description=f'{c} implementation')
            for c in IMPLEMENTATIONS]
    return LaunchDescription([
        DeclareLaunchArgument('seed', default_value='0', description='benchmark scene (bench/scenes.yaml)'),
        DeclareLaunchArgument('repo', default_value='', description='repository root (default: $BEACH_REPO)'),
        DeclareLaunchArgument('navigation', default_value='nav2'),
        DeclareLaunchArgument('grasp_mode', default_value='attach'),
        DeclareLaunchArgument('planner', default_value='b5', description='arm paths: b5 (straight) | b6 (MoveIt 2)'),
        DeclareLaunchArgument('inspect', default_value='off', description='close look before picks: off | ground_truth (C4)'),
        DeclareLaunchArgument('run_id', default_value='', description='event log name (default: time + seed)'),
        DeclareLaunchArgument('locomotion', default_value='legubiao_robot_lab',
                              description='walking controller (sim.launch.py); the task adapts its small moves'),
        DeclareLaunchArgument('clock_topic', default_value='',
                              description='clock topic for all nodes (sim.launch.py: /sim/clock_throttled)'),
        *args,
        OpaqueFunction(function=launch_setup),
    ])
