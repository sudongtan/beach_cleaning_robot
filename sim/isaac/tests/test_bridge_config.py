"""sim_bridge_isaac config: bridge.yaml parses and matches Gazebo's rates and topics; the generated Isaac
controller config keeps Gazebo's controllers and adds only the chain (D1 brief §7, decisions 2026-11-23)."""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
PKG = REPO / 'packages' / 'sim_bridge_isaac'
sys.path.insert(0, str(PKG))
from sim_bridge_isaac import controllers_config as cc  # noqa: E402

GZ = REPO / 'packages' / 'sim_bridge_gazebo'
GAINS = REPO / 'packages' / 'beach_description' / 'config' / 'arm_gains.yaml'
ARM = REPO / 'packages' / 'beach_description' / 'config' / 'arm_controllers.yaml'


@pytest.fixture(scope='module')
def bridge():
    return cc.load(PKG / 'config' / 'bridge.yaml')


@pytest.fixture(scope='module')
def inputs():
    return cc.load(GZ / 'config' / 'gazebo_controllers.yaml'), cc.load(ARM), cc.load(GAINS)


def build(inputs, bridge, mode='chain', variant='custom'):
    b = dict(bridge, controllers=dict(bridge['controllers'], mode=mode))
    return cc.build(*inputs, b, variant=variant)


def test_bridge_matches_gazebo(bridge):
    xacro = (GZ / 'urdf' / 'beach_robot_gazebo.urdf.xacro').read_text()
    assert f"<odom_publish_frequency>{bridge['ground_truth']['pose_hz']}</odom_publish_frequency>" in xacro
    assert f"<odom_frame>{bridge['ground_truth']['pose_frame']}</odom_frame>" in xacro
    assert f"<robot_base_frame>{bridge['ground_truth']['pose_child_frame']}</robot_base_frame>" in xacro
    gz_cm = cc.load(GZ / 'config' / 'gazebo_controllers.yaml')['controller_manager']['ros__parameters']
    assert bridge['controllers']['manager_update_hz'] == gz_cm['update_rate'] == bridge['physics_hz']
    gt = (GZ / 'scripts' / 'ground_truth.py').read_text()
    assert f"'objects_rate_hz', {float(bridge['ground_truth']['objects_hz'])}" in gt
    assert f"'people_rate_hz', {float(bridge['ground_truth']['people_hz'])}" in gt
    assert bridge['ground_truth']['item_poses_hz'] >= max(bridge['ground_truth']['objects_hz'],
                                                          bridge['ground_truth']['people_hz'])
    bench = cc.load(REPO / 'bench' / 'bench.yaml')['bench']
    assert bridge['log']['startup_ok'] == bench['startup_ok']
    assert bridge['log']['still_attached'] in bench['startup_fail']
    assert bridge['physics_hz'] % bridge['clock']['throttled_hz'] == 0
    assert bridge['camera']['enabled'] is False          # the ground-truth row (brief §3)


def test_leg_controller_unchanged_but_prefix(inputs, bridge):
    gz = inputs[0]
    out = build(inputs, bridge)
    leg, ref = out['rl_robot_lab_controller']['ros__parameters'], gz['rl_robot_lab_controller']['ros__parameters']
    assert leg.pop('command_prefix') == bridge['controllers']['chain_name']
    assert leg.pop('use_rl_thread') is False                     # policy in sim time (decisions 2026-11-25)
    assert leg.pop('update_rate') == bridge['controllers']['policy_rate_hz']
    assert leg == {k: v for k, v in ref.items() if k != 'update_rate'}
    assert out['controller_manager']['ros__parameters']['rl_robot_lab_controller'] == \
        gz['controller_manager']['ros__parameters']['rl_robot_lab_controller']
    assert out['imu_sensor_broadcaster'] == gz['imu_sensor_broadcaster']


@pytest.mark.parametrize('mode', ['chain', 'drive'])
def test_arm_controllers(inputs, bridge, mode):
    arm = inputs[1]
    out = build(inputs, bridge, mode)
    chain = bridge['controllers']['chain_name']
    for name in ('arm_controller', 'gripper_controller'):
        p, ref = dict(out[name]['ros__parameters']), arm[name]['ros__parameters']
        if mode == 'chain':
            assert p.pop('command_joints') == [f'{chain}/{j}' for j in ref['joints']]
            assert p == ref                                    # JTC otherwise as Gazebo's
        else:
            assert p.pop('command_interfaces') == ['position']   # Isaac: one interface per joint
            ref = dict(ref)
            ref.pop('command_interfaces')
            assert p == ref


def test_chain_joints_and_gains(inputs, bridge):
    gz, arm, gains = inputs
    out = build(inputs, bridge, 'chain', 'custom')
    p = out[bridge['controllers']['chain_name']]['ros__parameters']
    legs = gz['rl_robot_lab_controller']['ros__parameters']['joints']
    arm_j = arm['arm_controller']['ros__parameters']['joints'] + arm['gripper_controller']['ros__parameters']['joints']
    assert p['joints'] == legs + arm_j
    g = cc.arm_gains(gains, 'custom')
    assert g['arm_wrist_angle'] == {'kp': 30.0, 'kd': 0.9}            # custom override
    assert g['arm_waist'] == {'kp': 300.0, 'kd': 10.0}                # base value
    for j, kp, kd in zip(p['joints'], p['kp_initial'], p['kd_initial']):
        if j in legs:
            assert (kp, kd) == (0.0, 0.0)          # Gazebo: legs' kp/kd have no initial_value
        else:
            assert (kp, kd) == (g[j]['kp'], g[j]['kd'])
    stock = build(inputs, bridge, 'chain', 'stock')[bridge['controllers']['chain_name']]['ros__parameters']
    assert stock['kp_initial'][p['joints'].index('arm_wrist_angle')] == 10.0


def test_gazebo_urdf_arm_initial_values_are_arm_gains():
    """The Gazebo hardware's arm kp/kd come from arm_gains.yaml (xacro initial_value): the chain's do too."""
    xacro = (GZ / 'urdf' / 'beach_robot_gazebo.urdf.xacro').read_text()
    assert "${arm_gains[name]['kp']}" in xacro and "${arm_gains[name]['kd']}" in xacro


def test_spawn_order(bridge):
    order = cc.spawn_order(bridge)
    flat = [c for g in order for c in g]
    assert flat.index(bridge['controllers']['chain_name']) < flat.index('rl_robot_lab_controller')
    assert flat.index(bridge['controllers']['chain_name']) < flat.index('arm_controller')


def test_unknown_locomotion_and_mode(inputs, bridge):
    with pytest.raises(ValueError):
        cc.build(*inputs, bridge, locomotion='legubiao')
    with pytest.raises(ValueError):
        build(inputs, bridge, mode='topic')


def test_imu_overlay(inputs):
    gz = inputs[0]
    name = gz['imu_sensor_broadcaster']['ros__parameters']['sensor_name']
    root = ET.fromstring(cc.imu_overlay_urdf('beach_robot', name))
    sensor = root.find('ros2_control/sensor')
    assert sensor.get('name') == name == gz['rl_robot_lab_controller']['ros__parameters']['imu_name']
    names = [s.get('name') for s in sensor.findall('state_interface')]
    assert sorted(names) == sorted(cc.IMU_INTERFACES)
    assert set(gz['rl_robot_lab_controller']['ros__parameters']['imu_interfaces']) == set(names)


def test_generated_yaml_round_trips(inputs, bridge, tmp_path):
    out = build(inputs, bridge)
    p = tmp_path / 'c.yaml'
    p.write_text(yaml.safe_dump(out))
    assert yaml.safe_load(p.read_text()) == out


def test_attach_startup_timeout_covers_isaac_startup(bridge):
    """GPU D1-1: the attach server gave up after Gazebo's 60 s one second before the Isaac app was ready
    (stage build + app start: two Kit launches, ~55-60 s on a warm host), so physics never stepped and
    every controller activation timed out. The limit is Isaac's, in bridge.yaml, and the launch passes it."""
    assert float(bridge['attach']['startup_timeout_s']) >= 180.0
    launch = (PKG / 'launch' / 'isaac.launch.py').read_text()
    assert "'timeout_s': float(att['startup_timeout_s'])" in launch


def test_physics_backend_settings(bridge):
    """D1-2 physics_bench.py on seed 3 (ms per step at 1 kHz): as is 18.6, CPU 6.9, no USD write-back 8.9,
    both 3.0. bridge.yaml picks CPU dynamics WITH write-back since 2026-11-25: without it the IMU sensor's
    orientation stayed identity and its axes never turned (imu_check.py on the D1-2 bags; decisions "IMU")."""
    ph = bridge['physics']
    assert ph['gpu_dynamics'] is False and ph['usd_writeback'] is True
    sys.path.insert(0, str(REPO / 'sim' / 'isaac'))
    import isaac_settings
    assert isaac_settings.carb_settings(ph) == {}                      # Kit's defaults: write-back on
    assert isaac_settings.carb_settings(dict(ph, usd_writeback=False)) == {
        '/physics/updateToUsd': False, '/physics/updateVelocitiesToUsd': False,
        '/physics/updateParticlesToUsd': False, '/physics/updateForceSensorsToUsd': False}


def test_gazebo_joint_model_from_urdf(inputs, bridge):
    """D1-2: the chain gets Gazebo's joint model (effort clip, damping, Coulomb friction) per chained joint,
    from the URDF (gz-physics 7 / DART 6.13 apply all three; PhysX got none: the importer wrote newton:*)."""
    model = {'FL_thigh_joint': {'effort': 23.7, 'damping': 0.1, 'friction': 0.2},
             'FL_calf_joint': {'effort': 35.55, 'damping': 0.1, 'friction': 0.2}}
    out = cc.build(*inputs, bridge, joint_model=model)
    p = out[bridge['controllers']['chain_name']]['ros__parameters']
    j = p['joints']
    i = j.index('FL_thigh_joint')
    assert (p['effort_limits'][i], p['damping'][i], p['friction'][i]) == (23.7, 0.1, 0.2)
    k = j.index('arm_waist') if 'arm_waist' in j else None
    if k is not None:                                     # not in the model: no limit, no damping, no friction
        assert (p['effort_limits'][k], p['damping'][k], p['friction'][k]) == (-1.0, 0.0, 0.0)
    assert len(p['effort_limits']) == len(p['damping']) == len(p['friction']) == len(j)
    assert p['friction_eps'] == bridge['controllers']['friction_eps']
    off = cc.build(*inputs, bridge)                       # no model: parameters absent, controller unchanged
    assert 'effort_limits' not in off[bridge['controllers']['chain_name']]['ros__parameters']


def test_bridge_switches_gazebo_joint_model_on(bridge):
    assert bridge['controllers']['gazebo_joint_model'] is True and 0.0 < bridge['controllers']['friction_eps'] <= 0.05


def test_bridge_overrides_from_env(monkeypatch):
    """D1-2: one GPU session walks several physics variants; BEACH_BRIDGE_OVERRIDES (JSON) is deep-merged into
    bridge.yaml by the one loader that the launch, d1_stage and the app use."""
    monkeypatch.setenv('BEACH_BRIDGE_OVERRIDES', '{"physics": {"gpu_dynamics": true}, "controllers": {"gazebo_joint_model": false}}')
    b = cc.load_bridge(PKG / 'config' / 'bridge.yaml')
    assert b['physics'] == {'gpu_dynamics': True, 'usd_writeback': True}        # merged, not replaced
    assert b['controllers']['gazebo_joint_model'] is False and b['controllers']['chain_name']
    assert b['overrides'] == {'physics': {'gpu_dynamics': True}, 'controllers': {'gazebo_joint_model': False}}
    monkeypatch.setenv('BEACH_BRIDGE_OVERRIDES', '{"nope": 1}')
    with pytest.raises(KeyError):
        cc.load_bridge(PKG / 'config' / 'bridge.yaml')
    monkeypatch.setenv('BEACH_BRIDGE_OVERRIDES', '{}')                  # the default variant
    assert 'overrides' not in cc.load_bridge(PKG / 'config' / 'bridge.yaml')
    monkeypatch.delenv('BEACH_BRIDGE_OVERRIDES')
    assert 'overrides' not in cc.load_bridge(PKG / 'config' / 'bridge.yaml')


def test_every_reader_uses_load_bridge():
    for f in (REPO / 'sim' / 'isaac' / 'd1_stage.py', REPO / 'sim' / 'isaac' / 'isaac_app.py',
              PKG / 'launch' / 'isaac.launch.py'):
        t = f.read_text()
        assert 'load_bridge(' in t and 'safe_load(BRIDGE_YAML' not in t and 'safe_load(d1_stage.BRIDGE_YAML' not in t, f.name


def test_policy_rate_in_sim_time(inputs, bridge):
    """legubiao's RL thread paces the policy by the wall clock (rate in sim time = 50 Hz / RTF): Gazebo's
    b5_single ran it at ~165-196 Hz, Isaac at ~300 Hz, and the walk speed followed the rate (D1 log 2026-11-25).
    policy_rate_hz runs it once per controller update instead, in sim time; null keeps legubiao's thread."""
    assert bridge['controllers']['policy_rate_hz'] == 200          # b5_single: 50 / RTF 0.255-0.305
    for rate in (100, 200, 50):
        b = dict(bridge, controllers=dict(bridge['controllers'], policy_rate_hz=rate))
        leg = cc.build(*inputs, b)['rl_robot_lab_controller']['ros__parameters']
        assert leg['use_rl_thread'] is False and leg['update_rate'] == rate
    b = dict(bridge, controllers=dict(bridge['controllers'], policy_rate_hz=None))
    leg = cc.build(*inputs, b)['rl_robot_lab_controller']['ros__parameters']
    assert 'use_rl_thread' not in leg and leg['update_rate'] == inputs[0]['rl_robot_lab_controller']['ros__parameters']['update_rate']
    for bad in (0, 300, 7):                                        # must divide the manager's 1 kHz
        b = dict(bridge, controllers=dict(bridge['controllers'], policy_rate_hz=bad))
        with pytest.raises(ValueError, match='policy_rate_hz'):
            cc.build(*inputs, b)


def test_policy_rate_parameter_names_match_legubiao():
    """The two parameters the bridge sets are the ones legubiao's controller reads (source in the laptop files)."""
    import os
    src = Path(os.environ.get('BEACH_D0_LAPTOP_DIR', Path.home() / 'd0_from_laptop')) / 'policy' / 'rl_quadruped_controller_src'
    if not src.is_dir():
        pytest.skip('no laptop files')
    rl = (src / 'src' / 'FSM' / 'StateRL.cpp').read_text()
    assert 'declare_parameter("use_rl_thread"' in rl and 'if (!use_rl_thread_)' in rl
    assert 'get_parameter("update_rate", ctrl_interfaces_.frequency_)' in (src / 'src' / 'RlQuadrupedController.cpp').read_text()
