"""Isaac's controller config, generated from Gazebo's (D1 §4, decisions 2026-11-23).

Isaac's in-process controller manager (isaacsim.ros2.control) takes ONE controllers YAML. It is made
here from the files Gazebo uses, so they stay the source of truth:
- the leg controller block from sim_bridge_gazebo/config/gazebo_controllers.yaml, unchanged except
  `command_prefix: <chain>` (it then claims <chain>/<joint>/{effort,position,velocity,kp,kd});
- joint_state_broadcaster and imu_sensor_broadcaster from the same file;
- arm_controller / gripper_controller from beach_description/config/arm_controllers.yaml, unchanged
  except (mode chain) `command_joints: [<chain>/<joint>, ...]` (JTC's chaining parameter) or
  (mode drive) `command_interfaces: [position]` (Isaac allows one command interface per joint);
- isaac_pd_chain: all leg joints (+ arm and finger joints in mode chain), kp/kd initial values = the
  Gazebo hardware's (legs 0: the URDF has no initial_value; arm: arm_gains.yaml + variant overrides).

Plain Python + PyYAML: tested on the Mac (sim/isaac/tests/test_bridge_config.py).
"""

import copy

import yaml

CHAIN_TYPE = 'sim_bridge_isaac/IsaacPdChain'
LEG_CONTROLLERS = {'legubiao_robot_lab': 'rl_robot_lab_controller'}   # Isaac: robot_lab only (brief §6)
IMU_INTERFACES = ['orientation.x', 'orientation.y', 'orientation.z', 'orientation.w',
                  'angular_velocity.x', 'angular_velocity.y', 'angular_velocity.z',
                  'linear_acceleration.x', 'linear_acceleration.y', 'linear_acceleration.z']


def load(path):
    with open(path) as f:
        return yaml.safe_load(f)


def _merge(base, over, where=''):
    for k, v in over.items():
        if k not in base:
            raise KeyError(f'BEACH_BRIDGE_OVERRIDES: unknown key {where}{k}')
        if isinstance(v, dict) and isinstance(base[k], dict):
            _merge(base[k], v, f'{where}{k}.')
        else:
            base[k] = v


def load_bridge(path):
    """bridge.yaml, with BEACH_BRIDGE_OVERRIDES (JSON) deep-merged in: one GPU session can run several
    variants (D1-2). Unknown keys raise. The overrides are kept under 'overrides' for the run's records."""
    import json
    import os
    b = load(path)
    raw = os.environ.get('BEACH_BRIDGE_OVERRIDES', '').strip()
    if raw:
        over = json.loads(raw)
        _merge(b, over)
        if over:
            b['overrides'] = over
    return b


def arm_gains(gains_yaml, variant):
    g = copy.deepcopy(gains_yaml['gains'])
    for joint, v in (gains_yaml.get('variants', {}).get(variant) or {}).items():
        g[joint] = v
    return g


def build(gazebo_yaml, arm_yaml, gains_yaml, bridge, locomotion='legubiao_robot_lab', variant='custom', joint_model=None):
    """The controllers YAML for Isaac (a dict). Inputs are the loaded YAML files. joint_model {joint: {effort,
    damping, friction}} (from the URDF) gives the chain Gazebo's joint model (D1-2); None = off."""
    if locomotion not in LEG_CONTROLLERS:
        raise ValueError(f'locomotion:={locomotion} not available in Isaac ({", ".join(LEG_CONTROLLERS)})')
    mode = bridge['controllers']['mode']
    if mode not in ('chain', 'drive'):
        raise ValueError(f'controllers.mode {mode!r}: chain | drive')
    chain = bridge['controllers']['chain_name']
    leg_name = LEG_CONTROLLERS[locomotion]
    gz_cm = gazebo_yaml['controller_manager']['ros__parameters']

    leg = copy.deepcopy(gazebo_yaml[leg_name])
    leg['ros__parameters']['command_prefix'] = chain
    rate = bridge['controllers'].get('policy_rate_hz')
    if rate is not None:
        # legubiao's default (use_rl_thread: true) runs the policy in a thread paced by the WALL clock at
        # update_rate / decimation, so its rate in sim time is 50 Hz / RTF (Gazebo b5_single ~165-196 Hz, Isaac
        # ~300 Hz): with use_rl_thread false the policy runs once per controller update, in sim time, so the
        # controller's update_rate is the policy rate (decisions 2026-11-25 "policy rate")
        if int(rate) <= 0 or int(bridge['controllers']['manager_update_hz']) % int(rate):
            raise ValueError(f'controllers.policy_rate_hz {rate}: must divide manager_update_hz')
        leg['ros__parameters']['use_rl_thread'] = False
        leg['ros__parameters']['update_rate'] = int(rate)
    leg_joints = list(leg['ros__parameters']['joints'])
    if set(leg['ros__parameters']['command_interfaces']) != {'effort', 'position', 'velocity', 'kp', 'kd'}:
        raise ValueError(f'{leg_name}: expected the five hybrid command interfaces')

    arm_cm = arm_yaml['controller_manager']['ros__parameters']
    gains = arm_gains(gains_yaml, variant)
    chained_joints = list(leg_joints)
    arm_blocks = {}
    for name in ('arm_controller', 'gripper_controller'):
        block = copy.deepcopy(arm_yaml[name])
        p = block['ros__parameters']
        if mode == 'chain':
            p['command_joints'] = [f'{chain}/{j}' for j in p['joints']]
            chained_joints += p['joints']
        else:
            p['command_interfaces'] = ['position']
        arm_blocks[name] = block

    kp = [float(gains[j]['kp']) if j in gains else 0.0 for j in chained_joints]
    kd = [float(gains[j]['kd']) if j in gains else 0.0 for j in chained_joints]
    for j in leg_joints:
        if j in gains:
            raise ValueError(f'{j}: a leg joint in arm_gains.yaml')

    cm = {'update_rate': int(bridge['controllers']['manager_update_hz']),
          'joint_state_broadcaster': gz_cm['joint_state_broadcaster'],
          'imu_sensor_broadcaster': gz_cm['imu_sensor_broadcaster'],
          chain: {'type': CHAIN_TYPE},
          leg_name: gz_cm[leg_name],
          'arm_controller': arm_cm['arm_controller'],
          'gripper_controller': arm_cm['gripper_controller']}
    out = {'controller_manager': {'ros__parameters': cm},
           'imu_sensor_broadcaster': copy.deepcopy(gazebo_yaml['imu_sensor_broadcaster']),
           chain: {'ros__parameters': {'joints': chained_joints, 'kp_initial': kp, 'kd_initial': kd}},
           leg_name: leg}
    if joint_model is not None:     # Gazebo (gz-physics 7 + DART 6.13): effort clip, damping, Coulomb friction
        jm = lambda j, k, d: float(joint_model.get(j, {}).get(k) if joint_model.get(j, {}).get(k) is not None else d)  # noqa: E731
        out[chain]['ros__parameters'].update(
            effort_limits=[jm(j, 'effort', -1.0) for j in chained_joints],
            damping=[jm(j, 'damping', 0.0) for j in chained_joints],
            friction=[jm(j, 'friction', 0.0) for j in chained_joints],
            friction_eps=float(bridge['controllers'].get('friction_eps', 0.01)))
    out.update(arm_blocks)
    return out


def spawn_order(bridge, locomotion='legubiao_robot_lab'):
    """Controller groups in spawn order: a chained controller must be active before its users."""
    chain = bridge['controllers']['chain_name']
    return [['joint_state_broadcaster', 'imu_sensor_broadcaster'], [chain],
            [LEG_CONTROLLERS[locomotion]], ['arm_controller', 'gripper_controller']]


def imu_overlay_urdf(robot_name, sensor_name):
    """Overlay URDF for Isaac's manager: only <sensor> blocks are taken from it (isaacsim.ros2.control
    urdf_synth._splice_sensor_overlay, v6.2.0); the kinematics always come from the USD."""
    lines = [f'<robot name="{robot_name}">', f'  <ros2_control name="{robot_name}" type="system">',
             f'    <sensor name="{sensor_name}">']
    lines += [f'      <state_interface name="{i}"/>' for i in IMU_INTERFACES]
    lines += ['    </sensor>', '  </ros2_control>', '</robot>', '']
    return '\n'.join(lines)
