"""sim_bridge_isaac pure logic (D1 brief §7): the person's pose, ground-truth odometry, sensor noise,
the attach protocol. The person and the detection math are checked against Gazebo's own code."""

import importlib.util
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'packages' / 'sim_bridge_isaac'))
from sim_bridge_isaac import attach_protocol as ap  # noqa: E402
from sim_bridge_isaac import kinematics as kin  # noqa: E402
from sim_bridge_isaac import noise  # noqa: E402
from sim_bridge_isaac.person import Timeline  # noqa: E402

GZ_GT = REPO / 'packages' / 'sim_bridge_gazebo' / 'scripts' / 'ground_truth.py'


def load_gazebo_ground_truth():
    """Gazebo's ground_truth.py with stub gz / ROS modules (only its pure functions are used)."""
    stubs = {}
    for name in ('gz', 'gz.msgs10', 'gz.msgs10.odometry_pb2', 'gz.msgs10.pose_v_pb2', 'gz.transport13',
                 'rclpy', 'rclpy.node', 'geometry_msgs', 'geometry_msgs.msg', 'builtin_interfaces',
                 'builtin_interfaces.msg', 'vision_msgs', 'vision_msgs.msg'):
        m = types.ModuleType(name)
        for attr in ('Odometry', 'Pose_V', 'Node', 'Pose', 'Time', 'Detection3D', 'Detection3DArray',
                     'ObjectHypothesisWithPose'):
            setattr(m, attr, type(attr, (), {}))
        stubs[name] = m
    saved = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    try:
        spec = importlib.util.spec_from_file_location('gz_ground_truth', GZ_GT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return mod


def manifest_person(seed=3):
    p = REPO / 'sim' / 'gazebo' / 'worlds' / 'generated' / f'scene_{seed}.manifest.yaml'
    if not p.is_file():
        pytest.skip(f'{p.name} not generated (make scene SEED={seed})')
    person = yaml.safe_load(p.read_text())['person']
    if not person:
        pytest.skip('no person in this scene')
    return person


@pytest.mark.parametrize('seed', [1, 3])
def test_person_matches_gazebo(seed):
    person = manifest_person(seed)
    gt = load_gazebo_ground_truth()
    fake = types.SimpleNamespace(person=person, times=[s[0] for s in person['timeline']],
                                 period=person['timeline'][-1][0])
    ours = Timeline(person)
    for t in np.linspace(0.0, 3 * fake.period + 7.3, 997):
        assert ours.pose(t) == pytest.approx(gt.GroundTruth.person_pose(fake, t), abs=1e-12)


def test_person_no_loop_holds_last():
    p = {'loop': False, 'timeline': [[0, 0, 0, 0, 0], [10, 10, 0, 0, 0]]}
    tl = Timeline(p)
    assert tl.pose(5)[:2] == [5, 0]
    assert tl.pose(50)[:2] == [10, 0]


def test_frame_odometry_static_offset():
    # body at (1, 2, 0.3) rotated 90 deg about z, base_link 0.1 m below the body, no motion
    q = (math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4))
    off = np.eye(4)
    off[2, 3] = -0.1
    xyz, wxyz, v, w = kin.frame_odometry((1, 2, 0.3), q, (0, 0, 0), (0, 0, 0), off)
    assert xyz == pytest.approx((1, 2, 0.2))
    assert kin.yaw_of(wxyz) == pytest.approx(math.pi / 2)
    assert np.allclose(v, 0) and np.allclose(w, 0)


def test_frame_odometry_twist_in_frame():
    # body yawed 90 deg moving +y in the world at 0.5 m/s = +x (forward) in its own frame,
    # spinning 0.4 rad/s about z; base_link 0.2 m ahead of the body origin
    q = (math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4))
    off = np.eye(4)
    off[0, 3] = 0.2
    _, _, v, w = kin.frame_odometry((0, 0, 0), q, (0, 0.5, 0), (0, 0, 0.4), off)
    assert w == pytest.approx((0, 0, 0.4))
    # origin velocity of the frame: v + w x r, r = 0.2 m along the body x = world +y -> w x r = (-0.08, 0, 0)
    # world (-0.08, 0.5, 0) in the frame (yaw 90): x = 0.5, y = 0.08
    assert v == pytest.approx((0.5, 0.08, 0.0))


def test_frame_odometry_matches_finite_difference():
    rng = np.random.default_rng(1)
    q0 = rng.normal(size=4)
    q0 /= np.linalg.norm(q0)
    p0, lin, ang = rng.normal(size=3), rng.normal(size=3), rng.normal(size=3)
    off = kin.pose_matrix(rng.normal(size=3) * 0.2, (1, 0, 0, 0))
    dt = 1e-6
    # integrate the body one tiny step
    angle = np.linalg.norm(ang) * dt
    axis = ang / np.linalg.norm(ang)
    dq = np.r_[math.cos(angle / 2), axis * math.sin(angle / 2)]
    w1, x1, y1, z1 = dq
    w2, x2, y2, z2 = q0
    q1 = np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                   w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])
    a, wa, v, _ = kin.frame_odometry(p0, q0, lin, ang, off)
    b, _, _, _ = kin.frame_odometry(p0 + lin * dt, q1, lin, ang, off)
    v_world_fd = (b - a) / dt
    assert kin.quat_matrix(wa) @ v == pytest.approx(v_world_fd, abs=1e-5)


def test_imu_noise_statistics():
    cfg = yaml.safe_load((REPO / 'config' / 'sensors.yaml').read_text())['imu']
    n = noise.ImuNoise(cfg, seed=0)
    g = np.array([n.apply((0, 0, 0), (0, 0, 9.81))[0] for _ in range(20000)])
    assert g.std(axis=0) == pytest.approx([cfg['gyro_noise_stddev']] * 3, rel=0.05)
    assert np.abs(g.mean(axis=0)).max() < 5 * cfg['gyro_bias_stddev'] + 1e-5


def ecef(lat, lon, h):
    lat, lon = math.radians(lat), math.radians(lon)
    n = noise.WGS84_A / math.sqrt(1 - noise.WGS84_E2 * math.sin(lat) ** 2)
    return np.array([(n + h) * math.cos(lat) * math.cos(lon), (n + h) * math.cos(lat) * math.sin(lon),
                     (n * (1 - noise.WGS84_E2) + h) * math.sin(lat)])


def test_enu_to_geodetic_against_ecef():
    lat0, lon0 = 41.3784, 2.1925                       # bench scenes' geo (sim/gazebo world)
    for e, n_, u in [(50, 0, 0), (0, 50, 0), (-30, 40, 1.5)]:
        lat, lon, h = noise.enu_to_geodetic(e, n_, u, lat0, lon0, 0.0)
        d = ecef(lat, lon, h) - ecef(lat0, lon0, 0.0)
        la, lo = math.radians(lat0), math.radians(lon0)
        east = np.array([-math.sin(lo), math.cos(lo), 0])
        north = np.array([-math.sin(la) * math.cos(lo), -math.sin(la) * math.sin(lo), math.cos(la)])
        up = np.cross(east, north)
        assert (d @ east, d @ north, d @ up) == pytest.approx((e, n_, u), abs=1e-3)


def test_gnss_covariance_matches_gazebo_relay():
    cfg = yaml.safe_load((REPO / 'config' / 'sensors.yaml').read_text())['gnss']
    g = noise.GnssNoise(cfg, seed=0)
    cov = g.covariance(41.3784)
    se = cfg['horizontal_noise_stddev_m'] * math.cos(math.radians(41.3784))
    assert cov == pytest.approx([se ** 2, 0, 0, 0, cfg['horizontal_noise_stddev_m'] ** 2, 0, 0, 0,
                                 cfg['vertical_noise_stddev_m'] ** 2])
    xacro = (REPO / 'packages' / 'sim_bridge_gazebo' / 'urdf' / 'beach_robot_gazebo.urdf.xacro').read_text()
    assert f'name="m_per_deg" value="{noise.M_PER_DEG}"' in xacro


def test_attach_protocol_round_trip():
    assert ap.parse_command(ap.command('attach', 'trash_3')) == ('attach', 'trash_3')
    assert ap.parse_command('states') == ('states', None)
    assert ap.parse_command('attach') is None and ap.parse_command('grab x') is None
    assert ap.parse_state(ap.state('trash_3', ap.DETACHED)) == ('trash_3', 'detached')
    with pytest.raises(ValueError):
        ap.command('attach', 'a b')


def test_item_states():
    s = ap.ItemStates(['a', 'b'])
    act, rep = s.decide('states', None)
    assert act is None and rep == ['a detached', 'b detached']
    act, rep = s.decide('attach', 'a')
    assert act == ('attach', 'a') and rep == ['a attached']
    s.applied(act)
    assert s.decide('attach', 'a') == (None, ['a attached'])        # already attached
    act, _ = s.decide('attach', 'b')                                 # two at once, as Gazebo allows
    s.applied(act)
    assert s.held == {'a', 'b'}
    assert s.decide('detach', 'zz') == (None, [])                   # unknown: no reply
    act, rep = s.decide('detach', 'a')
    s.applied(act)
    assert rep == ['a detached'] and s.held == {'b'}


def test_urdf_fixed_transform_matches_robot_model():
    sys.path.insert(0, str(REPO / 'sim' / 'isaac'))
    import robot_model
    p = robot_model.laptop_dir() / robot_model.load_robot_cfg()['urdf_import']['urdf']
    if not p.is_file():
        pytest.skip('needs ~/d0_from_laptop')
    u = robot_model.Urdf(p)
    xml = p.read_text()
    for frm, to in [('base_link', 'gnss_link'), ('base_link', 'imu_link'), ('trunk', 'base_link'),
                    ('arm_gripper_bar_link', 'arm_ee_gripper_link'), ('base_link', 'camera_optical_frame')]:
        assert kin.urdf_fixed_transform(xml, frm, to) == pytest.approx(u.fixed_transform(frm, to), abs=1e-12), (frm, to)
    with pytest.raises(ValueError):
        kin.urdf_fixed_transform(xml, 'base_link', 'arm_gripper_bar_link')    # movable joints between
