"""C1 questions item 5: /leg_odom scaled before localization:=ekf (config `ekf.leg_odom_scale`, 1.0 = off)."""
from pathlib import Path

import pytest

pytest.importorskip('nav_msgs')
from nav_msgs.msg import Odometry  # noqa: E402

from localization.leg_odom_scale import scale_of, scaled  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
LEG = 0.9303            # leg odometry / true speed, b6_moveit seeds 0 1 2 3 8 (fit seeds; notes/logs/C1.md)


def leg_reading(true_vx, true_vy):
    m = Odometry()
    m.twist.twist.linear.x, m.twist.twist.linear.y = LEG * true_vx, LEG * true_vy
    m.twist.twist.angular.z = 0.2
    m.twist.covariance = [0.1 if i % 7 == 0 else 0.0 for i in range(36)]
    return m


def test_configured_scale_reads_the_true_speed_within_1_percent():
    """Off (1.0) the EKF's input is 7 % short (pick targets ~2 cm short over 0.3 m) and this fails."""
    v = scaled(leg_reading(0.3, -0.1), scale_of(REPO)).twist.twist.linear
    assert v.x == pytest.approx(0.3, rel=0.01) and v.y == pytest.approx(-0.1, rel=0.01)


def test_angular_rate_and_its_covariance_are_unchanged_linear_covariance_scaled():
    out = scaled(leg_reading(0.3, 0.0), 1.1)
    assert out.twist.twist.angular.z == 0.2
    c = out.twist.covariance
    assert c[0] == pytest.approx(0.1 * 1.21) and c[35] == pytest.approx(0.1)


@pytest.mark.parametrize('k', [1.0, 1.0749])
def test_launch_relays_only_when_scaled(k, monkeypatch):
    import test_launch_frames as lf
    monkeypatch.setattr('localization.leg_odom_scale.scale_of', lambda repo: k)
    nodes = lf.launched('ekf', lf.SEEDS[0])
    relay = [n for n in nodes if n[1] == 'leg_odom_scale']
    odom0 = {name: p['odom0'] for _, exe, name, p, _ in nodes if exe == 'ekf_node'}
    if k == 1.0:
        assert not relay and odom0 == {'ekf_local': '/leg_odom', 'ekf_global': '/leg_odom'}
    else:
        assert relay and odom0 == {'ekf_local': '/localization/leg_odom', 'ekf_global': '/localization/leg_odom'}
