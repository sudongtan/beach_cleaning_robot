"""C6 step 2: the wrist force/torque sensor is behind the Gazebo xacro arg wrist_ft (default false = the robot as
before). Needs the ROS environment (xacro, gz_quadruped_hardware): `make test` sources it."""
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
XACRO = REPO / 'packages' / 'sim_bridge_gazebo' / 'urdf' / 'beach_robot_gazebo.urdf.xacro'

if shutil.which('xacro') is None:
    pytest.fail('xacro not found: source /opt/ros/jazzy/setup.bash and the workspace install', pytrace=False)


def ft_sensors(*args):
    urdf = subprocess.run(['xacro', str(XACRO), *args], check=True, capture_output=True, text=True).stdout
    root = ET.fromstring(urdf)
    return {g.get('reference'): s for g in root.iter('gazebo') for s in g.iter('sensor')
            if s.get('type') == 'force_torque'}


def test_wrist_ft_off_by_default():
    sensors = ft_sensors()
    assert 'arm_wrist_rotate' not in sensors
    assert len(sensors) == 4                                  # the four foot force sensors only


def test_wrist_ft_on_measures_the_wrist_joint():
    s = ft_sensors('wrist_ft:=true')['arm_wrist_rotate']
    assert s.get('name') == 'wrist_ft'
    assert s.findtext('topic') == '/arm/wrist_ft'
    assert s.findtext('force_torque/frame') == 'child'
    assert s.findtext('force_torque/measure_direction') == 'child_to_parent'
