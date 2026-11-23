"""urdf_prune: Isaac 6.2's ros2_control URDF pruning without cutting fixed mounts (GPU session D1-1)."""

import types
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

import urdf_prune as up

LAPTOP_URDF = Path.home() / 'd0_from_laptop' / 'urdf' / 'beach_robot_custom_pkg.urdf'


def _urdf(joints, extra_links=()):
    r = ET.Element('robot', name='r')
    links = set(extra_links)
    for name, typ, p, c in joints:
        links |= {p, c}
    for link in sorted(links):
        ET.SubElement(r, 'link', name=link)
    for name, typ, p, c in joints:
        j = ET.SubElement(r, 'joint', name=name, type=typ)
        ET.SubElement(j, 'parent', link=p)
        ET.SubElement(j, 'child', link=c)
    return r


def _roots(r):
    children = {j.find('child').get('link') for j in r.findall('joint')}
    return [lk.get('name') for lk in r.findall('link') if lk.get('name') not in children]


# the shape of our robot as Isaac exports it: world -floating-> base -fixed-> trunk -> legs; arm on a
# fixed mount; fingers behind a fixed bar
ROBOT = [('floating_base', 'floating', 'world', 'base'), ('base_trunk', 'fixed', 'base', 'trunk'),
         ('FR_hip_joint', 'revolute', 'trunk', 'FR_hip'), ('FR_thigh_joint', 'revolute', 'FR_hip', 'FR_thigh'),
         ('arm_plate_joint', 'fixed', 'trunk', 'arm_plate_link'),
         ('arm_mount_joint', 'fixed', 'arm_plate_link', 'arm_base_link'),
         ('arm_waist', 'revolute', 'arm_base_link', 'arm_shoulder_link'),
         ('arm_ee_bar', 'fixed', 'arm_shoulder_link', 'arm_fingers_link'),
         ('arm_left_finger', 'prismatic', 'arm_fingers_link', 'arm_left_finger_link'),
         ('arm_jaw_tips', 'fixed', 'arm_fingers_link', 'arm_jaw_tips_link')]
CONTROL = ['FR_hip_joint', 'FR_thigh_joint', 'arm_waist', 'arm_left_finger']


def test_keeps_fixed_mounts_and_drops_world():
    r = _urdf(ROBOT)
    up.prune_to_control_tree(r, CONTROL)
    names = {j.get('name') for j in r.findall('joint')}
    assert {'arm_mount_joint', 'arm_ee_bar', 'arm_plate_joint', 'base_trunk', 'arm_jaw_tips'} <= names
    assert 'floating_base' not in names and 'world' not in {lk.get('name') for lk in r.findall('link')}
    assert _roots(r) == ['base']                          # one root: controller_manager accepts it


def test_isaac_rule_would_give_three_roots():
    """What Isaac 6.2 picks as roots for this shape (its rule, restated): the D1-1 failure."""
    edges = [(p, c) for n, _, p, c in ROBOT if n in CONTROL]
    kids = {c for _, c in edges}
    assert sorted({p for p, _ in edges if p not in kids}) == ['arm_base_link', 'arm_fingers_link', 'trunk']


def test_unreachable_control_joint_leaves_urdf():
    r2 = _urdf(ROBOT)
    up.prune_to_control_tree(r2, ['missing_joint'])
    assert len(r2.findall('joint')) == len(ROBOT)


def test_fixed_base_world_component_dropped():
    joints = [('world_fixed', 'fixed', 'world', 'base'), ('j1', 'revolute', 'base', 'l1')]
    r = _urdf(joints, extra_links=['stray'])
    up.prune_to_control_tree(r, ['j1'])
    assert _roots(r) == ['world'] and 'stray' not in {lk.get('name') for lk in r.findall('link')}


@pytest.mark.skipif(not LAPTOP_URDF.is_file(), reason='needs ~/d0_from_laptop (the robot URDF)')
def test_real_robot_single_root():
    r = ET.parse(LAPTOP_URDF).getroot()
    top = _roots(r)[0]
    j = ET.SubElement(r, 'joint', name='isaac_floating_base', type='floating')   # as Isaac's exporter adds (own name: the URDF has a floating_base joint)
    ET.SubElement(j, 'parent', link='world')
    ET.SubElement(j, 'child', link=top)
    ET.SubElement(r, 'link', name='world')
    control = [x.get('name') for x in r.findall('joint') if x.get('type') in ('revolute', 'prismatic', 'continuous')]
    assert len(control) == 20
    n = len(r.findall('joint'))
    up.prune_to_control_tree(r, control)
    assert len(_roots(r)) == 1 and len(r.findall('joint')) == n - 1      # only floating_base dropped


def test_install_swaps_the_module_function():
    mod = types.SimpleNamespace(_prune_to_control_tree=lambda *a: None)
    old = up.install(mod)
    assert mod._prune_to_control_tree is up.prune_to_control_tree and old is not None
    with pytest.raises(AttributeError):
        up.install(types.SimpleNamespace())


def test_duplicate_joint_name_world_joint_removed():
    """GPU D1-1 second run: our URDF has its own `floating_base` joint and Isaac's exporter adds another
    (world -> root); reachability by name kept both ("joint 'floating_base' is not unique")."""
    joints = [('floating_base', 'floating', 'world', 'base_link'), ('floating_base', 'fixed', 'base_link', 'base'),
              ('j1', 'revolute', 'base', 'l1')]
    r = _urdf(joints)
    up.prune_to_control_tree(r, ['j1'])
    kept = [(j.get('name'), j.find('parent').get('link')) for j in r.findall('joint')]
    assert kept == [('floating_base', 'base_link'), ('j1', 'base')]
    assert _roots(r) == ['base_link']
