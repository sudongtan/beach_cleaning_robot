"""replay_cases.py on a synthetic run: case per pick, the row's next action, scene sources, person phase."""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import replay_cases as rc  # noqa: E402

YAW = 0.5
QUAT = [0.0, 0.0, math.sin(YAW / 2), math.cos(YAW / 2)]
ROBOT = {'x': 1.0, 'y': 2.0, 'z': 0.33, 'yaw': YAW, 'quat': QUAT}


def snap(t, edge, state, item='', scene_id='', pose=None, neighbours=None, basket=None):
    return {'t': t, 'edge': edge, 'state': state, 'item': item, 'scene_id': scene_id, 'robot': ROBOT,
            'arm': {}, 'item_pose': pose and {'pose': pose, 'size': [0.05] * 3, 'class': 'glass'},
            'neighbours': neighbours, 'basket': basket or {}, 'person': {'id': 'p', 't': t + 0.01}}


def fixture():
    a = [1.5, 2.0, 0.07, 0, 0, 0, 1]
    b = [1.6, 2.4, 0.07, 0, 0, 0, 1]
    in_basket = [1.0, 2.0, 0.5, 0, 0, 0, 1]
    events = [
        {'t': 10.0, 'event': 'state', 'state': 'PICK', 'item': 'wm_0'},
        {'t': 20.0, 'event': 'pick', 'item': 'wm_0', 'success': True, 'message': 'ok'},
        {'t': 20.0, 'event': 'state', 'state': 'CLASSIFY', 'item': 'wm_0'},
        {'t': 20.2, 'event': 'state', 'state': 'STORE', 'item': 'wm_0'},
        {'t': 30.0, 'event': 'store', 'item': 'wm_0', 'bin': 'recyclable', 'success': True, 'message': 'ok'},
        {'t': 30.0, 'event': 'state', 'state': 'SEARCH', 'item': ''},
        {'t': 40.0, 'event': 'state', 'state': 'PICK', 'item': 'wm_1'},
        {'t': 45.0, 'event': 'pick', 'item': 'wm_1', 'success': False, 'message': 'no_ik (pre-grasp): 3 tries'},
        {'t': 45.0, 'event': 'state', 'state': 'SEARCH', 'item': ''},
        {'t': 50.0, 'event': 'state', 'state': 'PICK', 'item': 'wm_1'},
        {'t': 60.0, 'event': 'pick', 'item': 'wm_1', 'success': True, 'message': 'ok'},
        {'t': 60.2, 'event': 'state', 'state': 'PUT_BACK', 'item': 'wm_1'},
        {'t': 70.0, 'event': 'update', 'item': 'wm_0', 'status': 2},
    ]
    snaps = [
        snap(10.0, 'enter', 'PICK', 'wm_0', 'trash_00', a, [{'id': 'trash_01', 'pose': b}]),
        snap(20.0, 'exit', 'PICK', 'wm_0', 'trash_00', a, []),
        snap(40.0, 'enter', 'PICK', 'wm_1', 'trash_01', b, [{'id': 'trash_00', 'pose': in_basket}],
             {'recyclable': [{'id': 'wm_0', 'scene_id': 'trash_00'}]}),
        snap(45.0, 'exit', 'PICK', 'wm_1', 'trash_01', b, []),
        snap(50.0, 'enter', 'PICK', 'wm_1', 'trash_01', b, None),
        snap(60.0, 'exit', 'PICK', 'wm_1', 'trash_01', b, None),
    ]
    run = {'seed': 1, 'run_id': 'r_s1', 'recorder': {'objects': {'trash_00': [5.0, 5.0, 0.3]}}}
    manifest = {'objects': [{'id': 'trash_00'}, {'id': 'trash_01'}, {'id': 'distractor_00'}],
                'person': {'loop': True, 'timeline': [[0.0, 0, 0], [25.0, 1, 1]]}}
    sdf = {'distractor_00': [9.0, 9.0, 0.04, 0, 0, 0]}
    return events, snaps, run, manifest, sdf


def test_cases_and_outcomes():
    cases = rc.build_cases(*fixture())
    assert [(c['scene_id'], c['t']) for c in cases] == [('trash_00', 10.0), ('trash_01', 40.0), ('trash_01', 50.0)]
    assert cases[0]['row']['next'] == {'action': 'store', 'bin': 'recyclable', 'success': True, 'message': 'ok'}
    assert cases[1]['row']['pick']['class'] == 'no_ik'
    assert cases[1]['row']['next'] == {'action': 'none'}
    assert cases[2]['row']['next'] == {'action': 'put_back'}


def test_scene_sources_and_phase():
    c0, c1, c2 = rc.build_cases(*fixture())
    assert c0['scene']['trash_01']['src'] == 'neighbour'
    assert c0['scene']['distractor_00'] == {'pose6': [9.0, 9.0, 0.04, 0, 0, 0], 'src': 'sdf'}
    assert c1['scene']['trash_00']['src'] == 'basket'
    # placed at t=70: after every case here, so the last snapshot pose (in the basket) wins at t=50
    assert c2['scene']['trash_00']['src'] == 'last'
    assert c0['person_phase'] == 10.01 and c1['person_phase'] == round(40.01 % 25.0, 3)


def test_placed_before_case_uses_final_pose():
    events, snaps, run, manifest, sdf = fixture()
    for e in events:
        if e.get('event') == 'update':
            e['t'] = 48.0
    c2 = rc.build_cases(events, snaps, run, manifest, sdf)[2]
    assert c2['scene']['trash_00'] == {'pose': [5.0, 5.0, 0.3, 0.0, 0.0, 0.0, 1.0], 'src': 'placed'}


def test_to_robot_round_trip():
    world = [1.2, 2.3, 0.6, 0.0, 0.0, math.sin(0.1), math.cos(0.1)]
    rel = rc.to_robot(ROBOT, world)
    back = np.array([ROBOT['x'], ROBOT['y'], ROBOT['z']]) + rc.quat_to_R(*QUAT) @ rel[:3]
    assert np.allclose(back, world[:3], atol=1e-4)
    assert np.allclose(rc.quat_mul(QUAT, rel[3:]), world[3:], atol=1e-4)


def test_message_class():
    assert rc.message_class('no_ik (pre-grasp): 3 tries') == 'no_ik'
    assert rc.message_class('collision: arm_link vs bin') == 'collision'
    assert rc.message_class('ok') == 'ok'


def test_centre_to_origin():
    # centre = origin + R (0, 0, h/2): upright, the origin is h/2 below the centre; rolled +90 deg about x,
    # the item's z points along world -y, so the origin is h/2 towards +y
    assert rc.centre_to_origin([1.0, 2.0, 0.1, 0, 0, 0, 1], 0.06) == [1.0, 2.0, 0.07, 0.0, 0.0, 0.0, 1.0]
    s = math.sin(math.pi / 4)
    o = rc.centre_to_origin([1.0, 2.0, 0.1, s, 0, 0, s], 0.06)
    assert np.allclose(o[:3], [1.0, 2.03, 0.1], atol=1e-5)


def test_scene_poses_are_model_origins():
    events, snaps, run, manifest, sdf = fixture()
    for o in manifest['objects']:
        o['size'] = [0.05, 0.05, 0.04]
    c0, c1, c2 = rc.build_cases(events, snaps, run, manifest, sdf)
    t = c0['scene']['trash_00']
    assert t['centre'] == [1.5, 2.0, 0.07, 0, 0, 0, 1]           # the recorded bbox centre, for matching
    assert np.allclose(t['pose'][:3], [1.5, 2.0, 0.05])          # set_pose: 0.02 below it
    assert np.allclose(c0['scene']['trash_01']['pose'][:3], [1.6, 2.4, 0.05])
    assert np.isclose(c1['scene']['trash_00']['rel'][2], 0.5 - 0.02 - ROBOT['z'], atol=1e-4)
    assert c0['scene']['distractor_00'] == {'pose6': [9.0, 9.0, 0.04, 0, 0, 0], 'src': 'sdf'}   # already origin
