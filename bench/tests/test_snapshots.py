"""R1 replay records (notes/briefs/replay.md): snapshot lines on task state edges and the fast pose track."""
import sys
from pathlib import Path

import yaml

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH))
from recording import Recording  # noqa: E402

CFG = yaml.safe_load(open(BENCH / 'bench.yaml'))
RCFG = dict(CFG['recorder'], stall_move_m=0.5)
ARM = {n: 0.1 * k for k, n in enumerate(RCFG['arm_joints'])}
JOINTS = dict(ARM, arm_left_finger=0.03, arm_right_finger=-0.03, FL_hip_joint=0.2)


def obj(x, y, z=0.05, yaw_q=(0.0, 0.0, 0.0, 1.0)):
    return {'pose': [x, y, z, *yaw_q], 'size': [0.07, 0.07, 0.2], 'class': 'pet_bottle'}


def make_rec(t=10.0, objects_t=None, person=True):
    rec = Recording(RCFG, 1.5)
    rec.on_safety('ok')
    rec.on_pose(t, (1.0, 2.0, 0.3), (0, 0, 0.0998, 0.995), wall=t)
    rec.on_joints(t, JOINTS)
    rec.on_world_model([{'id': 'wm_004', 'scene_id': 'trash_03', 'object_class': 'trash', 'material': '',
                         'bin_id': '', 'status': 0, 'skip_reason': ''},
                        {'id': 'wm_001', 'scene_id': 'trash_00', 'object_class': 'trash', 'material': 'glass',
                         'bin_id': 'recyclable', 'status': 1, 'skip_reason': ''}], [])
    full = {'trash_03': obj(1.4, 2.0, yaw_q=(0, 0, 0.383, 0.924)), 'shell_01': obj(1.9, 2.3),
            'trash_07': obj(5.0, 5.0)}
    rec.on_objects(t if objects_t is None else objects_t, {k: o['pose'][:3] for k, o in full.items()}, full)
    if person:
        rec.on_people(t, [(4.0, 3.0)], [{'id': 'person_0', 'x': 4.0, 'y': 3.0, 'yaw': 1.2}])
    return rec


def test_enter_and_exit_lines_per_state():
    rec = make_rec()
    for s in ('APPROACH wm_004', 'PICK wm_004', 'CLASSIFY wm_004', 'STORE wm_004', 'SEARCH', 'GO_TO_BIN',
              'PLACE', 'SEARCH', 'PUT_BACK wm_004', 'SEARCH'):
        rec.on_task(s, wall=11.0)
    edges = [(s['edge'], s['state']) for s in rec.snapshots]
    assert edges == [('enter', 'PICK'), ('exit', 'PICK'), ('enter', 'STORE'), ('exit', 'STORE'),
                     ('enter', 'PLACE'), ('exit', 'PLACE'), ('enter', 'PUT_BACK'), ('exit', 'PUT_BACK')]


def test_item_parsed_and_fields():
    rec = make_rec()
    rec.on_task('PICK wm_004', wall=11.0)
    s = rec.snapshots[0]
    assert (s['item'], s['scene_id'], s['state'], s['safety']) == ('wm_004', 'trash_03', 'PICK', 'ok')
    assert s['item_pose']['pose'][3:] == [0, 0, 0.383, 0.924]           # orientation kept
    assert [n['id'] for n in s['neighbours']] == ['shell_01']            # within 1 m, target excluded
    assert s['robot']['x'] == 1.0 and abs(s['robot']['yaw'] - 0.2) < 1e-3 and len(s['robot']['quat']) == 4
    assert set(s['arm']) == set(ARM) | {'arm_left_finger', 'arm_right_finger'}   # no leg joints
    assert s['person'] == {'id': 'person_0', 'x': 4.0, 'y': 3.0, 'yaw': 1.2, 't': 10.0}
    assert s['basket'] == {'recyclable': [{'id': 'wm_001', 'scene_id': 'trash_00', 'material': 'glass'}]}
    assert s['stale'] is False and 'ekf' not in s['robot']


def test_place_has_no_item():
    rec = make_rec()
    rec.on_task('PLACE', wall=11.0)
    s = rec.snapshots[0]
    assert s['item'] is None and s['scene_id'] is None and s['item_pose'] is None and s['neighbours'] is None


def test_item_changes_within_state():
    rec = make_rec()
    rec.on_task('PICK wm_004', wall=11.0)
    rec.on_task('PICK wm_001', wall=11.0)
    assert [(s['edge'], s['item']) for s in rec.snapshots] == [('enter', 'wm_004'), ('exit', 'wm_004'),
                                                              ('enter', 'wm_001')]


def test_stale_objects_message():
    rec = make_rec(t=10.0, objects_t=9.0)
    rec.on_task('PICK wm_004', wall=11.0)
    s = rec.snapshots[0]
    assert s['stale'] is True and s['objects_age_s'] == 1.0 and s['item_pose'] is not None


def test_missing_item_and_unmapped_id():
    rec = make_rec()
    rec.on_task('PICK wm_009', wall=11.0)                                   # not in wm_ids
    assert rec.snapshots[0]['scene_id'] is None and rec.snapshots[0]['item_pose'] is None
    rec.wm_ids['wm_010'] = 'trash_99'                                       # mapped, not in the message
    rec.on_task('PICK wm_010', wall=11.0)
    assert rec.snapshots[-1]['scene_id'] == 'trash_99' and rec.snapshots[-1]['item_pose'] is None


def test_no_person():
    rec = make_rec(person=False)
    rec.on_task('PICK wm_004', wall=11.0)
    assert rec.snapshots[0]['person'] is None


def test_ekf_pose_when_live():
    rec = make_rec()
    rec.on_odom_global(10.0, 1.01, 2.02, 0.21)
    rec.on_task('PICK wm_004', wall=11.0)
    assert rec.snapshots[0]['robot']['ekf'] == {'x': 1.01, 'y': 2.02, 'yaw': 0.21}


def test_fast_pose_track_on_and_off():
    rec = make_rec(t=0.0)
    rec.pose_track.clear()
    rec.pose_track_next = None
    t = 0.0
    def run(t, t1):
        while t < t1 - 1e-9:
            t = round(t + 0.02, 2)
            rec.on_pose(t, (1.0, 2.0, 0.3), (0, 0, 0, 1), wall=t)
        return t
    t = run(t, 5.0)                                                          # SEARCH: 1 Hz
    slow = len(rec.pose_track)
    assert 5 <= slow <= 6
    rec.on_task('PICK wm_004', wall=t)
    t = run(t, 7.0)                                                          # PICK: 10 Hz
    fast = len(rec.pose_track) - slow
    assert 19 <= fast <= 21
    assert rec.pose_track[slow][0] == 5.02                                   # first sample right after entry
    rec.on_task('CLASSIFY wm_004', wall=t)
    n = len(rec.pose_track)
    run(t, 12.0)                                                             # back to 1 Hz
    assert 4 <= len(rec.pose_track) - n <= 6
    assert rec.pose_track[-1][6] == 'CLASSIFY wm_004' and len(rec.pose_track[-1]) == 8   # same line format


def test_off_when_no_states():
    rec = Recording(dict(RCFG, snapshot_states=[]), 1.5)
    rec.on_pose(1.0, (0, 0, 0.3), (0, 0, 0, 1), wall=1.0)
    rec.on_task('PICK wm_004', wall=1.0)
    rec.on_task('STORE wm_004', wall=1.0)
    assert rec.snapshots == []


def test_snapshots_not_in_recorder_json():
    rec = make_rec()
    rec.on_task('PICK wm_004', wall=11.0)
    snap = rec.snapshot(12.0)
    assert 'snapshots' not in snap and snap['objects'] == {'trash_03': [1.4, 2.0, 0.05], 'shell_01': [1.9, 2.3, 0.05],
                                                         'trash_07': [5.0, 5.0, 0.05]}
