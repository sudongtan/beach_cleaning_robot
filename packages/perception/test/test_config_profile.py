"""Row config profiles (c_all): config/profiles/<name>.yaml merged over config/<file> by config.read."""

from pathlib import Path

import pytest
import yaml

from perception import config

REPO = Path(__file__).resolve().parents[3]


def raw(name):
    return yaml.safe_load(open(REPO / 'config' / name))


def test_no_profile_reads_the_file_as_it_is(monkeypatch):
    monkeypatch.delenv('BEACH_PROFILE', raising=False)
    for name in config.PROFILED:
        assert config.read(REPO, name) == raw(name)
    monkeypatch.setenv('BEACH_PROFILE', '')
    assert config.read(REPO, 'task.yaml') == raw('task.yaml')


def test_c_all_profile_sets_the_rows_keys_only(monkeypatch):
    monkeypatch.setenv('BEACH_PROFILE', 'c_all')
    task, grasp = config.read(REPO, 'task.yaml'), config.read(REPO, 'grasping.yaml')
    assert raw('task.yaml')['task']['fsm']['escape']['trail_frame'] == 'map'      # the default stays
    assert task['task']['fsm']['escape']['trail_frame'] == 'odom'
    phys, phys0 = grasp['grasping']['physics'], raw('grasping.yaml')['grasping']['physics']
    row = ('release_at', 'keep_jaws', 'report_miss')
    assert tuple(phys[k] for k in row) == ('above', True, True)
    assert tuple(phys0[k] for k in row) == ('lowered', False, False)
    assert (grasp['grasping']['object_from_pick'], raw('grasping.yaml')['grasping']['object_from_pick']) == (True, False)
    # everything else is the file's
    assert {k: v for k, v in phys.items() if k not in row} == {k: v for k, v in phys0.items() if k not in row}
    assert {k: v for k, v in grasp['grasping'].items() if k not in ('physics', 'object_from_pick')} == {
        k: v for k, v in raw('grasping.yaml')['grasping'].items() if k not in ('physics', 'object_from_pick')}
    esc, esc0 = task['task']['fsm']['escape'], raw('task.yaml')['task']['fsm']['escape']
    assert {**esc, 'trail_frame': 'map'} == esc0
    assert {k: v for k, v in task['task']['fsm'].items() if k != 'escape'} == {
        k: v for k, v in raw('task.yaml')['task']['fsm'].items() if k != 'escape'}


def test_merge_rejects_keys_the_config_lacks():
    assert config.merge({'a': {'b': 1, 'c': 2}}, {'a': {'b': 3}}) == {'a': {'b': 3, 'c': 2}}
    with pytest.raises(KeyError, match='a.x'):
        config.merge({'a': {'b': 1}}, {'a': {'x': 3}})


def test_profile_naming_an_unwired_file_is_an_error(tmp_path):
    (tmp_path / 'config' / 'profiles').mkdir(parents=True)
    (tmp_path / 'config' / 'profiles' / 'p.yaml').write_text('sensors.yaml: {camera: {fps: 1}}\n')
    with pytest.raises(RuntimeError, match='sensors.yaml'):
        config.profile(tmp_path, 'p')


def test_c_all_profile_lets_far_classical_candidates_into_the_world_model(monkeypatch):
    monkeypatch.delenv('BEACH_PROFILE', raising=False)
    assert 'candidate' not in config.read(REPO, 'world_model.yaml')['world_model']['item_classes']
    monkeypatch.setenv('BEACH_PROFILE', 'c_all')
    wm, wm0 = config.read(REPO, 'world_model.yaml')['world_model'], raw('world_model.yaml')['world_model']
    assert wm['item_classes'] == ['trash', 'distractor', 'candidate']
    assert {**wm, 'item_classes': wm0['item_classes']} == wm0
