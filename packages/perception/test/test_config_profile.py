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
    assert (phys['release_at'], phys['keep_jaws']) == ('above', True)
    assert (phys0['release_at'], phys0['keep_jaws']) == ('lowered', False)
    # everything else is the file's
    assert {k: v for k, v in phys.items() if k not in ('release_at', 'keep_jaws')} == {
        k: v for k, v in phys0.items() if k not in ('release_at', 'keep_jaws')}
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
    (tmp_path / 'config' / 'profiles' / 'p.yaml').write_text('world_model.yaml: {world_model: {startup_hold_s: 1}}\n')
    with pytest.raises(RuntimeError, match='world_model.yaml'):
        config.profile(tmp_path, 'p')
