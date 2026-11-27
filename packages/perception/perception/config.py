"""Loads the repo config files the perception nodes need (parameter `repo`).

`read(repo, name)` is config/<name> with the row profile merged over it: environment BEACH_PROFILE=<profile>
(Makefile PROFILE=, bench.yaml components `profile`) names config/profiles/<profile>.yaml, which maps a config
file name to the keys it overrides, e.g. {'task.yaml': {'task': {'fsm': {'escape': {'trail_frame': 'odom'}}}}}.
Unset or empty = the file as it is (every default unchanged; c_all brief). Only the files in PROFILED are read
through it; a profile naming another file, or a key the file doesn't have, is an error (never silently ignored).
"""

import os
from pathlib import Path

import yaml

PROFILED = ('task.yaml', 'grasping.yaml', 'world_model.yaml')   # the files whose readers use read()


def merge(base, over, path=''):
    """`over` merged into a copy of `base`: dicts recursively, anything else replaced; keys must exist in base."""
    out = dict(base)
    for k, v in over.items():
        if k not in base:
            raise KeyError(f'profile key {path}{k} is not in the config')
        out[k] = merge(base[k], v, f'{path}{k}.') if isinstance(v, dict) and isinstance(base[k], dict) else v
    return out


def profile(repo, name=None):
    """The overrides of profile `name` (default: $BEACH_PROFILE) as {file: keys}; {} without one."""
    name = os.environ.get('BEACH_PROFILE', '') if name is None else name
    if not name:
        return {}
    over = yaml.safe_load(open(Path(repo) / 'config' / 'profiles' / f'{name}.yaml')) or {}
    unknown = set(over) - set(PROFILED)
    if unknown:
        raise RuntimeError(f'profile {name}: {sorted(unknown)} not read through config.read (PROFILED: {PROFILED})')
    return over


def read(repo, name, profile_name=None):
    """config/<name> with the profile's overrides for it merged in (see the module doc)."""
    data = yaml.safe_load(open(Path(repo) / 'config' / name))
    over = profile(repo, profile_name).get(name)
    return merge(data, over) if over else data


def load(repo):
    if not repo:
        raise RuntimeError('parameter repo (repository root) is required')
    repo = Path(repo)
    objects = yaml.safe_load(open(repo / 'sim' / 'common' / 'objects.yaml'))
    return {
        'camera': yaml.safe_load(open(repo / 'config' / 'sensors.yaml'))['camera'],
        'perception': yaml.safe_load(open(repo / 'config' / 'perception.yaml'))['perception'],
        'sorting': yaml.safe_load(open(repo / 'config' / 'sorting_rules.yaml'))['sorting'],
        'materials': {s['material'] for s in objects['trash'].values()},
        'objects': objects,
    }
