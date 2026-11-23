"""bench/runner.py: per-seed sim caps (bench.yaml limits.sim_s_per_seed, D1) and the stop script per sim."""

import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runner  # noqa: E402


def fake(base, per_seed):
    return types.SimpleNamespace(base_lim=dict(base), per_seed_sim_s=per_seed)


def test_per_seed_cap():
    r = fake({'sim_s': 3600, 'wall_min': 200}, {1: 3344.06, 7: 3061.74})
    assert runner.Runner.limits_for(r, 1) == {'sim_s': 3344.06, 'wall_min': 200}
    assert runner.Runner.limits_for(r, 0) == {'sim_s': 3600, 'wall_min': 200}
    assert r.base_lim['sim_s'] == 3600                 # the base limits stay untouched


def test_stop_scripts_exist_with_the_same_contract():
    assert set(runner.SIMS) == {'gazebo', 'isaac'}
    for path in runner.STOP_SIM.values():
        assert path.is_file()
        assert 'remaining:' in path.read_text()


def test_bench_yaml_default_has_no_per_seed_caps():
    import yaml
    lim = yaml.safe_load((runner.REPO / 'bench' / 'bench.yaml').read_text())['bench']['limits']
    assert lim.get('sim_s_per_seed') == {}
