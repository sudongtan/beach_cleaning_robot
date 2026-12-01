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


# D1_questions.md 10: per-sim limits (bench.yaml limits_by_sim). Gazebo's limits stay as they were; Isaac's wall
# limits give about the same sim time at its RTF.
GAZEBO_LIMITS = {'sim_s': 3600, 'wall_min': 200, 'stall_s': 600, 'stall_move_m': 0.5, 'startup_s': 300,
                 'dead_after_s': 120, 'sim_s_per_seed': {}}      # bench.yaml before the patch (b5_single's)
RTF_GAZEBO, RTF_ISAAC = 0.28, 0.143                              # b5_single mean; D1 probes 2026-11-25


def _bench_cfg():
    import yaml
    return yaml.safe_load((runner.REPO / 'bench' / 'bench.yaml').read_text())['bench']


def test_gazebo_limits_unchanged():
    assert runner.sim_limits(_bench_cfg(), 'gazebo') == GAZEBO_LIMITS


def test_isaac_limits_give_gazebo_sim_time():
    lim = runner.sim_limits(_bench_cfg(), 'isaac')
    assert lim['stall_s'] * RTF_ISAAC >= 0.95 * GAZEBO_LIMITS['stall_s'] * RTF_GAZEBO     # ~168 sim s of no progress
    assert lim['startup_s'] >= 900
    assert lim['wall_min'] * 60 * 0.12 >= lim['sim_s']           # the sim cap ends the run, not the wall backstop
    assert {k: v for k, v in lim.items() if k not in ('stall_s', 'startup_s', 'wall_min')} == \
        {k: v for k, v in GAZEBO_LIMITS.items() if k not in ('stall_s', 'startup_s', 'wall_min')}


def test_unknown_override_is_refused():
    import pytest
    cfg = {'limits': {'stall_s': 600}, 'limits_by_sim': {'isaac': {'stal_s': 1200}}}
    with pytest.raises(SystemExit):
        runner.sim_limits(cfg, 'isaac')
    assert runner.sim_limits({'limits': {'stall_s': 600}}, 'isaac') == {'stall_s': 600}   # no entry: unchanged
