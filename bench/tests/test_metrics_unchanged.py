"""R1.4: a recorder change must not move any number. Recomputes bench/metrics.py from the stored inputs
(task events + recorder snapshot) of b5_single runs and compares with the stored run JSON. Skips where the
run's log dir (git-ignored results/bench/) isn't on this machine."""
import json
import sys
from pathlib import Path

import pytest
import yaml

BENCH = Path(__file__).resolve().parents[1]
REPO = BENCH.parent
sys.path.insert(0, str(BENCH))
import metrics  # noqa: E402

RUNS = ['b5_single_s0', 'b5_single_s7']


@pytest.mark.parametrize('run', RUNS)
def test_metrics_identical(run):
    path = REPO / 'results' / 'runs' / f'{run}.json'
    if not path.exists():
        pytest.skip(f'{path} missing')
    res = json.loads(path.read_text())
    events_path = REPO / res['log_dir'] / f'{run}.jsonl'
    if not events_path.exists():
        pytest.skip(f'{events_path} missing')
    cfg = yaml.safe_load(open(BENCH / 'bench.yaml'))['metrics']
    scenes = {s['seed']: s for s in yaml.safe_load(open(BENCH / 'scenes.yaml'))['scenes']}
    rules = yaml.safe_load(open(REPO / 'config' / 'sorting_rules.yaml'))['sorting']['rules']
    m = metrics.run_metrics(metrics.load_events(events_path), res['recorder'], scenes[res['seed']], rules, cfg,
                            res['end_reason'])
    assert json.loads(json.dumps(m)) == res['metrics']
