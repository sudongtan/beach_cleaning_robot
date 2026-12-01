"""record_video.py's --until-sim stop rule and the gz_t0 record (D1 demo, notes: D1_demo.md §2b), no gz needed."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
rv = pytest.importorskip('record_video')


def test_no_until_never_stops():
    assert not rv.reached_until(1e6, None)


def test_no_clock_yet_never_stops():
    assert not rv.reached_until(None, 400.0)


def test_stops_at_and_after_until():
    assert not rv.reached_until(399.99, 400.0)
    assert rv.reached_until(400.0, 400.0)
    assert rv.reached_until(400.3, 400.0)


def test_meta_next_to_clip(tmp_path):
    out = tmp_path / 'clip.mp4'
    path = rv.write_meta(str(out), {'gz_t0': 3.42, 'until_sim': 400.0, 'stop_sim': 400.01})
    assert path == str(out) + '.json'
    assert json.loads(Path(path).read_text())['gz_t0'] == 3.42
