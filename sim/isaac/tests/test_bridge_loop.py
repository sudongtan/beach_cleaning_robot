"""bridge_loop.Schedule: fixed-rate publishing on sim time (the clock throttle, GT pose, items, IMU)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bridge_loop  # noqa: E402


@pytest.mark.parametrize('hz,physics_hz', [(100, 1000), (50, 1000), (200, 1000), (20, 1000), (30, 1000)])
def test_rate_on_physics_steps(hz, physics_hz):
    s = bridge_loop.Schedule(hz)
    ticks = [k / physics_hz for k in range(10 * physics_hz) if s.due(k / physics_hz)]
    assert len(ticks) == pytest.approx(10 * hz, abs=1)          # rate over 10 s of sim time
    gaps = [b - a for a, b in zip(ticks, ticks[1:])]
    assert max(gaps) <= 1.0 / hz + 1.0 / physics_hz + 1e-9       # never late by more than one step


def test_monotonic_and_first_at_zero():
    s = bridge_loop.Schedule(100)
    ticks = [k * 1e-3 for k in range(1000) if s.due(k * 1e-3)]
    assert ticks[0] == 0.0
    assert all(b > a for a, b in zip(ticks, ticks[1:]))


def test_no_burst_after_a_long_step():
    s = bridge_loop.Schedule(100)
    assert s.due(0.0)
    assert s.due(5.0)                 # 5 s gap: one event, then the grid restarts
    assert not s.due(5.005)
    assert s.due(5.01)


def test_stamp():
    from types import SimpleNamespace
    T = lambda sec, nanosec: SimpleNamespace(sec=sec, nanosec=nanosec)  # noqa: E731
    st = bridge_loop.stamp(T, 12.3456789)
    assert (st.sec, st.nanosec) == (12, 345678900)
    st = bridge_loop.stamp(T, 0.9999999999)
    assert (st.sec, st.nanosec) == (1, 0)          # rounds up, never back to 0 s
