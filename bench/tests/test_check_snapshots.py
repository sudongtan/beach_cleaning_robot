"""check_snapshots.check_edges (R1.5 (a)): item-level PLACE entries inside one state event entry."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from check_snapshots import check_edges, entries  # noqa: E402

STATES = ['PICK', 'STORE', 'PLACE', 'PUT_BACK']


def ev(t, state, item=''):
    return {'t': t, 'event': 'state', 'state': state, 'item': item}


def sn(t, edge, state, item=None):
    return {'t': t, 'edge': edge, 'state': state, 'item': item}


EVENTS = [ev(10.0, 'PICK', 'wm_1'), ev(20.0, 'STORE', 'wm_1'), ev(30.0, 'GO_TO_BIN'), ev(40.0, 'PLACE'),
          ev(60.0, 'SEARCH')]
PLACES = [(50.0, 'wm_1')]
GOOD = [sn(9.98, 'enter', 'PICK', 'wm_1'), sn(20.0, 'exit', 'PICK', 'wm_1'),
        sn(20.0, 'enter', 'STORE', 'wm_1'), sn(30.0, 'exit', 'STORE', 'wm_1'),
        sn(40.0, 'enter', 'PLACE'), sn(40.1, 'exit', 'PLACE'),
        sn(40.1, 'enter', 'PLACE', 'wm_1'), sn(50.0, 'exit', 'PLACE', 'wm_1'),
        sn(50.0, 'enter', 'PLACE'), sn(60.0, 'exit', 'PLACE')]


def test_entries_windows():
    ent = entries(EVENTS, STATES)
    assert [(t, s, i) for t, s, i, _ in ent] == [(10.0, 'PICK', 'wm_1'), (20.0, 'STORE', 'wm_1'), (40.0, 'PLACE', None)]
    assert ent[-1][3] == 60.0


def test_place_split_passes():
    errs, n = check_edges(entries(EVENTS, STATES), GOOD, PLACES, 'SEARCH')
    assert errs == [] and n == 5


def test_missing_exit_fails():
    snaps = GOOD[:3] + GOOD[4:]
    errs, _ = check_edges(entries(EVENTS, STATES), snaps, PLACES, 'SEARCH')
    assert errs


def test_missing_entry_fails():
    errs, _ = check_edges(entries(EVENTS, STATES), GOOD[2:], PLACES, 'SEARCH')
    assert any('no snapshot entry' in e for e in errs)


def test_place_item_without_place_event_fails():
    errs, _ = check_edges(entries(EVENTS, STATES), GOOD, [(50.0, 'wm_2')], 'SEARCH')
    assert any('snapshot item wm_1' in e for e in errs) and any('place wm_2' in e for e in errs)


def test_open_last_entry_only_in_end_state():
    snaps = GOOD[:-1]
    assert check_edges(entries(EVENTS[:-1], STATES), snaps, PLACES, 'PLACE')[0] == []
    assert check_edges(entries(EVENTS[:-1], STATES), snaps, PLACES, 'STORE')[0]
