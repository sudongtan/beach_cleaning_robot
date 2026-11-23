"""Rule counters of tools/eval_detection.py (C3 check 1)."""
import importlib.util
from collections import defaultdict
from pathlib import Path

spec = importlib.util.spec_from_file_location('eval_detection', Path(__file__).parents[1] / 'tools' / 'eval_detection.py')
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def pred(box, group='trash', phrase='plastic bottle', score=0.9):
    return {'box': box, 'group': group, 'phrase': phrase, 'score': score}


def gt(box, group='trash', phrase='plastic bottle', distance=1.0):
    return {'box': box, 'group': group, 'phrase': phrase, 'distance_m': distance}


A, B, C = [0, 0, 10, 10], [50, 50, 60, 60], [100, 100, 110, 110]


def counts(preds, gts, within=4.0):
    n = defaultdict(int)
    ev.add_rule_counts(n, preds, gts, within)
    return ev.rule_numbers(n, within)


def test_another_trash_phrase_on_a_trash_box_counts():
    r = counts([pred(A, phrase='glass bottle')], [gt(A)])
    assert (r['tp'], r['fp'], r['fn']) == (1, 0, 0)


def test_prediction_on_nothing_is_a_false_positive_and_a_miss_is_counted():
    r = counts([pred(B)], [gt(A)])
    assert (r['tp'], r['fp'], r['fn']) == (0, 1, 1)


def test_box_beyond_the_limit_is_ignored_not_scored():
    r = counts([pred(A), pred(B)], [gt(A, distance=5.0), gt(B, distance=5.0)])
    assert (r['tp'], r['fp'], r['fn'], r['ignored_beyond']) == (0, 0, 0, 2)
    assert counts([], [gt(A, distance=5.0)])['fn'] == 0


def test_trash_prediction_on_a_distractor_is_a_false_positive_and_confusion():
    r = counts([pred(C)], [gt(C, group='distractor', phrase='rock')])
    assert (r['tp'], r['fp'], r['distractors'], r['distractors_as_trash']) == (0, 1, 1, 1.0)


def test_duplicate_on_one_box_is_a_false_positive():
    r = counts([pred(A), pred(A, score=0.5)], [gt(A)])
    assert (r['tp'], r['fp']) == (1, 1)
