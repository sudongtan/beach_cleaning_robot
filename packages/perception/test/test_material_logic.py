"""Unit tests for the material classifier logic (perception/material_logic.py), on small made-up data."""
import numpy as np
import pytest

from perception.material_logic import (NearestCentroids, best, choose_threshold, clip_probs, color_features,
                                       confusion, contamination, crop, hsv, normalize, softmax, split_views, text_ensemble, to_bins)

RULES = {'pet': 'recyclable', 'metal': 'recyclable', 'glass': 'recyclable', 'residual': 'residual'}
CLASSES = ['glass', 'metal', 'pet', 'residual']


def test_crop_takes_image_fractions():
    img = np.zeros((100, 200, 3))
    assert crop(img, {'u': [0.25, 0.75], 'v': [0.1, 0.5]}).shape == (40, 100, 3)


def test_softmax_sums_to_one_and_survives_large_values():
    p = softmax([1000.0, 1001.0])
    assert p.sum() == pytest.approx(1.0) and p[1] > p[0]


def test_text_ensemble_averages_each_groups_prompts():
    prompts = normalize(np.array([[1.0, 0.1], [1.0, -0.1], [0.0, 1.0]]))
    c = text_ensemble(prompts, [[0, 1], [2]])
    assert c[0] == pytest.approx([1.0, 0.0]) and c[1] == pytest.approx([0.0, 1.0])


def test_clip_probs_prefers_the_nearest_text():
    p = clip_probs([2.0, 0.1], np.array([[1.0, 0.0], [0.0, 1.0]]), 100.0)
    assert p[0] > 0.99


def test_hsv_of_pure_colours():
    rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255]]], np.uint8)
    h, s, v = hsv(rgb)
    assert h[0] == pytest.approx([0.0, 1 / 3, 2 / 3, 0.0])
    assert s[0] == pytest.approx([1, 1, 1, 0]) and v[0] == pytest.approx(1.0)


def test_color_features_shine_and_grey_share():
    white = np.full((10, 10, 3), 250, np.uint8)
    red = np.zeros((10, 10, 3), np.uint8)
    red[..., 0] = 200
    w, r = color_features(white), color_features(red)
    assert len(w) == 10 and w[6] == pytest.approx(1.0) and w[7] == pytest.approx(1.0)
    assert r[6] == 0.0 and r[7] == 0.0 and r[0] == pytest.approx(1.0, abs=1e-6)


def test_nearest_centroids_fit_probs_and_file(tmp_path):
    X = [[0.0, 0.0], [0.2, 0.0], [5.0, 5.0], [5.2, 5.0]]
    m = NearestCentroids.fit(X, ['a', 'a', 'b', 'b'], ['a', 'b'])
    assert best(m.probs([0.1, 0.0]), m.classes)[0] == 'a'
    path = tmp_path / 'm.npz'
    m.save(path)
    n = NearestCentroids.load(path)
    assert n.classes == ['a', 'b'] and n.probs([5.1, 5.0]) == pytest.approx(m.probs([5.1, 5.0]))


def test_confusion_counts():
    m = confusion(['pet', 'pet', 'glass'], ['pet', 'glass', 'glass'], CLASSES)
    assert m[CLASSES.index('pet'), CLASSES.index('glass')] == 1 and m.sum() == 3


def test_low_confidence_goes_to_the_fallback_bin():
    assert to_bins(['pet', 'pet'], [0.9, 0.3], 0.6, RULES, 'residual') == ['recyclable', 'residual']


def test_contamination_counts_residual_items_in_the_recyclable_bin():
    assert contamination(['residual', 'pet', 'metal', 'pet'], ['recyclable'] * 3 + ['residual'], RULES) == (1 / 3, 3)
    assert contamination(['pet'], ['residual'], RULES) == (None, 0)


def test_choose_threshold_is_the_lowest_that_meets_the_limit():
    y = ['residual', 'pet', 'pet', 'pet']
    assert choose_threshold(y, ['pet'] * 4, [0.5, 0.9, 0.9, 0.9], RULES, 'residual', 0.1) == pytest.approx(0.51)


def test_choose_threshold_none_when_only_residual_output_meets_it():
    assert choose_threshold(['residual'], ['pet'], [0.99], RULES, 'residual', 0.1, grid=[0.0, 0.5]) is None


def test_split_views_halves_every_item():
    rows = [{'item': i, 'view': v} for i in ('a', 'b') for v in (3, 1, 2, 0)]
    cal, judged = split_views(rows)
    assert sorted((r['item'], r['view']) for r in cal) == [('a', 0), ('a', 2), ('b', 0), ('b', 2)]
    assert sorted((r['item'], r['view']) for r in judged) == [('a', 1), ('a', 3), ('b', 1), ('b', 3)]
