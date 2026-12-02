"""C3 candidate-rule numbers of tools/far_eval.py and the depth-only far detector of tools/far_detect.py."""
import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

TOOLS = Path(__file__).parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))


def load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f'{name}.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


fe = load('far_eval')
fd = load('far_detect')
A, B, C, D = [0, 0, 10, 10], [50, 50, 60, 60], [100, 100, 110, 110], [200, 200, 210, 210]


def gt(box, obj, group='trash', distance=1.0):
    return {'box': box, 'object': obj, 'group': group, 'distance_m': distance}


def test_candidate_rule_counts():
    manifest = [{'image': 'i0', 'layout': 2004, 'depth': None,
                 'boxes': [gt(A, 'a'), gt(B, 'b', distance=5.0), gt(C, 'c', group='distractor')]}]
    preds = {'i0': [{'box': A, 'score': 0.9}, {'box': B, 'score': 0.8}, {'box': C, 'score': 0.7},
                    {'box': D, 'score': 0.6, 'range_m': 3.0}, {'box': [300, 0, 310, 10], 'score': 0.5, 'range_m': 7.0}]}
    r = fe.score(manifest, preds, 0.02, 4.0, Path('.'))
    assert r['trash_boxes'] == 1 and r['recall'] == 1.0         # b is beyond 4 m: not judged
    assert r['candidates'] == 3                                  # a, c, the bare one at 3 m (b and the 7 m one left out)
    assert math.isclose(r['bare_fraction'], 1 / 3, abs_tol=1e-4)
    assert math.isclose(r['distractor_fraction'], 1 / 3, abs_tol=1e-4)
    assert fe.score(manifest, preds, 0.95, 4.0, Path('.'))['recall'] == 0.0
    assert r['proposed'] == {'2004/a': True, '2004/c': True}


def test_classical_finds_a_box_on_flat_sand():
    cam = {'width': 160, 'height': 120, 'horizontal_fov_rad': 1.2, 'depth_min_m': 0.2, 'depth_max_m': 10.0}
    cfg = {'classical': {'min_height_m': 0.015, 'ransac_iterations': 100, 'ransac_tol_m': 0.01}}
    a = SimpleNamespace(min_height=0.0, depth_noise=0.0, max_range=10.0, jump_m=0.15, min_px=6, box3d=False)
    det = fd.Classical(a, cfg, cam)
    fx, _, cx, cy = det.det.K
    # camera 0.33 m above flat sand, pitched 20 deg down; a 6 cm tall step on the sand 1.5-1.7 m ahead
    h, w = 120, 160
    vv, uu = np.mgrid[0:h, 0:w].astype(float)
    ry, rz = (vv - cy) / fx, np.ones_like(vv)
    p = math.radians(20)
    down = ry * math.cos(p) + rz * math.sin(p)          # ray's downward component per unit optical z
    fwd = rz * math.cos(p) - ry * math.sin(p)
    depth = np.full((h, w), np.inf, np.float32)
    hit = down > 1e-3
    t = 0.33 / down[hit]
    depth[hit] = t
    ground = fwd * 0.33 / np.where(hit, down, 1)
    box = hit & (ground > 1.5) & (ground < 1.7) & (np.abs((uu - cx) / fx * depth) < 0.1)
    depth[box] = (0.33 - 0.06) / down[box]
    out = det(None, depth)
    assert len(out) == 1
    u0, v0, u1, v1 = out[0]['box']
    ys, xs = np.nonzero(box)
    assert u0 <= xs.min() + 1 and u1 >= xs.max() and v0 <= ys.min() + 1 and v1 >= ys.max()


def test_candidate_on_a_truncated_object_is_not_bare_sand():
    big = [0, 300, 640, 480]                                     # a log running off the image: no judged box
    manifest = [{'image': 'i0', 'layout': 2004, 'depth': None, 'boxes': [gt(A, 'a')],
                 'boxes_all': [gt(A, 'a'), gt(big, 'log', group='distractor', distance=0.4)]}]
    preds = {'i0': [{'box': A, 'score': 0.9}, {'box': [100, 350, 200, 400], 'score': 0.8, 'range_m': 0.5},
                    {'box': D, 'score': 0.7, 'range_m': 2.0}]}
    r = fe.score(manifest, preds, 0.02, 4.0, Path('.'))
    assert r['candidates'] == 2 and r['bare_fraction'] == 0.5    # a + the one at D; the log part is neither
