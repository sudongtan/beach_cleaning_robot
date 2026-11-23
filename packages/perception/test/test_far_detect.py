"""far_detect.py --box3d: a cluster seen only above the min-height threshold gets the box of its whole 3D box,
down to the sand, like the dataset's labels."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from far_detect import Classical  # noqa: E402


def test_box3d_reaches_the_sand():
    from perception.far_classical import FarClassical
    c = Classical.__new__(Classical)
    f = 467.2
    c.det = FarClassical((f, f, 319.5, 239.5), 0.1, 10.0, 0.015, 100, 0.01, 1.0)
    pitch = math.radians(20)
    up = np.array([0, -math.cos(pitch), -math.sin(pitch)])      # optical frame, camera pitched down
    fwd = np.array([0, -math.sin(pitch), math.cos(pitch)])
    right = np.array([1.0, 0, 0])
    h = 0.33

    def pt(x, y, z):
        return x * right + y * fwd + (z - h) * up
    seen = np.array([pt(x, y, z) for x in np.linspace(-0.05, 0.05, 6) for y in np.linspace(2.0, 2.1, 6)
                     for z in np.linspace(0.03, 0.1, 4)])                  # the lowest 3 cm is not seen
    true = np.array([pt(x, y, z) for x in (-0.05, 0.05) for y in (2.0, 2.1) for z in (0.0, 0.1)])
    u, v = f * true[:, 0] / true[:, 2] + 319.5, f * true[:, 1] / true[:, 2] + 239.5
    assert np.allclose(c.box3d(seen, up, h, 480, 640), [u.min(), v.min(), u.max(), v.max()], atol=1e-6)


def test_far_classical_finds_a_box_on_flat_sand():
    """perception.far_classical (the far_classical node's detector): one 10 x 6 x 8 cm box at 2 m on flat sand
    rendered into a depth image -> one candidate, centre within 2 cm, width and height within 2 / 1 cm."""
    from perception.far_classical import FarClassical
    f, h, pitch = 467.2, 0.33, math.radians(20)
    K = (f, f, 319.5, 239.5)
    up = np.array([0, -math.cos(pitch), -math.sin(pitch)])
    fwd = np.array([0, -math.sin(pitch), math.cos(pitch)])
    right = np.array([1.0, 0, 0])
    vv, uu = np.mgrid[0:480, 0:640]
    rays = np.stack([(uu - 319.5) / f, (vv - 239.5) / f, np.ones_like(uu, float)], axis=-1)
    depth = np.full((480, 640), np.inf)
    t = (-h) / (rays @ up)                                    # hits of the plane (z = optical depth)
    depth[t > 0] = t[t > 0]
    lo = np.array([-0.05, 1.97, 0.0])
    hi = np.array([0.05, 2.03, 0.08])                         # (right, fwd, height above sand)
    R = np.stack([right, fwd, up])                            # optical -> (right, fwd, height + h)
    o = R @ np.zeros(3) + np.array([0, 0, h])
    d = R @ rays.reshape(-1, 3).T                             # 3 x N
    with np.errstate(divide='ignore', invalid='ignore'):
        t0 = (lo[:, None] - o[:, None]) / d
        t1 = (hi[:, None] - o[:, None]) / d
    tn, tf = np.nanmax(np.minimum(t0, t1), axis=0), np.nanmin(np.maximum(t0, t1), axis=0)
    hit = (tn <= tf) & (tn > 0)
    flat = depth.reshape(-1)
    flat[hit] = np.minimum(flat[hit], tn[hit])
    depth = flat.reshape(480, 640)
    depth[~np.isfinite(depth) | (depth > 10)] = np.inf
    det = FarClassical(K, 0.1, 10.0, 0.015, 100, 0.01, 1.0)
    out = det(depth.astype(np.float32))
    assert len(out) == 1
    c = R @ out[0]['centre'] + np.array([0, 0, h])
    assert np.allclose(c, [0.0, 2.0, 0.04], atol=0.02)
    assert abs(max(out[0]['size'][:2]) - 0.10) < 0.02    # the depth side is the visible part's (coarse from far)
    assert abs(out[0]['size'][2] - 0.08) < 0.01
