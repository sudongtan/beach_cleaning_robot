"""B6 depth geometry on synthetic depth images: a box on a flat (tilted) sand plane."""

import math

import numpy as np

from perception.depth_geometry import (back_project, quaternion_matrix, from_box_classical, from_mask, intrinsics, ransac_plane)

W, H = 640, 480
K = intrinsics(W, H, 1.2)


def scene(item=True, cam_h=0.6, pitch=math.radians(40), box=((-0.05, 0.05), (1.45, 1.55), 0.06)):
    """Ray-cast depth: camera cam_h above flat sand, pitched down; an axis-aligned box on the sand
    (x: right, along the ground; ground y: forward distance; height). Returns depth and the item mask."""
    us, vs = np.meshgrid(np.arange(W), np.arange(H))
    fx, fy, cx, cy = K
    d_cam = np.stack([(us - cx) / fx, (vs - cy) / fy, np.ones_like(us, float)], axis=-1)
    # optical (x right, y down, z fwd) -> world (x right, y fwd, z up), camera pitched down
    c, s = math.cos(pitch), math.sin(pitch)
    R = np.array([[1, 0, 0], [0, -s, c], [0, -c, -s]])
    d_w = d_cam @ R.T
    o = np.array([0.0, 0.0, cam_h])
    t_ground = np.where(d_w[..., 2] < 0, -o[2] / np.minimum(d_w[..., 2], -1e-9), np.inf)
    t = t_ground.copy()
    mask = np.zeros((H, W), bool)
    if item:
        (x0, x1), (y0, y1), hz = box
        # top face z = hz and the front face y = y0 (enough for a downward-looking camera)
        tt = (hz - o[2]) / np.minimum(d_w[..., 2], -1e-9)
        p = o + d_w * tt[..., None]
        top = (tt > 0) & (p[..., 0] >= x0) & (p[..., 0] <= x1) & (p[..., 1] >= y0) & (p[..., 1] <= y1)
        tf = (y0 - o[1]) / np.where(d_w[..., 1] > 1e-9, d_w[..., 1], np.inf)
        q = o + d_w * tf[..., None]
        front = (tf > 0) & (q[..., 0] >= x0) & (q[..., 0] <= x1) & (q[..., 2] >= 0) & (q[..., 2] <= hz)
        for hit, tv in ((top, tt), (front, tf)):
            closer = hit & (tv < t)
            t = np.where(closer, tv, t)
            mask |= closer
    depth = (t * d_cam[..., 2]).astype(float)               # optical z
    up_optical = R.T @ np.array([0.0, 0.0, 1.0])
    to_world = lambda p: (R @ p) + o                          # noqa: E731
    return depth, mask, up_optical, to_world


def test_back_project_centre_pixel():
    p = back_project([(W - 1) / 2], [(H - 1) / 2], [2.0], K)
    assert np.allclose(p, [[0, 0, 2.0]])


def test_from_mask_finds_the_item():
    depth, mask, up, to_world = scene()
    c, size, yaw = from_mask(mask, depth, K, 0.2, 10.0, up)
    cw = to_world(c)
    assert abs(cw[0]) < 0.01 and 1.44 < cw[1] < 1.56 and 0.0 < cw[2] < 0.07
    assert size[0] < 0.15 and size[1] < 0.15


def test_from_mask_rejects_too_few_pixels():
    depth, mask, up, _ = scene()
    small = np.zeros_like(mask)
    small[240, 320] = True
    assert from_mask(small, depth, K, 0.2, 10.0, up) is None


def test_ransac_plane_on_sand():
    depth, _, up, _ = scene(item=False)
    vs, us = np.mgrid[200:300:4, 200:400:4]
    pts = back_project(us.ravel(), vs.ravel(), depth[vs, us].ravel(), K)
    n, d = ransac_plane(pts)
    assert abs(abs(n @ up) - 1) < 1e-3


def test_classical_box_finds_the_item_above_the_sand():
    depth, mask, up, to_world = scene()
    vs, us = np.nonzero(mask)
    box = (us.min() - 3, vs.min() - 3, us.max() + 4, vs.max() + 4)
    c, size, yaw = from_box_classical(box, depth, K, 0.2, 10.0, up)
    cw = to_world(c)
    assert abs(cw[0]) < 0.01 and 1.44 < cw[1] < 1.57
    assert abs(size[2] - 0.06) < 0.015 and abs(cw[2] - 0.03) < 0.015


def test_classical_box_on_empty_sand_is_none():
    depth, _, up, _ = scene(item=False)
    assert from_box_classical((300, 220, 340, 260), depth, K, 0.2, 10.0, up) is None


def test_quaternion_matrix_turns_about_z():
    s = np.sqrt(0.5)
    assert np.allclose(quaternion_matrix(0.0, 0.0, s, s) @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])


def test_classical_box_top_quantile_ignores_a_noise_spike():
    depth, mask, up, _ = scene()
    vs, us = np.nonzero(mask)
    box = (us.min() - 3, vs.min() - 3, us.max() + 4, vs.max() + 4)
    v, u = vs[len(vs) // 2], us[len(us) // 2]
    depth[v, u] -= 0.08                                      # one top pixel 8 cm towards the camera
    h_max = from_box_classical(box, depth, K, 0.2, 10.0, up)[1][2]
    assert h_max == from_box_classical(box, depth, K, 0.2, 10.0, up, top_quantile=1.0)[1][2]   # default = max
    h_q = from_box_classical(box, depth, K, 0.2, 10.0, up, top_quantile=0.9)[1][2]
    assert h_max > 0.07 and abs(h_q - 0.06) < 0.005
