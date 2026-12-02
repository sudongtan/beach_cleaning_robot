"""Depth geometry for the camera detectors (B6), pure numpy: no ROS, no model.

Pixels + depth -> 3D points in the camera's optical frame (REP 103: x right, y down, z forward),
then two ways to get an item's centre, size and yaw from a 2D detection:
  - from_mask (perception:=yoloe): the depth pixels under the segmentation mask (eroded, median depth,
    outliers cut) -> the points' centroid; size / yaw from the extent in the ground plane (PCA)
  - from_box_classical (perception:=classical): in the detection box, fit the sand as a plane by RANSAC
    on the box's border ring, keep the points above it, take the largest connected blob
Both return None when there is too little depth support. Sizes are coarse (from a distance); grasping
(B8) refines them close up.
"""

import math

import numpy as np
from scipy import ndimage


def quaternion_matrix(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def intrinsics(width, height, hfov):
    """fx = fy, cx, cy of a pinhole camera with square pixels (Gazebo cameras)."""
    f = width / (2.0 * math.tan(hfov / 2.0))
    return f, f, (width - 1) / 2.0, (height - 1) / 2.0


def back_project(us, vs, depth, K):
    """Pixel columns us, rows vs with depths (m) -> (n, 3) points in the optical frame."""
    fx, fy, cx, cy = K
    z = np.asarray(depth, float)
    return np.stack([(np.asarray(us) - cx) * z / fx, (np.asarray(vs) - cy) * z / fy, z], axis=1)


def valid(depth, near, far):
    return np.isfinite(depth) & (depth >= near) & (depth <= far)


def footprint(points, up):
    """(centre (3), size (x, y, z), yaw) of points: yaw / length / width from PCA in the plane normal to
    `up` (unit vector, optical frame), height along up. Yaw is the main axis' angle in that plane."""
    c = points.mean(axis=0)
    d = points - c
    h = d @ up
    plane = d - np.outer(h, up)
    # an orthonormal basis (e1, e2) of the plane
    e1 = np.cross(up, [0.0, 0.0, 1.0])
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(up, [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    xy = np.stack([plane @ e1, plane @ e2], axis=1)
    if len(xy) >= 3:
        w, v = np.linalg.eigh(np.cov(xy.T))
        main = v[:, np.argmax(w)]
    else:
        main = np.array([1.0, 0.0])
    yaw = math.atan2(main[1], main[0])
    along = xy @ main
    across = xy @ np.array([-main[1], main[0]])
    size = (float(np.ptp(along)), float(np.ptp(across)), float(np.ptp(h)))
    return c, size, yaw


def from_mask(mask, depth, K, near, far, up, erode_px=2, min_points=15):
    """Centre / size / yaw of a segmented item: the mask's depth pixels (eroded so edge pixels, which
    often hit the sand behind, don't count), depths within 3 robust sigmas of the median."""
    m = ndimage.binary_erosion(mask, iterations=erode_px) if erode_px else mask
    if m.sum() < min_points:
        m = mask
    vs, us = np.nonzero(m & valid(depth, near, far))
    if len(us) < min_points:
        return None
    z = depth[vs, us]
    med = np.median(z)
    mad = np.median(np.abs(z - med)) * 1.4826 + 1e-3
    keep = np.abs(z - med) <= 3 * mad
    if keep.sum() < min_points:
        return None
    return footprint(back_project(us[keep], vs[keep], z[keep], K), up)


def ransac_plane(points, iterations=100, tol=0.01, seed=0):
    """(normal, d) of the plane n.p + d = 0 with the most inliers within tol, or None."""
    if len(points) < 3:
        return None
    rng = np.random.default_rng(seed)
    best, best_n = None, -1
    for _ in range(iterations):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n /= norm
        d = -n @ a
        count = int((np.abs(points @ n + d) < tol).sum())
        if count > best_n:
            best, best_n = (n, d), count
    if best is None:
        return None
    n, d = best
    inl = points[np.abs(points @ n + d) < tol]           # refit on the inliers (least squares)
    if len(inl) >= 3:
        c = inl.mean(axis=0)
        n = np.linalg.svd(inl - c, full_matrices=False)[2][-1]   # reduced: same Vt, no N x N U (~200 ms at 4000 points)
        d = -n @ c
    return n, d


def from_box_classical(box, depth, K, near, far, up_hint, ring_px=6, min_height=0.015, min_points=15,
                       ransac_iterations=100, ransac_tol=0.01, return_mask=False, centre_mode='mean',
                       top_quantile=1.0):
    """Centre / size / yaw of the item in a detection box (u0, v0, u1, v1) without a mask: the sand is
    the plane through the box's border ring (RANSAC), the item the largest connected set of pixels
    more than min_height above it. return_mask: also the blob (image-sized bool) and the plane (n, d)
    (C4 close look). centre_mode 'mid': the footprint rectangle's middle instead of the points' mean (the
    camera sees the item's near side, which pulls the mean towards it). top_quantile: the height is this
    quantile of the blob's heights above the plane (1.0 = the max; below 1 it is robust to depth noise,
    which pushes the max up)."""
    h, w = depth.shape
    u0, v0, u1, v1 = (int(round(x)) for x in box)
    U0, V0 = max(0, u0 - ring_px), max(0, v0 - ring_px)
    U1, V1 = min(w, u1 + ring_px), min(h, v1 + ring_px)
    if U1 - U0 < 3 or V1 - V0 < 3:
        return None
    patch = depth[V0:V1, U0:U1]
    ok = valid(patch, near, far)
    vv, uu = np.mgrid[V0:V1, U0:U1]
    inner = (uu >= u0) & (uu < u1) & (vv >= v0) & (vv < v1)
    ring = ok & ~inner
    if ring.sum() < 10:
        return None
    ring_pts = back_project(uu[ring], vv[ring], patch[ring], K)
    plane = ransac_plane(ring_pts, ransac_iterations, ransac_tol)
    if plane is None:
        return None
    n, d = plane
    if n @ up_hint < 0:                                  # the normal points up, out of the sand
        n, d = -n, -d
    cand = ok & inner
    pts_all = back_project(uu[cand], vv[cand], patch[cand], K)
    above = np.zeros_like(cand)
    above[cand] = (pts_all @ n + d) > min_height
    labels, k = ndimage.label(above)
    if k == 0:
        return None
    sizes = ndimage.sum(above, labels, range(1, k + 1))
    blob = labels == (1 + int(np.argmax(sizes)))
    if blob.sum() < min_points:
        return None
    pts = back_project(uu[blob], vv[blob], patch[blob], K)
    centre, size, yaw = footprint(pts, n)
    if centre_mode == 'mid':
        centre = footprint_mid(pts, n, yaw)
    # the visible top surface: put the centre half the height down, onto the item's middle
    hb = pts @ n + d
    height = float(np.max(hb) if top_quantile >= 1.0 else np.quantile(hb, top_quantile))
    centre = centre - n * (centre @ n + d - height / 2)
    if return_mask:
        mask = np.zeros(depth.shape, bool)
        mask[V0:V1, U0:U1] = blob
        return centre, (size[0], size[1], height), yaw, mask, (n, d)
    return centre, (size[0], size[1], height), yaw


def footprint_mid(points, up, yaw):
    """The middle of the points' footprint rectangle (axes from footprint()'s yaw) in the plane normal to up,
    at the points' mean height."""
    c = points.mean(axis=0)
    d = points - c
    e1 = np.cross(up, [0.0, 0.0, 1.0])
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(up, [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    a1 = math.cos(yaw) * e1 + math.sin(yaw) * e2
    a2 = np.cross(up, a1)
    s1, s2 = d @ a1, d @ a2
    return c + a1 * (s1.max() + s1.min()) / 2 + a2 * (s2.max() + s2.min()) / 2
