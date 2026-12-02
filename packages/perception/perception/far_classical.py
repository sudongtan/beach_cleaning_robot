"""Depth-only far detector (C3, perception:=far_classical; tools/far_detect.py --variant classical).

One RANSAC sand plane over the whole depth image, the pixels more than min_height_m above it, connected
components (4-neighbour, split at depth jumps > jump_m), size limits from sim/common/objects.yaml. Every
cluster is a class-agnostic candidate (the close look decides, C4): score = its top height / 0.1 m (capped
at 1), image box (the 3D box's projection with box3d, else the pixels' box), 3D centre, size and yaw in the
optical frame (footprint PCA in the sand plane, centre half the top height above the sand).
"""

import numpy as np
from scipy import ndimage

from perception import depth_geometry as dg


class FarClassical:

    def __init__(self, K, near, far, min_height, ransac_iterations, ransac_tol, max_extent, min_px=6,
                 jump_m=0.15, max_range=10.0, box3d=True, max_top_m=0.6, seed=0):
        self.K, self.near, self.far = K, near, min(far, max_range)
        self.min_h, self.iters, self.tol = min_height, ransac_iterations, ransac_tol
        self.max_extent, self.min_px, self.jump_m, self.box3d, self.max_top = max_extent, min_px, jump_m, box3d, max_top_m
        self.rng = np.random.default_rng(seed)

    def cluster_box(self, p, n, d, h, w):
        """The cluster's 3D box: footprint (PCA rectangle in the sand plane) from the sand up to its top.
        Returns (image box or None, centre, size, yaw about n from the plane basis' e1)."""
        hgt = p @ n + d
        e1 = np.cross(n, [0.0, 0.0, 1.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        xy = np.stack([p @ e1, p @ e2], axis=1)          # the points dropped onto the sand plane
        c = xy.mean(axis=0)
        v = np.linalg.eigh(np.cov((xy - c).T))[1] if len(xy) >= 3 else np.eye(2)
        a = (xy - c) @ v
        lo, hi = a.min(axis=0), a.max(axis=0)
        top = float(hgt.max())
        mid = c + v @ ((lo + hi) / 2)
        centre = mid[0] * e1 + mid[1] * e2 + (top / 2 - d) * n
        size = (float(hi[0] - lo[0]), float(hi[1] - lo[1]), top)
        yaw = float(np.arctan2(v[1, 0], v[0, 0]))
        P = np.array([(q[0] * e1 + q[1] * e2) + (z - d) * n
                      for q in (c + v @ np.array([i, j]) for i in (lo[0], hi[0]) for j in (lo[1], hi[1]))
                      for z in (0.0, top)])
        if (P[:, 2] < 0.1).any():
            return None, centre, size, yaw
        fx, fy, cx, cy = self.K
        u, vv = fx * P[:, 0] / P[:, 2] + cx, fy * P[:, 1] / P[:, 2] + cy
        box = [float(max(0, u.min())), float(max(0, vv.min())), float(min(w, u.max())), float(min(h, vv.max()))]
        return box, centre, size, yaw

    def __call__(self, depth):
        h, w = depth.shape
        ok = dg.valid(depth, self.near, self.far)
        vv, uu = np.nonzero(ok)
        if len(uu) < 100:
            return []
        pts = dg.back_project(uu, vv, depth[vv, uu], self.K)
        sample = pts[self.rng.choice(len(pts), min(4000, len(pts)), replace=False)]
        plane = dg.ransac_plane(sample, self.iters, self.tol)
        if plane is None:
            return []
        n, d = plane
        if n[1] > 0:                                     # optical frame: y down, the sand normal points up (-y)
            n, d = -n, -d
        hgt = pts @ n + d
        above = np.zeros((h, w), bool)
        above[vv, uu] = hgt > self.min_h
        hmap = np.zeros((h, w), np.float32)
        hmap[vv, uu] = hgt
        # split at depth jumps: an item in front of another is a separate cluster
        dz = np.zeros((h, w), bool)
        dz[:, 1:] |= np.abs(np.diff(depth, axis=1)) > self.jump_m
        dz[1:, :] |= np.abs(np.diff(depth, axis=0)) > self.jump_m
        labels, _ = ndimage.label(above & ~dz)
        out = []
        for i, sl in enumerate(ndimage.find_objects(labels), 1):
            if sl is None:
                continue
            m = labels[sl] == i
            if m.sum() < self.min_px:
                continue
            ys, xs = np.nonzero(m)
            us, vs = xs + sl[1].start, ys + sl[0].start
            p = dg.back_project(us, vs, depth[vs, us], self.K)
            ext = float(np.max(np.ptp(p, axis=0)))
            top = float(hmap[vs, us].max())
            if ext > self.max_extent or top > self.max_top:  # no trash or distractor is longer or taller
                continue
            box3, centre, size, yaw = self.cluster_box(p, n, d, h, w)
            box = [float(us.min()), float(vs.min()), float(us.max() + 1), float(vs.max() + 1)]
            out.append({'box': box3 if self.box3d and box3 else box, 'score': float(min(1.0, top / 0.1)),
                        'range_m': round(float(np.median(depth[vs, us])), 3),
                        'centre': centre, 'size': size, 'yaw': yaw})
        return out


def max_extent(objects):
    """The longest object (driftwood) + 0.1 m margin, from sim/common/objects.yaml's footprint radii."""
    r = [s['footprint_radius'] for sec in ('trash', 'distractors') for s in objects[sec].values()]
    return 2 * max(r) + 0.1
