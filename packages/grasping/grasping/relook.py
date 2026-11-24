"""Camera re-look at the show pose (C6 step 2, notes/briefs/C6-C5.md Phase 3), plain Python.

At the show pose the head camera sees the jaws (the C5 crops are taken there). Something is held when the depth
between the jaw tips reads about the tips' own distance; with empty jaws the camera sees past them (the beach,
the basket). The window is the jaw gap less a finger width each side, square, around the tips' midpoint, projected
with the pinhole model of config/sensors.yaml (as training/c5_crops.py). Reports the median depth in the window
minus the tips' depth (m): near 0 held, large empty.
"""

import math

import numpy as np


def project(p_opt, cam):
    """Pixel (u, v) of a point in the optical frame (z forward, x right, y down)."""
    f = cam['width'] / 2 / math.tan(cam['horizontal_fov_rad'] / 2)
    return cam['width'] / 2 + f * p_opt[0] / p_opt[2], cam['height'] / 2 + f * p_opt[1] / p_opt[2]


def depth_excess(depth, tips_opt, gap, cam, finger_m=0.02, min_px=3):
    """Median finite depth (m) in the window between the jaw tips minus the tips' depth; None if the tips are
    behind the camera, outside the image or no depth reads in the window."""
    if tips_opt[2] <= 0.05:
        return None
    u, v = project(tips_opt, cam)
    f = cam['width'] / 2 / math.tan(cam['horizontal_fov_rad'] / 2)
    half = max(min_px, int(f * max(gap / 2 - finger_m, 0.005) / tips_opt[2]))
    u0, u1, v0, v1 = int(u) - half, int(u) + half + 1, int(v) - half, int(v) + half + 1
    if u0 < 0 or v0 < 0 or u1 > depth.shape[1] or v1 > depth.shape[0]:
        return None
    w = depth[v0:v1, u0:u1]
    w = w[np.isfinite(w) & (w > 0)]
    if w.size == 0:
        return None
    return float(np.median(w)) - float(tips_opt[2])
