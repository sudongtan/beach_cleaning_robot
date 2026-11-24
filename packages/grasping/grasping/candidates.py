"""Grasp candidates for a top-down physics pick (C6 step 1, notes/briefs/C6-C5.md Phase 3), plain Python.

A candidate is a horizontal jaw axis (the direction the fingers open along, base_link) and a grasp point offset
(`delta`) from the item's centre along its long horizontal axis. Two sources, config `physics.candidates`:
- 'simple_grasping': the top-down ("vertical", gripper pitch 1.57) grasps of simple_grasping's
  ShapeGraspPlanner (mikeferguson/simple_grasping ros2, src/shape_grasp_planner.cpp, createGraspSeries and
  plan): for a box, the jaws across its y side, then (the pose turned -90 deg about z) across its x side,
  each if that side is under 0.9 x the maximum opening, at the box centre (its offsets step 0.1 m along the
  depth, so none fit our items), all of quality 1.0, in that order. Its box frame is the item's; our arm only
  grasps straight down, so each axis is taken in its horizontal projection.
- 'own': our scorer. Jaw axes across the item's narrow horizontal side, then turned by `yaw_steps_deg`, then
  across the long side; grasp points at the centre and `offsets` (fractions of the long side) along it.
  Rejected: the item's extent across the jaws wider than the opening less the jaw margin, a grasp point
  outside the reach envelope, an open finger closer than `min_clearance_m` to a neighbour. Ranked by cost =
  extent across the jaws / opening + |offset| + edge_weight x (edge_band_m - margin to the envelope edge)+ /
  edge_band_m + clearance_weight x (clearance_band_m - finger clearance)+ / clearance_band_m.
"""

import math

import numpy as np


def horizontal_axes(R):
    """The item's bbox axes (columns of R, base_link) projected onto the horizontal plane: [(index, unit 2-vector,
    horizontal length fraction)]."""
    out = []
    for k in range(3):
        v = np.array([R[0, k], R[1, k]])
        n = float(np.hypot(*v))
        out.append((k, v / n if n > 1e-9 else np.array([1.0, 0.0]), n))
    return out


def extent_along(R, size, axis2):
    """Extent (m) of the item's bbox along the horizontal direction axis2."""
    a = np.array([axis2[0], axis2[1], 0.0])
    return float(sum(abs(a @ R[:, k]) * size[k] for k in range(3)))


def long_axis(R, size):
    """Unit 2-vector of the item's longest horizontal bbox axis and its horizontal length."""
    k, v, n = max(horizontal_axes(R), key=lambda a: size[a[0]] * a[2])
    return v, size[k] * n


def simple_grasping(R, size, max_opening):
    """ShapeGraspPlanner's top-down candidates: jaws across box y, then across box x (see the module doc)."""
    cands = []
    for k in (1, 0):
        if size[k] < 0.9 * max_opening:
            v = np.array([R[0, k], R[1, k]])
            n = float(np.hypot(*v))
            if n > 1e-6:                                   # that box axis is not vertical
                cands.append({'axis': v / n, 'delta': [0.0, 0.0], 'cost': 0.0,
                              'extent': round(extent_along(R, size, v / n), 4)})
    return cands


def finger_clearance(point, axis, opening, neighbours):
    """Smallest distance (m, horizontal) from the two open fingers (point +- axis x opening / 2) to a neighbour
    footprint (a circle of its bbox's half horizontal diagonal); inf without neighbours."""
    best = math.inf
    for s in (1, -1):
        f = np.asarray(point[:2]) + s * np.asarray(axis) * opening / 2
        for c, r in neighbours:
            best = min(best, float(np.hypot(*(f - np.asarray(c[:2])))) - r)
    return best


def envelope_margin(x, y, cfg):
    """Distance (m) of a grasp point inside the reach envelope's edge (negative: outside)."""
    return min(x - cfg['reach_x_m'][0], cfg['reach_x_m'][1] - x, cfg['reach_y_max_m'] - abs(y))


def own(centre, R, size, cfg, opening, neighbours, sc):
    """Our scorer's candidates, best first (see the module doc); sc = config physics.scorer."""
    centre = np.asarray(centre, dtype=float)
    along, length = long_axis(R, size)
    across = np.array([-along[1], along[0]])           # perpendicular to the long side: across the narrow side
    axes = [across]
    for d in sc['yaw_steps_deg']:
        for s in (1, -1):
            t = math.radians(d) * s
            axes.append(np.array([math.cos(t) * across[0] - math.sin(t) * across[1],
                                  math.sin(t) * across[0] + math.cos(t) * across[1]]))
    axes.append(along)
    cands = []
    for off in [0.0] + [o * s for o in sc['offsets'] for s in (1, -1)]:
        p = centre[:2] + along * off * length
        margin = envelope_margin(p[0], p[1], cfg)
        if margin < 0:
            continue
        for a in axes:
            ext = extent_along(R, size, a)
            if ext > opening - sc['jaw_margin_m']:
                continue
            clear = finger_clearance(p, a, opening, neighbours)
            if clear < sc['min_clearance_m']:
                continue
            cost = ext / opening + abs(off) \
                + sc['edge_weight'] * max(0.0, sc['edge_band_m'] - margin) / sc['edge_band_m'] \
                + sc['clearance_weight'] * max(0.0, sc['clearance_band_m'] - clear) / sc['clearance_band_m']
            cands.append({'axis': a, 'delta': [float(v) for v in along * off * length],
                          'cost': round(cost, 4), 'extent': round(ext, 4), 'margin': round(margin, 4),
                          'clearance': round(clear, 4) if math.isfinite(clear) else None})
    cands.sort(key=lambda c: c['cost'])
    return cands


def candidates(source, centre, R, size, cfg, opening, neighbours=(), sc=None):
    """Candidates best first: [{'axis': unit 2-vector (the jaws open along it), 'delta': grasp point - item centre
    (horizontal, base_link), 'cost', ...}]."""
    if source == 'simple_grasping':
        return simple_grasping(R, size, opening)
    if source == 'own':
        return own(centre, R, size, cfg, opening, neighbours, sc)
    raise ValueError(f'physics.candidates: unknown source {source!r}')
