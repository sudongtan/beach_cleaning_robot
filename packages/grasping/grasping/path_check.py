"""B6: B5's collision check (grasping.collision) applied to a path of several joint points (a MoveIt plan).

Kept out of grasping.collision so B5's check stays as its row ran it (b5_single); these functions use its
internals and judge each segment exactly as Collision.check_move judges a move, with one difference: the
contacts allowed to stay (a pair already closer than clearance_m) are those at the path's first point,
taken once, so a pair in contact may not close by SEPARATING_TOL per waypoint.
"""

import math

import numpy as np

from grasping.collision import SEPARATING_TOL


def _segment(col, qa, qb, f, state, geom, gdata, start):
    """Collision.check_move's sample loop for one straight segment against the contacts `start`."""
    for s in col._samples_to_check(qa, qb, f, f, state):
        q = col.full(qa + s * (qb - qa), f)
        if not start:
            hit = col._hit(q, geom, gdata)
            if hit is not None:
                return {'s': s, 'pair': hit[1], 'distance': hit[0]}
            continue
        for k, d in col._contacts(q, geom, gdata).items():
            if k not in start or d < start[k] - SEPARATING_TOL:
                return {'s': s, 'pair': col._pair_names(geom, k), 'distance': d}
    return None


def check_path(col, points, state):
    """check_move for a path of joint points, fingers at state.fingers: None, or {'s' (along the whole
    path, by segment count), 'segment', 'pair', 'distance'} at the first failing sample."""
    geom, gdata = col._geometry(state)
    pts = [np.asarray(p, dtype=float) for p in points]
    f = col.arm.finger_closed if state.fingers is None else state.fingers
    start = col._contacts(col.full(pts[0], f), geom, gdata)
    n = max(1, len(pts) - 1)
    for k, (qa, qb) in enumerate(zip(pts[:-1], pts[1:])):
        hit = _segment(col, qa, qb, f, state, geom, gdata, start)
        if hit is not None:
            return dict(hit, s=(k + hit['s']) / n, segment=k)
    return None


def min_path_distance(col, points, state, step=None):
    """(minimum distance, pair) along a path of joint points (a measuring tool, as min_move_distance)."""
    best = (math.inf, None)
    for qa, qb in zip(points[:-1], points[1:]):
        d, pair, _ = col.min_move_distance(qa, qb, state, step=step)
        if d < best[0]:
            best = (d, pair)
    return best


def scan_path(col, points, state, step=None):
    """scan_move along a path of joint points, fingers at state.fingers: [(s, distance, pair, separating)]
    with s along the whole path by segment count; separating against the contacts at the first point."""
    geom, gdata = col._geometry(state)
    pts = [np.asarray(p, dtype=float) for p in points]
    f = col.arm.finger_closed if state.fingers is None else state.fingers
    start = col._contacts(col.full(pts[0], f), geom, gdata)
    return [(i + s, d, col._pair_names(geom, k), k in start and d >= start[k] - SEPARATING_TOL)
            for i, (qa, qb) in enumerate(zip(pts[:-1], pts[1:]))
            for s in col.samples(qa, qb, f, f, step)
            for k, d in col._contacts(col.full(qa + s * (qb - qa), f), geom, gdata).items()]
