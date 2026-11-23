"""C3/C4 shared layout set (sim/gazebo/tools/detection_dataset.py --layout-seeds) and the INSPECT poses
(approach_poses.py): deterministic, physically placeable, and the close camera faces its object."""
import math
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'sim' / 'gazebo' / 'tools'))
sys.path.insert(0, str(REPO / 'sim' / 'gazebo'))
import approach_poses  # noqa: E402
import detection_dataset as dd  # noqa: E402

OBJECTS = yaml.safe_load(open(REPO / 'sim' / 'common' / 'objects.yaml'))
ARRIVALS = [{'distance_m': d} for d in (0.8, 0.86, 0.95, 1.3)]


def test_seeded_layout_deterministic_and_placeable():
    for seed in (2000, 2007):
        objs = dd.seeded_layout(seed, OBJECTS)
        assert objs == dd.seeded_layout(seed, OBJECTS)
        assert len(objs) == 2 * (len(OBJECTS['trash']) + len(OBJECTS['distractors']))
        for i, o in enumerate(objs):
            assert abs(o['x']) <= 3.5 and abs(o['y']) <= 3.5
            for q in objs[i + 1:]:
                assert math.hypot(o['x'] - q['x'], o['y'] - q['y']) >= o['r'] + q['r'] + 0.02 - 1e-9
            spec = OBJECTS[o['section']][o['model']]
            if o['bury']:
                assert o['section'] == 'trash' and spec['buriable'] and 0.3 <= o['bury'] <= 0.5
    assert dd.seeded_layout(2000, OBJECTS) != dd.seeded_layout(2001, OBJECTS)


def test_close_views_face_the_object():
    objs = dd.seeded_layout(2003, OBJECTS)
    views = dd.close_views(2003, objs, 2, ARRIVALS)
    assert len(views) == 2 * len(objs)
    by_name = {o['name']: o for o in objs}
    for name, cam, base in views:
        o = by_name[name]
        d = math.hypot(o['x'] - base[0], o['y'] - base[1])
        assert 0.6 <= d <= 1.1
        bearing = math.atan2(o['y'] - base[1], o['x'] - base[0]) - base[2]
        assert abs(math.atan2(math.sin(bearing), math.cos(bearing))) <= dd.CLOSE_BEARING + 1e-9
        assert math.isclose(math.hypot(cam[0] - base[0], cam[1] - base[1]), dd.CAM_FWD)
        t = dd.target_label(o, OBJECTS, cam, base)
        assert math.isclose(math.hypot(*t['in_base'][:2]), d, abs_tol=1e-3)


def test_arrivals_takes_first_slow_sample_near_the_target():
    events = [{'event': 'target', 'item': 'a', 'x': 2.0, 'y': 0.0},
              {'event': 'state', 'state': 'PICK', 'item': 'a', 't': 10.0}]
    poses = [[0.0, 0.0, 0.0, 0.0, 0, 0, 'APPROACH a'],
             [1.0, 0.5, 0.0, 0.0, 0, 0, 'APPROACH a'],     # 1.5 m away, fast
             [2.0, 1.1, 0.0, 0.0, 0, 0, 'APPROACH a'],     # 0.9 m away, still fast
             [3.0, 1.2, 0.0, 0.0, 0, 0, 'APPROACH a'],     # 0.8 m, 0.1 m/s: here
             [4.0, 1.3, 0.0, 0.0, 0, 0, 'APPROACH a']]
    (r,) = approach_poses.arrivals(events, poses)
    assert r['t'] == 3.0 and math.isclose(r['forward_m'], 0.8) and r['left_m'] == 0.0


def test_near_clip_keeps_a_box_reaching_behind_the_camera():
    K = (467.2, 467.2, 319.5, 239.5)
    # a 1 m long log from 0.5 m behind to 0.5 m in front of a camera at the origin facing +x
    pts = dd.corners('driftwood', (1.0, 0.1, 0.1), 0.0, 0.0, 0.0)
    assert dd.project(pts, (0.0, 0.0, 0.0), K, 640, 480) is None
    b = dd.project(pts, (0.0, 0.0, 0.0), K, 640, 480, near_clip=True)
    assert b is not None and b[3] == 479                          # runs off the lower edge
    far = dd.corners('can_330', (0.07, 0.07, 0.12), 3.0, 0.0, 0.0)
    assert dd.project(far, (0.0, 0.0, 0.0), K, 640, 480) == dd.project(far, (0.0, 0.0, 0.0), K, 640, 480, near_clip=True)
