"""close_eval.py: the optical -> world transform inverts detection_dataset.project; the pose limits match the
table in notes/logs/C3-C4.md "C4 pose limits"."""
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'packages' / 'perception' / 'tools'))
import close_eval as ce  # noqa: E402
import detection_dataset as dd  # noqa: E402


def test_cam_rot_inverts_project():
    K = (467.2, 467.2, 319.5, 239.5)
    cam = [0.4, -1.2, 2.1, dd.CAM_H, dd.PITCH]
    p = np.array([0.4 + 0.9 * math.cos(2.3), -1.2 + 0.9 * math.sin(2.3), 0.04])
    b = dd.project(np.array([p, p + 1e-6]), cam[:3], K, 640, 480)
    u, v = b[0], b[1]
    R, pc = ce.cam_rot(cam)
    ray = np.array([(u - K[2]) / K[0], (v - K[3]) / K[1], 1.0])
    z = (R.T @ (p - pc))[2]                          # depth along the optical axis
    assert np.allclose(R @ (ray * z) + pc, p, atol=1e-4)


def test_limits_match_the_log():
    assert ce.limits([0.21, 0.065, 0.065]) == (0.015, math.radians(10))         # pet bottle
    xy, yaw = ce.limits([0.18, 0.12, 0.05])                                       # food container
    assert xy == 0.0 and abs(math.degrees(yaw) - 3.3) < 0.05
    assert ce.limits([0.067, 0.067, 0.09])[1] is None                             # jar: aspect 1.0
