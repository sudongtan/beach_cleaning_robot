"""C6 step 2 re-look: depth between the jaw tips vs the tips' depth (no ROS)."""
import math

import numpy as np

from grasping.relook import depth_excess, project

CAM = {'width': 640, 'height': 480, 'horizontal_fov_rad': 1.20}


def test_project_centre_and_offset():
    assert project([0.0, 0.0, 1.0], CAM) == (320.0, 240.0)
    f = 320 / math.tan(0.6)
    u, v = project([0.1, -0.05, 0.5], CAM)
    assert abs(u - (320 + f * 0.2)) < 1e-9 and abs(v - (240 - f * 0.1)) < 1e-9


def test_held_reads_near_zero_empty_reads_far():
    tips = np.array([-0.0093, 0.0336, 0.3206])                # the show pose (grasping.yaml show_pose)
    far = np.full((480, 640), 1.5, np.float32)
    assert abs(depth_excess(far, tips, 0.066, CAM) - (1.5 - 0.3206)) < 1e-6
    held = far.copy()
    u, v = (int(x) for x in project(tips, CAM))
    held[v - 60:v + 60, u - 60:u + 60] = 0.33                 # the can between the jaws
    assert abs(depth_excess(held, tips, 0.066, CAM) - (0.33 - 0.3206)) < 1e-6


def test_none_without_depth_or_out_of_view():
    tips = np.array([0.0, 0.0, 0.32])
    assert depth_excess(np.full((480, 640), np.nan, np.float32), tips, 0.066, CAM) is None
    assert depth_excess(np.ones((480, 640), np.float32), np.array([5.0, 0.0, 0.32]), 0.066, CAM) is None
    assert depth_excess(np.ones((480, 640), np.float32), np.array([0.0, 0.0, -0.3]), 0.066, CAM) is None
