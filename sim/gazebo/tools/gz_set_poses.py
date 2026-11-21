#!/usr/bin/env python3
"""Set Gazebo model poses from a fresh process: stdin JSON [[name, [x, y, z], [qx, qy, qz, qw]], ...],
stdout JSON list of the names that failed. One gz node, the blocking set_pose service.

Used by replay_pick.py: in its long-lived process a gz node answered only its first request
(r2_setpose_probe.py, 2026-11-20); a fresh process with one node answered every request.

    echo '[["trash_00", [1, 2, 0.1], [0, 0, 0, 1]]]' | gz_set_poses.py --world beach
"""

import argparse
import json
import sys

from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.pose_pb2 import Pose
from gz.transport13 import Node

ap = argparse.ArgumentParser()
ap.add_argument('--world', default='beach')
ap.add_argument('--timeout-ms', type=int, default=2000)
a = ap.parse_args()
node = Node()
failed = []
for name, xyz, quat in json.load(sys.stdin):
    req = Pose(name=name)
    req.position.x, req.position.y, req.position.z = xyz
    req.orientation.x, req.orientation.y, req.orientation.z, req.orientation.w = quat
    ok, rep = node.request(f'/world/{a.world}/set_pose/blocking', req, Pose, Boolean, a.timeout_ms)
    if not (ok and rep.data):
        failed.append(name)
print(json.dumps(failed))
