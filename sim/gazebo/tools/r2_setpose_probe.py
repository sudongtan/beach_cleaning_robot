#!/usr/bin/env python3
"""R2 debug probe: time Gazebo set_pose requests from Python, without and with a /pose/info subscription
(replay_pick.py's first stand test had 15 of 16 set_pose calls fail). Objects are set to their SDF pose.

    KEEP=1 TOOL=r2_setpose_probe.py nav_walk_test.sh 5 probe
"""

import argparse
import time

from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.pose_pb2 import Pose
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.transport13 import Node as GzNode

ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int)
ap.add_argument('--world', default='beach')
a = ap.parse_args()
NAMES = ['trash_00', 'trash_02', 'trash_03', 'distractor_00', 'distractor_01']
seen = {}


def run(node, label, timeout_ms=2000):
    for name in NAMES:
        req = Pose(name=name)
        if name in seen:
            req.position.x, req.position.y, req.position.z = seen[name]
        req.position.z += 0.0
        t = time.monotonic()
        ok, rep = node.request(f'/world/{a.world}/set_pose', req, Pose, Boolean, timeout_ms)
        print(f'{label:24s} {name:14s} ok={ok} data={rep.data if ok else None} {1000 * (time.monotonic() - t):7.1f} ms',
              flush=True)


import subprocess
import sys

for name in NAMES:
    t = time.monotonic()
    r = subprocess.run(['gz', 'service', '-s', f'/world/{a.world}/set_pose', '--reqtype', 'gz.msgs.Pose',
                        '--reptype', 'gz.msgs.Boolean', '--timeout', '2000', '--req', f'name: "{name}"'],
                       capture_output=True, text=True)
    print(f'{"cli (no pose: origin)":24s} {name:14s} out={r.stdout.strip()!r} {1000 * (time.monotonic() - t):7.1f} ms',
          flush=True)
for name in NAMES:
    t = time.monotonic()
    r = subprocess.run([sys.executable, '-c', f'''
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.pose_pb2 import Pose
from gz.transport13 import Node
ok, rep = Node().request("/world/{a.world}/set_pose", Pose(name="{name}"), Pose, Boolean, 2000)
print(ok, rep.data if ok else None)'''], capture_output=True, text=True)
    print(f'{"python per process":24s} {name:14s} out={r.stdout.strip()!r} {1000 * (time.monotonic() - t):7.1f} ms',
          flush=True)
nb = GzNode()
for name in NAMES:
    t = time.monotonic()
    ok, rep = nb.request(f'/world/{a.world}/set_pose/blocking', Pose(name=name), Pose, Boolean, 2000)
    print(f'{"python blocking svc":24s} {name:14s} ok={ok} {1000 * (time.monotonic() - t):7.1f} ms', flush=True)

n1 = GzNode()
info = GzNode()
info.subscribe(Pose_V, f'/world/{a.world}/pose/info',
               lambda m: seen.update({p.name: [p.position.x, p.position.y, p.position.z] for p in m.pose}))
time.sleep(2.0)
print('poses seen', len(seen), flush=True)
run(n1, 'separate node')
run(info, 'subscribed node')
n2 = GzNode()
run(n2, 'fresh node')
print('RESULT done', flush=True)
