#!/usr/bin/env python3
"""C4 pose variant (b): simple_grasping's object finder (`basic_grasping_perception_node`, release 0.5.0,
action `find_objects`) on the close views; the verdict stays the own features (copied from --own), so
close_score.py scores both pose variants with the same verdict.

  source ~/wt/install_c3c4/setup.bash   # simple_grasping, grasping_msgs, pcl_ros built from source
  python3 packages/perception/tools/close_sg.py --dataset /data/xd/c3c4/tune \
      --own results/c3c4/close/tune_own_mid_q0.9.json --json results/c3c4/close/tune_sg.json

Per view: the depth image as an XYZRGB cloud in the optical frame on /head_camera/depth_registered/points,
a static TF world -> camera_optical_<view> (the view's camera pose; one frame per view, so a cloud
still queued from the previous view keeps its own pose; the node's frame_id:=world is z-up), one
find_objects goal (plan_grasps false). The answer is the found object whose primitive centre is nearest the
rough pose (close_eval.py's seeded offset) within --search-m; its top = pose z + height / 2, yaw = the
primitive's long horizontal axis in the world (a cylinder has none: yaw error 0 is reported, the limits skip round items).
Node parameters stay at the package defaults.
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(REPO / 'packages' / 'perception'))
sys.path.insert(0, str(REPO / 'sim' / 'gazebo' / 'tools'))
import close_eval as ce  # noqa: E402
from perception import depth_geometry as dg  # noqa: E402

BAD = 9.99   # error of a view the finder answered with nothing near the rough pose


def quat(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return x, y, z, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--own', required=True)
    ap.add_argument('--json', required=True)
    ap.add_argument('--offset-m', type=float, default=0.10)
    ap.add_argument('--search-m', type=float, default=0.15)
    ap.add_argument('--timeout', type=float, default=10.0)
    ap.add_argument('--limit', type=int, default=0, help='first N views only (a smoke test)')
    a = ap.parse_args()
    import cv2
    import rclpy
    from geometry_msgs.msg import TransformStamped
    from grasping_msgs.action import FindGraspableObjects
    from rclpy.action import ActionClient
    from sensor_msgs.msg import PointCloud2, PointField
    from tf2_ros import StaticTransformBroadcaster

    camc = yaml.safe_load(open(REPO / 'config' / 'sensors.yaml'))['camera']
    K = dg.intrinsics(camc['width'], camc['height'], camc['horizontal_fov_rad'])
    own = {v['image']: v for v in json.loads(Path(a.own).read_text())['views']}
    ds = Path(a.dataset).resolve()
    man = [m for m in json.loads((ds / 'manifest.json').read_text()) if m['kind'] == 'close']
    n_views = a.limit or len(man)

    exe = Path(subprocess.check_output(['ros2', 'pkg', 'prefix', 'simple_grasping'], text=True).strip())
    node_p = subprocess.Popen([str(exe / 'lib' / 'simple_grasping' / 'basic_grasping_perception_node'), '--ros-args',
                               '-p', 'frame_id:=world'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rclpy.init()
    node = rclpy.create_node('close_sg')
    tfb = StaticTransformBroadcaster(node)
    pub = node.create_publisher(PointCloud2, '/head_camera/depth_registered/points', 1)
    client = ActionClient(node, FindGraspableObjects, 'find_objects')
    if not client.wait_for_server(timeout_sec=30):
        sys.exit('find_objects server not up')
    fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate('xyz')]
    fields.append(PointField(name='rgb', offset=12, datatype=PointField.FLOAT32, count=1))
    out, ms = [], []
    try:
        for k, m in enumerate(man[:n_views]):
            t = m['target']
            rng = np.random.default_rng([m['layout'], k])      # the same offset as close_eval.py
            r, phi = a.offset_m * math.sqrt(rng.uniform()), rng.uniform(-math.pi, math.pi)
            rough = np.array([t['centre'][0] + r * math.cos(phi), t['centre'][1] + r * math.sin(phi)])
            rec = dict(own[m['image']])
            depth = np.load(ds / m['depth'])['depth'].astype(np.float32)
            rgb = cv2.cvtColor(cv2.imread(str(ds / m['image'])), cv2.COLOR_BGR2RGB)
            ok = dg.valid(depth, camc['depth_min_m'], camc['depth_max_m'])
            vv, uu = np.nonzero(ok)
            P = dg.back_project(uu, vv, depth[vv, uu], K).astype(np.float32)
            c = rgb[vv, uu].astype(np.uint32)
            packed = ((c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]).view(np.float32)
            buf = np.c_[P, packed].astype(np.float32)
            R, pc = ce.cam_rot(m['camera'])
            stamp = node.get_clock().now().to_msg()
            tf = TransformStamped()
            tf.header.stamp, tf.header.frame_id, tf.child_frame_id = stamp, 'world', f'camera_optical_{k}'
            tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = (float(v) for v in pc)
            (tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z,
             tf.transform.rotation.w) = quat(R)
            tfb.sendTransform(tf)
            cloud = PointCloud2()
            cloud.header.frame_id, cloud.height, cloud.width = f'camera_optical_{k}', 1, len(buf)
            cloud.fields, cloud.is_bigendian, cloud.point_step = fields, False, 16
            cloud.row_step, cloud.is_dense, cloud.data = 16 * len(buf), True, buf.tobytes()
            t0 = time.perf_counter()
            fut = client.send_goal_async(FindGraspableObjects.Goal(plan_grasps=False))
            res_fut, end = None, time.time() + a.timeout
            while time.time() < end:
                cloud.header.stamp = node.get_clock().now().to_msg()
                pub.publish(cloud)
                rclpy.spin_once(node, timeout_sec=0.1)
                if res_fut is None and fut.done():
                    res_fut = fut.result().get_result_async()
                if res_fut is not None and res_fut.done():
                    break
            ms.append((time.perf_counter() - t0) * 1000)
            best = None
            if res_fut is not None and res_fut.done():
                for go in res_fut.result().result.objects:
                    o = go.object
                    if not o.primitives:
                        continue
                    p, q, prim = o.primitive_poses[0].position, o.primitive_poses[0].orientation, o.primitives[0]
                    dxy = math.hypot(p.x - rough[0], p.y - rough[1])
                    if dxy <= a.search_m and (best is None or dxy < best[0]):
                        best = (dxy, p, q, prim)
            rec['sg_found'] = best is not None
            if best is None:
                rec['err'] = {'xy_m': BAD, 'yaw_rad': BAD, 'top_m': BAD}
                rec['pose_ok'] = False
                out.append(rec)
                continue
            _, p, q, prim = best
            height = prim.dimensions[2] if prim.type == prim.BOX else prim.dimensions[0]
            top = p.z + height / 2
            # the primitive's x axis in the world (rotation of (1, 0, 0) by q)
            ax = (1 - 2 * (q.y * q.y + q.z * q.z), 2 * (q.x * q.y + q.w * q.z))
            yaw = math.atan2(ax[1], ax[0]) if prim.type == prim.BOX else t['yaw']
            if prim.type == prim.BOX and prim.dimensions[1] > prim.dimensions[0]:
                yaw += math.pi / 2                             # the yaw is the box's long side
            dyaw = (yaw - t['yaw'] + math.pi / 2) % math.pi - math.pi / 2
            xy_lim, yaw_lim = ce.limits(t['size'])
            rec['sg'] = {'type': 'box' if prim.type == prim.BOX else 'cylinder', 'dims': list(prim.dimensions),
                         'centre': [round(p.x, 4), round(p.y, 4), round(p.z, 4)], 'yaw': round(yaw, 4)}
            rec['err'] = {'xy_m': round(math.hypot(p.x - t['centre'][0], p.y - t['centre'][1]), 4),
                          'yaw_rad': round(abs(dyaw), 4), 'top_m': round(abs(top - t['visible_top_z']), 4)}
            rec['pose_ok'] = bool(rec['err']['xy_m'] <= xy_lim and (yaw_lim is None or rec['err']['yaw_rad'] <= yaw_lim)
                                  and rec['err']['top_m'] <= 0.01)
            out.append(rec)
    finally:
        node_p.terminate()
        node_p.wait(10)
        node.destroy_node()
        rclpy.try_shutdown()
    Path(a.json).write_text(json.dumps({'dataset': str(ds), 'args': vars(a), 'views': out,
                                        'ms_p50': round(float(np.median(ms)), 1)}))
    print(f"{len(out)} close views, {sum(r['sg_found'] for r in out)} answered near the rough pose, "
          f"median {np.median(ms):.0f} ms -> {a.json}")


if __name__ == '__main__':
    main()
