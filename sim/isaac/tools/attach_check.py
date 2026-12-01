#!/usr/bin/env python3
"""D1-2 attach check (notes/briefs/D1.md §8: "arm JTC moves; /sim/attach works"), on a running sim stack
(sim.launch.py + ground-truth localization + supervisor, as gpu_session_d1_2.sh starts it).

Walks to a stand point `reach_m` in front of the nearest trash item (goto.py on /cmd_vel_nav, through the
safety supervisor), then runs sim/gazebo/tools/attach_test.py on it and judges its RESULT line with the
rules in sim/isaac/robot.yaml `attach_check`. Simulator-agnostic (ROS topics only).

    attach_check.py [--item trash_03] [--variant custom]      exit 0 = PASS, 1 = FAIL, 2 = NOT_FAIR

NOT_FAIR: the jaw tips came down more than `fair_max_m` (horizontal) from the item's top, so the arm never
reached the item and the pass rules would judge where the offset happened to carry it, not the attach.
"""

import argparse
import math
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
GZ_TOOLS = REPO / 'sim' / 'gazebo' / 'tools'
RESULT = re.compile(r'RESULT \((?P<variant>\w+)\) lifted (?P<lifted>[-+\d.]+) m, moved (?P<moved>[-+\d.]+) m '
                    r'while attached; final item position in base_link: x (?P<x>[-+\d.]+) y (?P<y>[-+\d.]+) '
                    r'z (?P<z>[-+\d.]+) m')
_F = r'([-+\d.]+)'
TIPS = re.compile(rf'ATTACH_TIPS tips \({_F}, {_F}, {_F}\) item_top \({_F}, {_F}, {_F}\)')


def stand_pose(robot_xy, item_xy, reach):
    """Point `reach` before the item on the line from the robot, facing the item: (x, y, yaw)."""
    dx, dy = item_xy[0] - robot_xy[0], item_xy[1] - robot_xy[1]
    yaw = math.atan2(dy, dx)
    return item_xy[0] - reach * math.cos(yaw), item_xy[1] - reach * math.sin(yaw), yaw


def goto_passes(x, y, yaw, rules):
    """goto.py argument lists: the walk at goto.py's default tolerance, then (final_tol_m set) a short final
    approach to final_tol_m from where the walk stopped, so the fixed ground_front pose reaches the item."""
    stand = [f'{x:.3f},{y:.3f}', '--yaw', f'{yaw:.3f}', '--speed', str(rules['goto_speed'])]
    passes = [stand + ['--timeout', str(rules['goto_timeout_s'])]]
    if rules.get('final_tol_m') is not None:
        passes.append(stand + ['--tol', str(rules['final_tol_m']), '--timeout', str(rules['final_timeout_s'])])
    return passes


def waist_aim(base, axis_b, item_xy, max_rad):
    """Waist angle that points ground_front at the item: the item's bearing from the waist axis in the body frame
    (base (x, y, z, yaw); axis_b = the axis' (x, y) in base_link; + = left), clamped to +-max_rad.
    Returns (angle, unclamped angle, radial distance from the axis)."""
    dx, dy = item_xy[0] - base[0], item_xy[1] - base[1]
    c, s = math.cos(base[3]), math.sin(base[3])
    bx, by = c * dx + s * dy - axis_b[0], -s * dx + c * dy - axis_b[1]
    a = math.atan2(by, bx)
    return max(-max_rad, min(max_rad, a)), a, math.hypot(bx, by)


def attach_test_args(item, variant, waist=None):
    """attach_test.py arguments; waist (rad) is added to ground_front's waist joint only."""
    return [item, '--variant', variant] + ([] if waist is None else ['--waist', f'{waist:.4f}'])


def nearest_trash(robot_xy, items):
    """items: {id: (x, y)}; the nearest whose id starts with trash_."""
    trash = {k: v for k, v in items.items() if k.startswith('trash_')}
    if not trash:
        raise ValueError('no trash items in the ground truth')
    return min(trash, key=lambda k: math.dist(robot_xy, trash[k]))


def stand_error(stand, base):
    """Where goto stopped against the stand point (x, y, yaw): (distance, short, lateral, dyaw). `short` is
    along the approach heading, + = stopped before the stand point (P6 2026-11-25: 0.151 m short, at goto.py's
    default --tol 0.15); `lateral` + = to the left of it."""
    dx, dy = stand[0] - base[0], stand[1] - base[1]
    c, s = math.cos(stand[2]), math.sin(stand[2])
    dyaw = math.atan2(math.sin(base[3] - stand[2]), math.cos(base[3] - stand[2]))
    return math.hypot(dx, dy), c * dx + s * dy, -(-s * dx + c * dy), dyaw


def parse_tips(text):
    """attach_test.py's ATTACH_TIPS line -> (tips xyz, item top xyz), or None."""
    m = TIPS.search(text)
    if m is None:
        return None
    v = [float(g) for g in m.groups()]
    return tuple(v[:3]), tuple(v[3:])


def tips_distance(tips, top):
    """(3-D, horizontal) distance from the jaw tips to the item's top centre (Isaac's app logs the 3-D one)."""
    return math.dist(tips, top), math.dist(tips[:2], top[:2])


def parse_result(text):
    m = None
    for m in RESULT.finditer(text):
        pass
    if m is None:
        return None
    return {k: (v if k == 'variant' else float(v)) for k, v in m.groupdict().items()}


def judge(res, rules):
    """List of failed rules (empty = pass)."""
    if res is None:
        return ['no RESULT line from attach_test.py']
    fails = []
    if res['lifted'] < rules['lifted_min_m']:
        fails.append(f"lifted {res['lifted']:.3f} < {rules['lifted_min_m']} m")
    if res['moved'] < rules['moved_min_m']:
        fails.append(f"moved {res['moved']:.2f} < {rules['moved_min_m']} m")
    for ax, (lo, hi) in rules['basket_base_link'].items():
        if not lo <= res[ax] <= hi:
            fails.append(f'final {ax} {res[ax]:+.3f} outside [{lo}, {hi}]')
    return fails


def verdict(fails, tips_h, fair_max):
    """(line, exit code): NOT_FAIR when the jaw tips landed more than fair_max (m, horizontal) from the item top
    (None = off; no tips line = judged as before), else PASS / FAIL on the rules."""
    if fair_max is not None and tips_h is not None and tips_h > fair_max:
        return (f'NOT_FAIR: jaw tips {tips_h:.3f} m from the item top (> {fair_max} m); rules would have said '
                + ('PASS' if not fails else 'FAIL: ' + '; '.join(fails))), 2
    return ('PASS', 0) if not fails else ('FAIL: ' + '; '.join(fails), 1)


def base_shift(before, after):
    """(dx, dy, dz, dyaw, planar distance) between two base poses (x, y, z, yaw): 2026-11-25's drive-mode check
    left the item 0.6-1.7 m from the base's last walk pose and nothing logged whether the base had moved."""
    dyaw = math.atan2(math.sin(after[3] - before[3]), math.cos(after[3] - before[3]))
    dx, dy, dz = (after[i] - before[i] for i in range(3))
    return dx, dy, dz, dyaw, math.hypot(dx, dy)


def base_pose():
    """Base (x, y, z, yaw) from one /sim/ground_truth/pose message."""
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    rclpy.init()
    n = Node('attach_check_base')
    got = {}
    n.create_subscription(Odometry, '/sim/ground_truth/pose', lambda m: got.setdefault('pose', m), 10)
    while rclpy.ok() and not got:
        rclpy.spin_once(n, timeout_sec=0.1)
    p, q = got['pose'].pose.pose.position, got['pose'].pose.pose.orientation
    n.destroy_node()
    rclpy.try_shutdown()
    return p.x, p.y, p.z, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def link_in_base(link):
    """(x, y, z) of `link`'s origin in base_link, from TF (robot_state_publisher)."""
    import rclpy
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.time import Time
    from tf2_ros import Buffer, TransformListener
    rclpy.init()
    n = Node('attach_check_tf', parameter_overrides=[Parameter('use_sim_time', value=True)])
    buf = Buffer()
    TransformListener(buf, n)
    while rclpy.ok() and not buf.can_transform('base_link', link, Time()):
        rclpy.spin_once(n, timeout_sec=0.1)
    tr = buf.lookup_transform('base_link', link, Time()).transform.translation
    n.destroy_node()
    rclpy.try_shutdown()
    return tr.x, tr.y, tr.z


def ground_truth():
    """Robot (x, y) and {item: (x, y)} from /sim/ground_truth/{pose,objects} (one message each)."""
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from vision_msgs.msg import Detection3DArray
    rclpy.init()
    n = Node('attach_check')
    got = {}
    n.create_subscription(Odometry, '/sim/ground_truth/pose', lambda m: got.setdefault('pose', m), 10)
    n.create_subscription(Detection3DArray, '/sim/ground_truth/objects', lambda m: got.setdefault('objs', m), 10)
    while rclpy.ok() and len(got) < 2:
        rclpy.spin_once(n, timeout_sec=0.1)
    p = got['pose'].pose.pose.position
    items = {d.id: (d.results[0].pose.pose.position.x, d.results[0].pose.pose.position.y)
             for d in got['objs'].detections}
    n.destroy_node()
    rclpy.try_shutdown()
    return (p.x, p.y), items


def main():
    import yaml
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--item', help='default: the nearest trash item')
    ap.add_argument('--variant', default='custom')
    a = ap.parse_args()
    rules = yaml.safe_load((REPO / 'sim' / 'isaac' / 'robot.yaml').read_text())['attach_check']
    robot, items = ground_truth()
    item = a.item or nearest_trash(robot, items)
    x, y, yaw = stand_pose(robot, items[item], rules['reach_m'])
    print(f'item {item} at ({items[item][0]:.3f}, {items[item][1]:.3f}); stand at ({x:.3f}, {y:.3f}) yaw {yaw:.3f}',
          flush=True)
    for k, args in enumerate(goto_passes(x, y, yaw, rules)):
        if k:
            print('after the walk: goto stopped %.3f m from the stand point (short %+.3f, lateral %+.3f m, '
                  'dyaw %+.3f rad); final approach to %s m' % (*stand_error((x, y, yaw), base_pose()),
                                                              rules['final_tol_m']), flush=True)
        g = subprocess.run([sys.executable, str(GZ_TOOLS / 'goto.py')] + args)
        if g.returncode != 0:
            print(f'FAIL: goto.py exit {g.returncode} (1 fall or timeout, 2 stale ground truth)')
            return 1
    before = base_pose()
    print('base before the arm part: x %.3f y %.3f z %.3f yaw %.3f' % before, flush=True)
    print('goto stopped %.3f m from the stand point (short %+.3f, lateral %+.3f m, dyaw %+.3f rad)'
          % stand_error((x, y, yaw), before), flush=True)
    waist = None
    if rules.get('aim_waist'):
        axis = link_in_base(rules['waist_link'])
        waist, raw, radial = waist_aim(before, axis, ground_truth()[1][item], rules['aim_max_rad'])
        print('aim: waist %+.3f rad (item bearing %+.3f rad%s), item %.3f m from the waist axis'
              % (waist, raw, ', CLAMPED' if waist != raw else '', radial), flush=True)
    t = subprocess.run([sys.executable, str(GZ_TOOLS / 'attach_test.py')] + attach_test_args(item, a.variant, waist),
                       capture_output=True, text=True)
    print(t.stdout, end='')
    tips = parse_tips(t.stdout)
    if tips:
        print('jaw tips %.3f m from the item top at the attach (horizontal %.3f m)' % tips_distance(*tips))
    after = base_pose()
    print('base after the arm part:  x %.3f y %.3f z %.3f yaw %.3f; moved %.3f m (dz %+.3f, dyaw %+.3f rad)'
          % (*after, base_shift(before, after)[4], base_shift(before, after)[2], base_shift(before, after)[3]))
    print(t.stderr[-2000:], end='', file=sys.stderr)
    line, code = verdict(judge(parse_result(t.stdout), rules), tips_distance(*tips)[1] if tips else None,
                         rules.get('fair_max_m'))
    print(line)
    return code


if __name__ == '__main__':
    sys.exit(main())
