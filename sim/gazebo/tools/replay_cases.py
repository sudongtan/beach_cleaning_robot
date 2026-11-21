#!/usr/bin/env python3
"""R2 replay cases (notes/logs/replay.md "R2 non-sim part"): one case per pick in a recorded row run, built
from the run's events (`results/runs/<run>.jsonl`), the R1 snapshots (`recorder_snapshots.jsonl`), the run
JSON (final object poses) and the scene manifest / SDF. No ROS, no sim: replay_pick.py sets each case up in
Gazebo and replay_fidelity.py compares its outcome with the row's.

Per case: the robot pose at the PICK enter snapshot; the scene (target and neighbours at their snapshot
poses, basket items relative to the robot, items placed in a bin before the case at their final pose, the
rest at their last snapshot pose, else the SDF pose); the person's phase in its loop; the row's outcome
(pick success and message, then the store, put-back or nothing that followed); the row's held-item offset
in the jaw-tips frame at the PICK exit (successful picks).

    replay_cases.py --run ~/wt/beach/results/runs/b6_moveit_s5.json \
        --snapshots ~/wt/beach/results/bench/b6_moveit/b6_moveit_s5_*/recorder_snapshots.jsonl \
        [--scenes ~/wt/beach/sim/gazebo/worlds/generated] [--out cases.json]
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
TOOLS = Path(__file__).resolve().parent
TIPS_FRAME = 'arm_jaw_tips_link'


def quat_to_R(x, y, z, w):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz]


def quat_conj(q):
    return [-q[0], -q[1], -q[2], q[3]]


def message_class(msg):
    """A refusal's class: its text up to the first ' (' or ':' (the pass rule F1)."""
    return re.split(r' \(|:', msg or '', maxsplit=1)[0].strip()


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def sdf_poses(sdf_path):
    """Every model's <pose> in the scene SDF: {name: [x, y, z, roll, pitch, yaw]}."""
    text = Path(sdf_path).read_text()
    return {m.group(1): [float(v) for v in m.group(2).split()]
            for m in re.finditer(r'<model name="([^"]+)">.*?<pose>([^<]*)</pose>', text, re.S)}


def centre_to_origin(pose, height):
    """A recorded object pose (the ground-truth bbox centre: model origin + R (0, 0, h/2), ground_truth.py
    `detection`) -> the model origin that Gazebo's set_pose takes, [x y z qx qy qz qw]; a position-only pose
    gets the identity rotation."""
    q = [float(v) for v in pose[3:7]] if len(pose) >= 7 else [0.0, 0.0, 0.0, 1.0]
    o = np.array(pose[:3], dtype=float) - quat_to_R(*q) @ np.array([0.0, 0.0, height / 2.0])
    return [round(float(v), 5) for v in o] + q


def person_period(manifest):
    p = manifest.get('person')
    if not p or not p.get('loop'):
        return None
    return p['timeline'][-1][0]


def to_robot(robot, pose):
    """A world pose [x y z qx qy qz qw] in the robot base frame (for basket items, which move with it)."""
    bR = quat_to_R(*robot['quat'])
    p = bR.T @ (np.array(pose[:3]) - [robot['x'], robot['y'], robot['z']])
    return [round(float(v), 5) for v in p] + [round(float(v), 5) for v in quat_mul(quat_conj(robot['quat']),
                                                                                    pose[3:7])]


class TipsFK:
    """The held item's offset in the jaw-tips frame from a snapshot (robot pose, arm joints, item pose)."""

    def __init__(self, variant='custom'):
        import pinocchio as pin
        sys.path.insert(0, str(REPO / 'packages' / 'beach_description' / 'scripts'))
        import reach_check as rc
        self.pin = pin
        self.model = rc.build_model(variant)
        self.data = self.model.createData()
        self.fid = self.model.getFrameId(TIPS_FRAME)

    def offset(self, snap):
        pin, model = self.pin, self.model
        q = pin.neutral(model)
        for j, v in snap['arm'].items():
            if model.existJointName(j):
                q[model.joints[model.getJointId(j)].idx_q] = v
        pin.framesForwardKinematics(model, self.data, q)
        r = snap['robot']
        bR = quat_to_R(*r['quat'])
        T = self.data.oMf[self.fid]
        tips = np.array([r['x'], r['y'], r['z']]) + bR @ T.translation
        return [round(float(v), 5) for v in (bR @ T.rotation).T @ (np.array(snap['item_pose']['pose'][:3]) - tips)]

    def long_axis(self, snap):
        """The held item's longest bbox axis in the jaw-tips frame (a line: sign fixed so its largest
        component is positive). The store's collision check uses the held box's rotation too, not only
        its offset (R2 2026-11-20: seed 5 case 2, offset within 7 mm, store refused at above_spot)."""
        pin, model = self.pin, self.model
        q = pin.neutral(model)
        for j, v in snap['arm'].items():
            if model.existJointName(j):
                q[model.joints[model.getJointId(j)].idx_q] = v
        pin.framesForwardKinematics(model, self.data, q)
        tR = quat_to_R(*snap['robot']['quat']) @ self.data.oMf[self.fid].rotation
        pose, size = snap['item_pose']['pose'], snap['item_pose']['size']
        iq = pose[3:7] if len(pose) >= 7 else [0.0, 0.0, 0.0, 1.0]
        a = tR.T @ quat_to_R(*iq)[:, int(np.argmax(size))]
        a = a if a[int(np.argmax(np.abs(a)))] > 0 else -a
        return [round(float(v), 4) for v in a]


def build_cases(events, snaps, run, manifest, sdf, fk=None):
    """The cases of one run, in the row's order. `fk` (a TipsFK) adds the row's held-item offsets."""
    period = person_period(manifest)
    final = run['recorder'].get('objects') or {}
    scene_of = {s['item']: s['scene_id'] for s in snaps if s.get('item') and s.get('scene_id')}
    # When each scene item reached a bin (world model update status 2 = placed)
    placed_t = {}
    for e in events:
        if e.get('event') == 'update' and e.get('status') == 2 and e['item'] in scene_of:
            placed_t.setdefault(scene_of[e['item']], e['t'])
    picks = [e for e in events if e.get('event') == 'pick']
    # Recorded poses are bbox centres, set_pose wants model origins (R2 stand test 2026-11-20: set at the
    # centre, every item dropped h/2, 3.3 cm for a PET bottle)
    height = {o['id']: o['size'][2] for o in manifest['objects'] if o.get('size')}

    def origin(sid, pose):
        return centre_to_origin(pose, height.get(sid, 0.0))
    cases = []
    for n, pk in enumerate(picks):
        enter = [s for s in snaps if s['state'] == 'PICK' and s['edge'] == 'enter' and s['item'] == pk['item']
                 and s['t'] <= pk['t'] + 1e-6]
        if not enter:
            continue
        enter = enter[-1]
        exit_ = next((s for s in snaps if s['state'] == 'PICK' and s['edge'] == 'exit'
                      and s['item'] == pk['item'] and s['t'] >= enter['t']), None)
        t0 = enter['t']
        # What the row did with the item next: the first STORE / PUT_BACK state (or a new target) after the pick
        nxt = {'action': 'none'}
        for e in events:
            if e['t'] < pk['t'] or e is pk:
                continue
            if e.get('event') == 'state' and e['state'] == 'STORE':
                st = next((x for x in events if x.get('event') == 'store' and x['item'] == pk['item']
                           and x['t'] >= e['t']), None)
                nxt = {'action': 'store', 'bin': st and st['bin'], 'success': st and st['success'],
                       'message': st and st['message']}
                break
            if e.get('event') == 'state' and e['state'] == 'PUT_BACK':
                nxt = {'action': 'put_back'}
                break
            if e.get('event') == 'state' and e['state'] in ('SEARCH', 'APPROACH', 'GO_TO_BIN') or \
                    e.get('event') == 'pick':
                break
        target = enter['scene_id']
        scene = {target: {'pose': origin(target, enter['item_pose']['pose']), 'centre': enter['item_pose']['pose'],
                          'src': 'target'}}
        basket = {b['scene_id'] for items in (enter.get('basket') or {}).values() for b in items}
        for nb in enter.get('neighbours') or []:
            if nb['id'] in basket:
                scene[nb['id']] = {'rel': to_robot(enter['robot'], origin(nb['id'], nb['pose'])), 'src': 'basket'}
            else:
                scene[nb['id']] = {'pose': origin(nb['id'], nb['pose']), 'src': 'neighbour'}
        missing_basket = sorted(basket - set(scene))
        for sid, tp in placed_t.items():
            if tp < t0 and sid not in scene and sid in final:
                scene[sid] = {'pose': origin(sid, list(final[sid])), 'src': 'placed'}
        last = {}
        for s in snaps:
            if s['t'] >= t0:
                break
            if s.get('item_pose') and s.get('scene_id'):
                last[s['scene_id']] = s['item_pose']['pose']
            for nb in s.get('neighbours') or []:
                last[nb['id']] = nb['pose']
        for o in manifest['objects']:
            sid = o['id']
            if sid in scene:
                continue
            if sid in last:
                scene[sid] = {'pose': origin(sid, last[sid]), 'src': 'last'}
            elif sid in sdf:
                scene[sid] = {'pose6': sdf[sid], 'src': 'sdf'}
        p = enter.get('person')
        case = {
            'case': len(cases), 'seed': run['seed'], 'run_id': run['run_id'], 't': t0, 'item': pk['item'],
            'scene_id': target, 'size': enter['item_pose']['size'], 'class': enter['item_pose']['class'],
            'robot': enter['robot'], 'arm': enter['arm'], 'basket': enter['basket'],
            'missing_basket': missing_basket,
            'person_phase': (round(p['t'] % period, 3) if p and period else None), 'person_period': period,
            'row': {'pick': {'success': pk['success'], 'message': pk['message'],
                             'class': message_class(pk['message'])}, 'next': nxt},
            'scene': scene,
        }
        if fk and pk['success'] and exit_ and exit_.get('item_pose'):
            case['row']['offset'] = fk.offset(exit_)
            case['row']['long_axis'] = fk.long_axis(exit_)
        cases.append(case)
    return cases


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True, help='results/runs/<run>.json (the .jsonl beside it is read too)')
    ap.add_argument('--snapshots', required=True, help='the run log dir\'s recorder_snapshots.jsonl')
    ap.add_argument('--scenes', default=str(REPO / 'sim' / 'gazebo' / 'worlds' / 'generated'))
    ap.add_argument('--variant', default='custom')
    ap.add_argument('--out', default='', help='cases JSON (default: stdout summary only)')
    args = ap.parse_args()
    import yaml
    run_path = Path(args.run).expanduser()
    run = json.loads(run_path.read_text())
    events = load_jsonl(run_path.with_suffix('.jsonl'))
    snaps = load_jsonl(Path(args.snapshots).expanduser())
    scenes = Path(args.scenes).expanduser()
    manifest = yaml.safe_load((scenes / f"scene_{run['seed']}.manifest.yaml").read_text())
    sdf = sdf_poses(scenes / f"scene_{run['seed']}.sdf")
    cases = build_cases(events, snaps, run, manifest, sdf, TipsFK(args.variant))
    for c in cases:
        srcs = {}
        for v in c['scene'].values():
            srcs[v['src']] = srcs.get(v['src'], 0) + 1
        print(f"case {c['case']:2d} t={c['t']:7.1f} {c['scene_id']:9s} pick={c['row']['pick']['success']!s:5s} "
              f"{c['row']['pick']['class'][:30]:30s} next={c['row']['next']['action']:8s} "
              f"phase={c['person_phase']} scene={srcs}"
              + (f" missing_basket={c['missing_basket']}" if c['missing_basket'] else ''))
    if args.out:
        Path(args.out).write_text(json.dumps(cases, indent=1))
        print(f'{len(cases)} cases -> {args.out}')


if __name__ == '__main__':
    main()
