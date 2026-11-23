"""A replacement for Isaac Sim 6.2's `isaacsim.ros2.control.urdf_synth._prune_to_control_tree` (pure Python).

GPU session D1-1 (2026-11-23): Isaac's in-process controller manager failed to start ("Failed to find root
link: Two root links found: [arm_base_link] and [arm_fingers_link]"). The URDF that urdf_synth exports from
the USD was complete; its pruning step then cut it. It takes as roots every parent of a ros2_control joint
that is not itself the child of a ros2_control joint. Our robot's actuated chains are joined by fixed
joints (trunk -> arm_plate_link -fixed-> arm_base_link -> arm_waist ..., arm_gripper_bar_link -fixed->
arm_fingers_link -> fingers), so arm_base_link and arm_fingers_link became extra roots, the BFS treated
them as reached, and the two fixed joints into them were removed: three roots, URDF rejected.
(Reproduced on the Mac with Isaac's converter source from the instance: results/d1/d1_1/evidence/.)

Same contract as Isaac's: keep the tree that holds every ros2_control joint and drop the rest (the
exporter's world link + floating_base joint for a floating-base robot); leave the URDF unchanged when
some control joint can't be reached. The differences: each root is found by climbing from a control
joint's parent through every non-floating joint to the top, so fixed mounts between actuated chains stay; and reachability is per joint element, not name (our
URDF's own `floating_base`, a fixed base -> trunk joint, shares its name with the exporter's world joint).
"""

from collections import deque


def _parent_child(joint):
    parent, child = joint.find('parent'), joint.find('child')
    return (parent.get('link') if parent is not None else None,
            child.get('link') if child is not None else None)


def prune_to_control_tree(root, control_joint_names):
    if not control_joint_names:
        return
    joints = list(root.findall('joint'))
    by_name = {j.get('name'): j for j in joints if j.get('name')}
    control = [by_name[n] for n in control_joint_names if n in by_name]
    edges = [(p, c) for p, c in (_parent_child(j) for j in control) if p and c]
    if not edges:
        return

    up = {}                                         # child link -> (parent link, joint type)
    out_edges = {}
    for j in joints:
        p, c = _parent_child(j)
        if p and c:
            up.setdefault(c, (p, j.get('type')))
            out_edges.setdefault(p, []).append(j)

    roots = []
    for p, _ in edges:
        seen = {p}
        while p in up and up[p][1] != 'floating' and up[p][0] not in seen:
            p = up[p][0]
            seen.add(p)
        if p not in roots:
            roots.append(p)

    reachable_links, reachable_joints = set(roots), set()      # joints by element: names can repeat (D1-1)
    queue = deque(roots)
    while queue:
        link = queue.popleft()
        for j in out_edges.get(link, []):
            _, c = _parent_child(j)
            if c is None or c in reachable_links:
                continue
            reachable_links.add(c)
            reachable_joints.add(id(j))
            queue.append(c)

    if any(id(j) not in reachable_joints for j in control):
        return
    for j in joints:
        if id(j) not in reachable_joints:
            root.remove(j)
    for link in list(root.findall('link')):
        if link.get('name') not in reachable_links:
            root.remove(link)


def install(urdf_synth_module):
    """Swap ours in (build_full_urdf looks the function up in its module at call time); returns the old one."""
    old = getattr(urdf_synth_module, '_prune_to_control_tree', None)
    if old is None:
        raise AttributeError('urdf_synth has no _prune_to_control_tree: the Isaac version changed, re-check D1-1')
    urdf_synth_module._prune_to_control_tree = prune_to_control_tree
    return old
