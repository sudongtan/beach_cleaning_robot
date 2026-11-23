"""Pose and twist conversions for the Isaac bridge (numpy only; quaternions are (w, x, y, z)).

Gazebo's ground truth (gz OdometryPublisher, odom_frame map, robot_base_frame base_link,
dimensions 3) reports base_link's pose in the world (= map) frame and its twist in base_link: linear
velocity of base_link's origin and angular velocity, both expressed in base_link. Isaac gives a rigid
body's world pose and world-frame velocities (of its origin, RigidPrim.get_velocities); base_link is a
fixed offset from that body (the trunk), so its origin velocity is v + w x r.
"""

import math

import numpy as np


def quat_matrix(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def matrix_quat(r):
    tr = np.trace(r)
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        q = [(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s]
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        q = [(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
        q = [(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s]
    q = np.asarray(q)
    return q / np.linalg.norm(q)


def pose_matrix(xyz, wxyz):
    t = np.eye(4)
    t[:3, :3] = quat_matrix(wxyz)
    t[:3, 3] = xyz
    return t


def matrix_pose(t):
    return t[:3, 3].copy(), matrix_quat(t[:3, :3])


def frame_odometry(body_xyz, body_wxyz, body_lin_world, body_ang_world, body_to_frame):
    """Ground-truth odometry of a frame fixed to a rigid body, as Gazebo reports it.

    body_to_frame: 4x4 transform of the frame (base_link) in the body (trunk).
    Returns (xyz, wxyz) of the frame in the world, and (linear, angular) velocity in the frame."""
    t_body = pose_matrix(body_xyz, body_wxyz)
    t_frame = t_body @ body_to_frame
    r_world = t_body[:3, :3] @ body_to_frame[:3, 3]          # body origin -> frame origin, world axes
    w = np.asarray(body_ang_world, float)
    v_frame_world = np.asarray(body_lin_world, float) + np.cross(w, r_world)
    rot = t_frame[:3, :3]
    xyz, wxyz = matrix_pose(t_frame)
    return xyz, wxyz, rot.T @ v_frame_world, rot.T @ w


def yaw_of(wxyz):
    w, x, y, z = wxyz
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def urdf_fixed_transform(urdf_xml, frm, to):
    """4x4 transform of link `to` in link `frm` from a URDF string; every joint between them must be
    fixed (the launch uses it for base_link -> gnss_link)."""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(urdf_xml)
    parent = {}
    for j in root.iter('joint'):
        o = j.find('origin')
        xyz = [float(v) for v in (o.get('xyz', '0 0 0') if o is not None else '0 0 0').split()]
        rpy = [float(v) for v in (o.get('rpy', '0 0 0') if o is not None else '0 0 0').split()]
        t = np.eye(4)
        t[:3, :3], t[:3, 3] = rpy_matrix(*rpy), xyz
        parent[j.find('child').get('link')] = (j.find('parent').get('link'), j.get('type'), t, j.get('name'))

    def chain(link):
        out = []
        while link in parent:
            out.append(link)
            link = parent[link][0]
        return [link] + out[::-1]          # root first

    ca, cb = chain(frm), chain(to)
    k = 0
    while k < min(len(ca), len(cb)) and ca[k] == cb[k]:
        k += 1

    def below(c):
        t = np.eye(4)
        for link in c[k:]:
            _, typ, tj, name = parent[link]
            if typ != 'fixed':
                raise ValueError(f'{name} between {frm} and {to} is {typ}, not fixed')
            t = t @ tj
        return t
    return np.linalg.inv(below(ca)) @ below(cb)
