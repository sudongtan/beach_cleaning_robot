"""Chase-camera frames for the D1 demo video (notes/briefs/D1_demo.md §3.4, §5b). Pure Python, Mac-tested.

The Isaac side of Gazebo's `sim/gazebo/tools/record_video.py --mode chase`: a camera `distance` m behind the
robot and `height` m above its base, looking at a point `look_above_m` above the base, its yaw following the
robot's through an exponential filter (turns on the spot don't whip the view). One frame every `every_s` of
sim time (0.1 s: 10 fps of sim time).

The yaw filter runs in sim time here. Gazebo's runs in wall time (`--yaw-tau 1.5` wall s, a pose update every
0.1 wall s); at Gazebo's RTF ~0.29 (b5_single s3 / s6) that is ~0.45 sim s, the default `yaw_tau_s` here, so
both clips turn alike in sim time.

isaac_app.py owns the Isaac objects; this module only decides when to capture and where the camera goes:
    chase = ChaseFrames(cfg, set_camera=lambda xyz, wxyz: ..., capture=lambda: ...)
    chase.step(t_sim, lambda: (base_xyz, base_wxyz))      # every loop; the pose is read only when a frame is due
"""

import math

DEFAULTS = {'every_s': 0.1, 'start_s': 0.0, 'distance': 2.6, 'height': 1.5, 'look_above_m': 0.3,
            'yaw_tau_s': 0.45, 'width': 1280, 'height_px': 720, 'hfov_rad': 1.2}


def settings(cfg):
    """bridge.yaml `frames` over the defaults (Gazebo's record_video.py: 1280 x 720, horizontal FOV 1.2 rad)."""
    out = dict(DEFAULTS)
    out.update({k: v for k, v in (cfg or {}).items() if k in DEFAULTS and v is not None})
    return out


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def yaw_of(wxyz):
    w, x, y, z = wxyz
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def chase_pose(x, y, z, yaw, dist, height, look_above=0.3):
    """As record_video.chase_pose: camera (x, y, z), pitch (down, rad), yaw."""
    return (x - dist * math.cos(yaw), y - dist * math.sin(yaw), z + height,
            math.atan2(height - look_above, dist), yaw)


def usd_camera_quat(pitch, yaw):
    """Orientation (w, x, y, z) of a USD camera (looks along its -Z, +Y up, +X right) that faces `yaw` and looks
    `pitch` rad below the horizon."""
    cp, sp, cy, sy = math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    f = (cp * cy, cp * sy, -sp)                          # forward
    r = (sy, -cy, 0.0)                                   # right = forward x world up, normalised (|.| = 1)
    u = (r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0])   # up = right x forward
    m = [[r[0], u[0], -f[0]],                            # columns: camera X, Y, Z in the world
         [r[1], u[1], -f[1]],
         [r[2], u[2], -f[2]]]
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = (0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s)
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = 2.0 * math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2])
        q = ((m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s)
    elif m[1][1] > m[2][2]:
        s = 2.0 * math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2])
        q = ((m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s)
    else:
        s = 2.0 * math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1])
        q = ((m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s)
    n = math.sqrt(sum(v * v for v in q))
    return tuple(v / n for v in q)


def focal_length_mm(hfov_rad, h_aperture_mm=20.955):
    """USD camera focal length for a horizontal FOV at the default aperture (record_video.py: 1.2 rad)."""
    return h_aperture_mm / (2.0 * math.tan(hfov_rad / 2.0))


class ChaseFrames:
    """Decides when a frame is due (every `every_s` sim s from `start_s`) and where the camera goes."""

    def __init__(self, cfg, set_camera, capture):
        self.s = settings(cfg)
        self.set_camera, self.capture = set_camera, capture
        self.n = 0                                       # next frame at start_s + n * every_s (no float drift)
        self.next_t = float(self.s['start_s'])
        self.smooth_yaw = None
        self.last_t = None
        self.frames = []                                 # sim times of the captured frames (result.json)
        self.errors = 0

    def due(self, t_sim):
        return t_sim + 1e-9 >= self.next_t

    def step(self, t_sim, base_pose):
        """Capture one frame if due. base_pose: () -> (xyz, wxyz) of base_link; called only when due."""
        if not self.due(t_sim):
            return False
        xyz, wxyz = base_pose()
        yaw = yaw_of(wxyz)
        if self.smooth_yaw is None:
            self.smooth_yaw = yaw
        else:
            k = 1.0 - math.exp(-(t_sim - self.last_t) / self.s['yaw_tau_s'])
            self.smooth_yaw = wrap(self.smooth_yaw + k * wrap(yaw - self.smooth_yaw))
        self.last_t = t_sim
        cx, cy, cz, pitch, cyaw = chase_pose(xyz[0], xyz[1], xyz[2], self.smooth_yaw, self.s['distance'],
                                             self.s['height'], self.s['look_above_m'])
        self.set_camera((cx, cy, cz), usd_camera_quat(pitch, cyaw))
        try:
            ok = self.capture()
        except Exception:
            ok = False
        if ok is False:                                  # capture() returns False (or raises) on a failed frame
            self.errors += 1
        else:
            self.frames.append(round(t_sim, 4))
        start, every = float(self.s['start_s']), float(self.s['every_s'])
        while self.next_t <= t_sim + 1e-9:               # one frame per interval, never a burst after a slow step
            self.n += 1
            self.next_t = start + self.n * every
        return True

    def summary(self):
        f = self.frames
        return {'frames': len(f), 'first_t': f[0] if f else None, 'last_t': f[-1] if f else None,
                'every_s': self.s['every_s'], 'errors': self.errors, 'settings': self.s}
