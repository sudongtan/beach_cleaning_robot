"""Pass rules of the D1 probes (notes/briefs/D1_probes.md §2), plain Python + numpy: tested on the Mac.

Each judge returns (ok, details) and never raises on odd data: a missing sample is a FAIL with a reason.
"""

import math

import numpy as np


def tilt_wxyz(q):
    """Angle (deg) between the body z axis and world up, for a w, x, y, z quaternion."""
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    x, y = x / n, y / n
    return math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))))


def tilt_accel(a):
    """Tilt (deg) implied by a specific-force reading at rest (points along body up)."""
    ax, ay, az = (float(v) for v in a)
    n = math.sqrt(ax * ax + ay * ay + az * az)
    return math.degrees(math.acos(max(-1.0, min(1.0, az / n)))) if n > 1e-6 else float('nan')


def quat_axis_deg(axis, deg):
    """w, x, y, z quaternion for a rotation of `deg` about the body 'roll' (x) or 'pitch' (y) axis."""
    h = math.radians(deg) / 2.0
    s, c = math.sin(h), math.cos(h)
    return [c, s, 0.0, 0.0] if axis == 'roll' else [c, 0.0, s, 0.0]


def judge_imu(rows, tol_deg=2.0):
    """P1. rows: [{'axis', 'deg', 'body_wxyz', 'imu_wxyz', 'accel', 'valid'}] at the end of each hold.
    Pass: every reading valid; the IMU's orientation tilt and accel tilt within tol of the body's tilt."""
    if not rows:
        return False, {'reason': 'no rows'}
    out, ok = [], True
    for r in rows:
        body = tilt_wxyz(r['body_wxyz'])
        e_q = abs(tilt_wxyz(r['imu_wxyz']) - body)
        e_a = abs(tilt_accel(r['accel']) - body)
        good = bool(r.get('valid')) and e_q <= tol_deg and e_a <= tol_deg
        ok &= good
        out.append({'axis': r['axis'], 'deg': r['deg'], 'body_tilt': round(body, 1), 'err_orientation': round(e_q, 1),
                    'err_accel': round(e_a, 1) if not math.isnan(e_a) else None, 'valid': bool(r.get('valid')),
                    'ok': good})
    return ok, {'rows': out}


def judge_timing(stamps, period_s=0.001, p99_max_s=0.003, long_share_max=0.10, leg_period=None, leg_expected_s=None,
                 tol=0.1):
    """P2. stamps: /joint_states header stamps (sim s). Pass: median gap = the manager's period, p99 within
    p99_max_s, at most long_share_max of the gaps longer than 1.5 periods (skipped cycles; Gazebo's c7 bag 6.5 %,
    Isaac 2026-11-25 0.01-1.7 %, a manager skipping every third cycle 33 %); if the statistics
    gave the leg controller's update period, within tol (relative) of expected."""
    g = np.diff(np.sort(np.asarray(stamps, float)))
    if len(g) < 10:
        return False, {'reason': f'{len(g)} gaps'}
    med, p99 = float(np.median(g)), float(np.percentile(g, 99))
    long_share = float(np.mean(g > 1.5 * period_s))
    d = {'median_ms': round(med * 1e3, 3), 'p99_ms': round(p99 * 1e3, 3), 'max_ms': round(float(g.max()) * 1e3, 3),
         'long_gap_share': round(long_share, 4), 'n': int(len(g) + 1)}
    ok = abs(med - period_s) <= 0.1 * period_s and p99 <= p99_max_s and long_share <= long_share_max
    if leg_period is not None and leg_expected_s:
        d['leg_period_ms'] = round(leg_period * 1e3, 3)
        ok &= abs(leg_period - leg_expected_s) <= tol * leg_expected_s
    elif leg_expected_s:
        d['leg_period_ms'] = None                   # statistics didn't carry it: reported, not judged
    return ok, d


def judge_arm_step(t, q, dq, goal, t_end, success, settle_s=0.5, tol_rad=0.02, vel_tol=0.05):
    """P3, one joint. t, q, dq: the joint's samples (sim s); goal: target position; t_end: when the
    trajectory ends (sim s); success: the JTC result. Pass: success, and at t_end + settle_s the joint is
    within tol_rad of the goal and moving slower than vel_tol."""
    t, q, dq = (np.asarray(v, float) for v in (t, q, dq))
    at = t_end + settle_s
    if not len(t) or t[-1] < at:
        return False, {'reason': 'no samples after the settle time', 'success': bool(success)}
    i = int(np.searchsorted(t, at))
    err, vel = abs(float(q[i]) - goal), abs(float(dq[i]))
    tail = (t >= t_end) & (t <= at)
    swing = float(q[tail].max() - q[tail].min()) if tail.any() else float('nan')
    ok = bool(success) and err <= tol_rad and vel <= vel_tol
    return ok, {'success': bool(success), 'err_rad': round(err, 4), 'vel_radps': round(vel, 4),
                'swing_after_end_rad': round(swing, 4)}


def judge_standing(tilt_deg, height_m, gz_height_m, tilt_max=3.0, height_tol=0.02):
    """P4. Pass: standing tilt <= tilt_max (Gazebo 0.8 deg) and trunk height within height_tol of Gazebo's."""
    ok = tilt_deg is not None and height_m is not None and tilt_deg <= tilt_max \
        and abs(height_m - gz_height_m) <= height_tol
    return ok, {'tilt_deg': tilt_deg, 'height_m': height_m, 'gazebo_height_m': gz_height_m}


def judge_gait(freq_hz, gz_freq_hz=4.05, tol=0.15):
    """P5 (with walk_compare's D0b rules): thigh frequency within tol (relative) of Gazebo's."""
    ok = freq_hz is not None and abs(freq_hz - gz_freq_hz) <= tol * gz_freq_hz
    return ok, {'freq_hz': freq_hz, 'gazebo_hz': gz_freq_hz}


IMU_ANGLES = (('roll', 0), ('roll', 15), ('roll', 30), ('roll', 60), ('roll', 90), ('pitch', 30))


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return [aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw]


def run_imu_probe(io, base_xyz, yaw_wxyz=(1.0, 0.0, 0.0, 0.0), angles=IMU_ANGLES, hold_steps=500):
    """P1 sequence on an IO with hold_root(xyz, wxyz) (teleport + zero velocities), step(), imu() ->
    (wxyz, accel, valid), body_wxyz(). The robot's bodies have gravity off (the probe's stage), so a held body
    is at rest and a correct IMU reports +g along body up. Returns the rows judge_imu takes."""
    rows = []
    for axis, deg in angles:
        q = quat_mul(list(yaw_wxyz), quat_axis_deg(axis, deg))
        for _ in range(hold_steps):
            io.hold_root(base_xyz, q)
            io.step()
        imu_q, accel, valid = io.imu()
        rows.append({'axis': axis, 'deg': deg, 'body_wxyz': [float(v) for v in io.body_wxyz()],
                     'imu_wxyz': [float(v) for v in imu_q], 'accel': [float(v) for v in accel], 'valid': bool(valid)})
    return rows


def hold_pose(spawn, lift_m):
    """P3: (xyz, wxyz) to hold the articulation root at: the spawn (x, y, z, yaw) raised by lift_m, upright."""
    x, y, z, yaw = (float(v) for v in spawn)
    return (x, y, z + float(lift_m)), (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))


def judge_health(gt_wxyz, imu_wxyz, js_stamps, physx_errors, tilt_tol_deg=3.0, physx_max=0):
    """Start-of-run health check (D1_probes.md §1.4), ~20 s of sim after stand-up.
    gt_wxyz / imu_wxyz: orientation samples (w, x, y, z) of ground truth and /imu over the same window;
    js_stamps: /joint_states stamps; physx_errors: count of 'PhysX error' lines in the launch log so far.
    Fails on: an IMU frozen while the body moves (2026-11-25: identity all run; upright, the tilt alone can't show
    it), IMU tilt off ground truth by more than tilt_tol_deg, a manager skipping cycles, PhysX errors."""
    d, ok = {}, True
    if len(gt_wxyz) < 5 or len(imu_wxyz) < 5:
        return False, {'reason': f'{len(gt_wxyz)} ground-truth / {len(imu_wxyz)} IMU samples'}
    g, i = np.asarray(gt_wxyz, float), np.asarray(imu_wxyz, float)
    g_range, i_range = float(np.ptp(g, axis=0).max()), float(np.ptp(i, axis=0).max())
    d['imu_frozen'] = g_range > 1e-3 and i_range < 1e-6
    ok &= not d['imu_frozen']
    m = min(len(g), len(i))
    idx_g, idx_i = np.linspace(0, len(g) - 1, m).astype(int), np.linspace(0, len(i) - 1, m).astype(int)
    errs = [abs(tilt_wxyz(i[b]) - tilt_wxyz(g[a])) for a, b in zip(idx_g, idx_i)]
    d['tilt_err_max_deg'] = round(max(errs), 2)
    ok &= d['tilt_err_max_deg'] <= tilt_tol_deg
    t_ok, t = judge_timing(js_stamps)
    d['timing'] = t
    ok &= t_ok
    d['physx_errors'] = int(physx_errors)
    ok &= physx_errors <= physx_max
    return bool(ok), d
