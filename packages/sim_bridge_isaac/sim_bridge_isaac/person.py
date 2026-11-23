"""The walking person's pose at sim time t, from the scene manifest's timeline.

Same interpolation as sim_bridge_gazebo/scripts/ground_truth.py GroundTruth.person_pose (the Gazebo
actor's waypoints come from the same samples); the Mac test checks both give the same values. Used by
the Isaac app to move the kinematic stand-in. /people itself comes from the reused Gazebo code.
"""

import bisect
import math


class Timeline:
    def __init__(self, person):
        """person: the manifest's `person` entry ({timeline: [[t, x, y, ground_z, yaw], ...], loop})."""
        self.person = person
        self.tl = person['timeline']
        self.times = [s[0] for s in self.tl]
        self.period = self.times[-1]

    def pose(self, t):
        """[x, y, ground_z, yaw] at sim time t."""
        tl = self.tl
        if self.person['loop'] and self.period > 0:
            t = t % self.period
        if t >= self.times[-1]:
            return list(tl[-1][1:])
        k = max(0, bisect.bisect_right(self.times, t) - 1)
        t0, t1 = self.times[k], self.times[k + 1]
        f = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
        a, b = tl[k], tl[k + 1]
        dyaw = math.atan2(math.sin(b[4] - a[4]), math.cos(b[4] - a[4]))
        return [a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]),
                a[3] + f * (b[3] - a[3]), a[4] + f * dyaw]
