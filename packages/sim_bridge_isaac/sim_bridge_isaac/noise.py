"""Sensor noise as Gazebo applies it (gz-sensors GaussianNoiseModel), and the GNSS fix.

gz-sensors GaussianNoiseModel: at construction a bias is drawn once, N(bias_mean, bias_stddev), with a
random sign; every sample adds bias + N(mean, stddev). The xacro sets mean 0, bias_mean 0 for the
localization IMU and GNSS (config/sensors.yaml). Gazebo's NavSat applies the horizontal noise to
latitude and longitude in DEGREES with one model (stddev_m / 111320 deg), so east noise in metres is
the north noise times cos(latitude) (sensors.yaml; gnss_relay fills the covariance the same way).
"""

import math

import numpy as np

M_PER_DEG = 111320.0               # beach_robot_gazebo.urdf.xacro m_per_deg
WGS84_A = 6378137.0
WGS84_E2 = 6.69437999014e-3


class Gaussian:
    def __init__(self, rng, stddev, bias_mean=0.0, bias_stddev=0.0, mean=0.0):
        self.rng = rng
        self.stddev, self.mean = float(stddev), float(mean)
        b = rng.normal(bias_mean, bias_stddev) if bias_stddev > 0 else float(bias_mean)
        self.bias = b if rng.random() < 0.5 else -b

    def apply(self, value):
        return value + self.bias + (self.rng.normal(self.mean, self.stddev) if self.stddev > 0 else self.mean)


class ImuNoise:
    """Per-axis models for config/sensors.yaml `imu` (gyro and accelerometer)."""

    def __init__(self, cfg, seed=None):
        rng = np.random.default_rng(seed)
        self.gyro = [Gaussian(rng, cfg['gyro_noise_stddev'], 0.0, cfg['gyro_bias_stddev']) for _ in range(3)]
        self.accel = [Gaussian(rng, cfg['accel_noise_stddev'], 0.0, cfg['accel_bias_stddev']) for _ in range(3)]

    def apply(self, gyro, accel):
        return ([m.apply(v) for m, v in zip(self.gyro, gyro)], [m.apply(v) for m, v in zip(self.accel, accel)])


def enu_to_geodetic(east, north, up, lat0_deg, lon0_deg, h0):
    """Local ENU offset (m) from the origin to (lat deg, lon deg, h m): WGS84 radii of curvature at the
    origin (the scene is < 100 m across: the error against a full ECEF conversion is far below 1 mm)."""
    lat0 = math.radians(lat0_deg)
    s = math.sin(lat0)
    n_radius = WGS84_A / math.sqrt(1 - WGS84_E2 * s * s)
    m_radius = WGS84_A * (1 - WGS84_E2) / (1 - WGS84_E2 * s * s) ** 1.5
    return (lat0_deg + math.degrees(north / m_radius),
            lon0_deg + math.degrees(east / (n_radius * math.cos(lat0))), h0 + up)


class GnssNoise:
    def __init__(self, cfg, seed=None):
        rng = np.random.default_rng(seed)
        h = cfg['horizontal_noise_stddev_m'] / M_PER_DEG     # degrees, as the xacro converts
        self.lat = Gaussian(rng, h)
        self.lon = Gaussian(rng, h)
        self.alt = Gaussian(rng, cfg['vertical_noise_stddev_m'])
        self.sigma_n = cfg['horizontal_noise_stddev_m']
        self.sigma_u = cfg['vertical_noise_stddev_m']
        self.cov_type = cfg['covariance_type']

    def fix(self, east, north, up, geo):
        lat, lon, alt = enu_to_geodetic(east, north, up, geo['latitude_deg'], geo['longitude_deg'],
                                        geo['elevation_m'])
        return self.lat.apply(lat), self.lon.apply(lon), self.alt.apply(alt)

    def covariance(self, lat_deg):
        """gnss_relay.py: diagonal ENU covariance, m^2."""
        sigma_e = self.sigma_n * math.cos(math.radians(lat_deg))
        return [sigma_e ** 2, 0.0, 0.0, 0.0, self.sigma_n ** 2, 0.0, 0.0, 0.0, self.sigma_u ** 2]
