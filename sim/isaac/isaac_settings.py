"""Kit / PhysX settings for the D1 Isaac app from bridge.yaml `physics` (pure Python, Mac-tested).

D1-2 (physics_bench.py, seed 3, ms per physics step at 1 kHz): as is 18.6, CPU dynamics 6.9, no physics ->
USD write-back 8.9, both 3.0. The app reads every state through the tensor API (RigidPrim, the articulation,
the IMU sensor) and the in-process ros2_control hardware, so it doesn't need PhysX to write transforms and
velocities back into USD after each step (Isaac Lab turns these off as well). Frames runs (run_d0.py
--frames) keep the defaults: the renderer reads USD.
"""

NO_USD_WRITEBACK = {'/physics/updateToUsd': False, '/physics/updateVelocitiesToUsd': False,
                    '/physics/updateParticlesToUsd': False, '/physics/updateForceSensorsToUsd': False}


def carb_settings(physics):
    """carb settings to apply before play for bridge.yaml `physics` (empty: Kit's defaults)."""
    return {} if physics.get('usd_writeback', True) else dict(NO_USD_WRITEBACK)


def apply(physics, settings=None):
    """Set them through carb (in the app); returns what was set."""
    s = carb_settings(physics)
    if s:
        import carb
        settings = settings or carb.settings.get_settings()
        for k, v in s.items():
            settings.set(k, v)
    return s
