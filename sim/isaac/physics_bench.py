# REQUIRES_GPU (the `run` part; `apply_variant` is plain pxr and Mac-tested)
"""How long one PhysX step of a D1 stage takes, per physics-settings variant (D1-2).

D1-1/D1-2: the Isaac app spent ~18 ms per loop in SimulationManager.step(1) (RTF 0.05 at 1 kHz); the
controller manager's own statistics put all controllers + hardware read/write under ~1.3 ms. D0 had
~15 ms per step too (it stepped 5x less often). This script opens a composed stage (d1_stage.py output),
applies one variant in the session layer, plays and times N steps, so the cost can be pinned on a
setting without a profiler (the vast.ai container has no SYS_PTRACE).

    /isaac-sim/python.sh sim/isaac/physics_bench.py --stage RUN/d1_3.usda --out OUT.json [--steps 500]
"""

import argparse
import json
import sys
import time
from pathlib import Path

VARIANTS = {
    'as_is': {},
    'cpu': {'gpu_dynamics': False},                       # CPU dynamics + MBP broadphase
    'iters4': {'iterations': (4, 0)},                     # robot_lab / Isaac Lab Go2 solver iterations
    'cpu_iters4': {'gpu_dynamics': False, 'iterations': (4, 0)},
    'no_terrain': {'terrain_collision': False},           # lower bound: the 131k-triangle terrain mesh off
    'hz200': {'hz': 200},                                 # bridge.yaml's documented fallback rate
    'cpu_no_terrain': {'gpu_dynamics': False, 'terrain_collision': False},
    'cpu_hz500': {'gpu_dynamics': False, 'hz': 500},
    'cpu_hz200': {'gpu_dynamics': False, 'hz': 200},
    # no physics -> USD write-back after every step (Isaac Lab's SimulationContext turns these off)
    'no_usd': {'carb': 'NO_USD'},
    'cpu_no_usd': {'gpu_dynamics': False, 'carb': 'NO_USD'},
}
NO_USD = {'/physics/updateToUsd': False, '/physics/updateVelocitiesToUsd': False,
          '/physics/updateParticlesToUsd': False, '/physics/updateForceSensorsToUsd': False,
          '/physics/outputVelocitiesLocalSpace': False}
USD_DEFAULTS = {k: None for k in NO_USD}
TERRAIN = '/World/Environment/terrain/mesh'


def apply_variant(stage, variant, articulation_root):
    """Author the variant's settings (in the stage's current edit target)."""
    from pxr import Sdf
    v = VARIANTS[variant]
    scene = next(p for p in stage.Traverse() if p.GetTypeName() == 'PhysicsScene')
    if 'gpu_dynamics' in v:
        scene.AddAppliedSchema('PhysxSceneAPI')
        scene.CreateAttribute('physxScene:enableGPUDynamics', Sdf.ValueTypeNames.Bool).Set(v['gpu_dynamics'])
        scene.CreateAttribute('physxScene:broadphaseType', Sdf.ValueTypeNames.Token).Set(
            'GPU' if v['gpu_dynamics'] else 'MBP')
    if 'hz' in v:
        scene.CreateAttribute('physxScene:timeStepsPerSecond', Sdf.ValueTypeNames.UInt).Set(int(v['hz']))
    if 'iterations' in v:
        art = stage.GetPrimAtPath(articulation_root)
        art.AddAppliedSchema('PhysxArticulationAPI')
        pos, vel = v['iterations']
        art.CreateAttribute('physxArticulation:solverPositionIterationCount', Sdf.ValueTypeNames.Int).Set(pos)
        art.CreateAttribute('physxArticulation:solverVelocityIterationCount', Sdf.ValueTypeNames.Int).Set(vel)
    if v.get('terrain_collision') is False:
        t = stage.GetPrimAtPath(TERRAIN)
        if t:
            t.CreateAttribute('physics:collisionEnabled', Sdf.ValueTypeNames.Bool).Set(False)
    return v


def run(stage_path, out, steps, variants):
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True})
    import omni.timeline
    import omni.usd
    from isaacsim.core.simulation_manager import SimulationManager
    from pxr import Usd, UsdPhysics
    res = {'stage': str(stage_path), 'steps': steps, 'variants': {}}
    for name in variants:
        ctx = omni.usd.get_context()
        ctx.open_stage(str(stage_path))
        for _ in range(5):
            app.update()
        stage = ctx.get_stage()
        root = next(str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI))
        stage.SetEditTarget(Usd.EditTarget(stage.GetSessionLayer()))
        v = apply_variant(stage, name, root)
        import carb
        cs = carb.settings.get_settings()
        if not res.get('carb_defaults'):
            res['carb_defaults'] = {k: cs.get(k) for k in NO_USD}
        for k, default in res['carb_defaults'].items():      # each variant starts from the defaults
            cs.set(k, NO_USD[k] if v.get('carb') == 'NO_USD' else default)
        hz = v.get('hz', 1000)
        SimulationManager.set_physics_dt(1.0 / hz)
        omni.timeline.get_timeline_interface().play()
        app.update()
        omni.timeline.get_timeline_interface().pause()
        app.update()
        SimulationManager.step(steps=20)                      # warm-up
        t = time.perf_counter()
        for _ in range(steps):
            SimulationManager.step(steps=1)
        wall = time.perf_counter() - t
        ms = 1000.0 * wall / steps
        res['variants'][name] = {'ms_per_step': round(ms, 3), 'hz': hz, 'rtf_physics_only': round(1.0 / hz / (wall / steps), 3)}
        print(f'{name}: {ms:.3f} ms/step at {hz} Hz -> RTF (physics only) {1.0 / hz / (wall / steps):.3f}', flush=True)
        omni.timeline.get_timeline_interface().stop()
        app.update()
        Path(out).write_text(json.dumps(res, indent=1))
    app.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--stage', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int, default=500)
    ap.add_argument('--variants', default=','.join(VARIANTS))
    a = ap.parse_args()
    run(a.stage, a.out, a.steps, [v for v in a.variants.split(',') if v])


if __name__ == '__main__':
    sys.exit(main())
