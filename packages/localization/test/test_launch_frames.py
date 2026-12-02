"""C1 H11: the localization launches and configs, read without a sim (notes/logs/C1.md "H11").

For localization:=ekf and own_ekf, every scene: each node runs on sim time; the TF tree from the EKFs is
REP-105 (map -> odom -> base_link) with one parent per frame; navsat_transform uses the local cartesian
datum = the scene's geo origin; the frame names in the configs are REP-105's."""
import importlib.util
import os
from pathlib import Path

import pytest
import yaml
from launch import LaunchContext
from launch.utilities import perform_substitutions
from launch_ros.utilities import evaluate_parameters

PKG = Path(__file__).resolve().parents[1]
REPO = PKG.parents[1]
SEEDS = [s['seed'] for s in yaml.safe_load(open(REPO / 'bench' / 'scenes.yaml'))['scenes']]
REP105 = {'map', 'odom', 'base_link'}


def launched(impl, seed):
    """[(package, executable, name, merged parameters, remappings)] of localization/launch/<impl>.launch.py."""
    spec = importlib.util.spec_from_file_location(impl, PKG / 'launch' / f'{impl}.launch.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ctx = LaunchContext()
    ctx.launch_configurations.update({'repo': str(REPO), 'seed': str(seed)})

    def sub(x):
        return x if x is None or isinstance(x, str) else perform_substitutions(ctx, x)

    out = []
    for node in mod.launch_setup(ctx):
        name = sub(node._Node__node_name)
        params = {}
        for p in evaluate_parameters(ctx, node._Node__parameters or []):
            if isinstance(p, dict):
                params.update(p)
            else:                                   # a parameter file: this node's section
                section = yaml.safe_load(open(p))
                params.update(section.get(name, {}).get('ros__parameters', {}))
        remaps = [(sub(a), sub(b)) for a, b in (node._Node__remappings or [])]
        out.append((node.node_package, node.node_executable, name, params, remaps))
    return out


@pytest.mark.parametrize('impl', ['ekf', 'own_ekf'])
@pytest.mark.parametrize('seed', SEEDS)
def test_every_localization_node_runs_on_sim_time(impl, seed):
    nodes = launched(impl, seed)
    assert nodes
    for pkg, exe, name, params, _ in nodes:
        assert params.get('use_sim_time') is True, f'{impl} {exe} {name}'


def test_ekf_tf_tree_is_rep105_with_one_parent_per_frame():
    edges = {}
    for _, exe, name, p, _ in launched('ekf', SEEDS[0]):
        if exe != 'ekf_node':
            continue
        assert {p['map_frame'], p['odom_frame'], p['base_link_frame']} == REP105, name
        assert p['publish_tf'] is True and p['two_d_mode'] is True, name
        # robot_localization: world_frame odom publishes odom -> base_link, world_frame map publishes map -> odom
        parent, child = ((p['odom_frame'], p['base_link_frame']) if p['world_frame'] == p['odom_frame']
                         else (p['map_frame'], p['odom_frame']))
        assert child not in edges, f'{child} has two parents: {edges.get(child)} and {parent}'
        edges[child] = parent
    assert edges == {'base_link': 'odom', 'odom': 'map'}


def test_ekf_outputs_go_to_the_frozen_topics():
    remaps = {name: dict(r) for _, _, name, _, r in launched('ekf', SEEDS[0]) if name}
    assert remaps['ekf_local']['odometry/filtered'] == '/odom'
    assert remaps['ekf_global']['odometry/filtered'] == '/odom/global'
    assert remaps['navsat_transform']['odometry/filtered'] == '/odom/global'


@pytest.mark.parametrize('seed', SEEDS)
def test_navsat_uses_the_local_cartesian_datum_of_the_scene(seed):
    scene = next(s for s in yaml.safe_load(open(REPO / 'bench' / 'scenes.yaml'))['scenes'] if s['seed'] == seed)
    nav = next(p for _, exe, _, p, _ in launched('ekf', seed) if exe == 'navsat_transform_node')
    assert nav['use_local_cartesian'] is True and nav['wait_for_datum'] is True and nav['zero_altitude'] is True
    lat, lon, heading = nav['datum']
    assert (lat, lon) == pytest.approx((scene['geo']['latitude_deg'], scene['geo']['longitude_deg']))
    assert heading == 0.0                           # map = the scene frame: x east (ENU)
    glob = next(p for _, _, name, p, _ in launched('ekf', seed) if name == 'ekf_global')
    x, y, yaw = scene['robot_start']['pose'][:3]
    assert glob['initial_state'][:6] == pytest.approx((x, y, 0.0, 0.0, 0.0, yaw))


def test_config_frame_names_are_rep105():
    found = []
    files = list((REPO / 'packages').glob('*/config/*.yaml')) + list((REPO / 'config').glob('*.yaml'))

    def walk(node, where):
        if isinstance(node, dict):
            for k, v in node.items():
                if isinstance(v, str) and k in ('map_frame', 'odom_frame', 'base_frame', 'base_link_frame',
                                                'world_frame', 'global_frame', 'robot_base_frame',
                                                'travel_frame'):
                    found.append((where, k, v))
                walk(v, where)
        elif isinstance(node, list):
            for v in node:
                walk(v, where)

    for f in files:
        for doc in yaml.safe_load_all(open(f)):
            walk(doc, f.relative_to(REPO))
    assert found
    bad = [f for f in found if f[2] not in REP105]
    assert not bad, bad
