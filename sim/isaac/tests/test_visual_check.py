"""D1 §7b visual check stage: same items, cameras and layout as Gazebo's tool; materials right."""

import ast
import math
import sys
from pathlib import Path

import pytest
import yaml
from pxr import Usd, UsdGeom, UsdShade

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import load_scene as ls  # noqa: E402
import visual_check as vc  # noqa: E402

GZ_TOOL = REPO / 'sim' / 'gazebo' / 'tools' / 'visual_check.py'


def gazebo_constants():
    """ITEMS, ROWS, CAM_H, PITCH from the Gazebo tool's source (it imports gz-only modules)."""
    tree = ast.parse(GZ_TOOL.read_text())
    env = {'math': math}
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) in ('ITEMS', 'ROWS') or
                                                isinstance(t, ast.Tuple) for t in node.targets):
            exec(compile(ast.Module([node], []), 'gz', 'exec'), env)
    return env


@pytest.fixture(scope='module')
def stage(tmp_path_factory):
    out = tmp_path_factory.mktemp('vc')
    path = vc.build(out)
    return Usd.Stage.Open(str(path))


def test_same_constants_as_gazebo_tool():
    g = gazebo_constants()
    assert g['ITEMS'] == vc.ITEMS
    assert g['ROWS'] == vc.ROWS
    assert g['CAM_H'] == vc.CAM_H and g['PITCH'] == vc.PITCH


def test_gazebo_clip_values():
    src = GZ_TOOL.read_text()
    assert f"ls.sub(clip, 'near', '{vc.CLIP[0]}')" in src
    assert f"ls.sub(clip, 'far', '{int(vc.CLIP[1])}')" in src


def test_cameras_match(stage):
    sensors = yaml.safe_load((REPO / 'config' / 'sensors.yaml').read_text())['camera']
    names = [p.GetName() for p in stage.GetPrimAtPath('/World/Cameras').GetChildren()]
    assert names == vc.camera_names()
    _, cams = vc.layout()
    for cname, pos in cams:
        cam = UsdGeom.Camera(stage.GetPrimAtPath(f'/World/Cameras/{cname}'))
        m = cam.GetPrim().GetCustomDataByKey('beach:resolution')
        assert (m[0], m[1]) == (sensors['width'], sensors['height'])
        hfov = 2 * math.atan(cam.GetHorizontalApertureAttr().Get() / 2 / cam.GetFocalLengthAttr().Get())
        assert hfov == pytest.approx(sensors['horizontal_fov_rad'], abs=1e-4)
        assert tuple(cam.GetClippingRangeAttr().Get()) == pytest.approx(vc.CLIP)
        x = UsdGeom.Xformable(cam).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        assert tuple(x.ExtractTranslation()) == pytest.approx(pos)
        # optical axis (USD camera looks down -z) pitched 20 deg below the horizon, facing +x
        fwd = x.TransformDir((0, 0, -1)).GetNormalized()
        assert fwd[0] == pytest.approx(math.cos(vc.PITCH), abs=1e-6)
        assert fwd[2] == pytest.approx(-math.sin(vc.PITCH), abs=1e-6)
        assert fwd[1] == pytest.approx(0.0, abs=1e-6)


def test_items_in_gazebo_layout(stage):
    items, _ = vc.layout()
    assert len(items) == 4 * len(vc.ITEMS)
    for row, name, (x, y, yaw), z in items:
        p = stage.GetPrimAtPath(f'/World/VisualCheck/{ls.safe_name(f"{row}_{name}")}')
        assert p.IsValid(), (row, name)
        t = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
        assert tuple(t) == pytest.approx((x, y, z))


def bound_material(prim):
    mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    return mat


def surface_input(mat, name):
    sh = UsdShade.Shader(mat.GetPrim().GetChild('PreviewSurface'))
    return sh.GetInput(name)


def test_textures_resolve_and_see_through_bodies(stage, tmp_path):
    objects = yaml.safe_load((REPO / 'sim' / 'common' / 'objects.yaml').read_text())
    checked_tex = checked_alpha = 0
    for name in vc.ITEMS:
        visuals = objects['trash'][name]['visuals']
        root = stage.GetPrimAtPath(f'/World/VisualCheck/{ls.safe_name("1m_" + name)}')
        for k, vis in enumerate(visuals):
            mesh = root.GetChild(f'visual_{k}')
            mat = bound_material(mesh)
            assert mat, (name, k)
            if 'texture' in vis:
                tex = UsdShade.Shader(mat.GetPrim().GetChild('albedo'))
                asset = tex.GetInput('file').Get()
                resolved = Path(stage.GetRootLayer().realPath).parent / asset.path
                assert resolved.resolve().is_file(), (name, asset.path)
                assert resolved.resolve() == (REPO / 'sim' / 'common' / vis['texture']).resolve()
                checked_tex += 1
            else:
                a = float(vis['color'][3])
                op = surface_input(mat, 'opacity').Get()
                assert op == pytest.approx(a, abs=1e-4), name
                if a < 1.0:
                    assert op < 1.0, f'{name}: see-through body must have material opacity < 1'
                    checked_alpha += 1
    assert checked_tex == len(vc.ITEMS)               # every item has a printed label
    assert checked_alpha == 3                         # PET, glass bottle, glass jar bodies


def test_sheet_layout(tmp_path):
    from PIL import Image
    render = tmp_path / 'render' / 'rgb'
    for i, cname in enumerate(vc.camera_names()):
        d = render / cname
        d.mkdir(parents=True)
        Image.new('RGB', (640, 480), (i * 20, 100, 100)).save(d / 'rgb_0000.png')
    isaac, sbs, missing = vc.sheet(tmp_path)
    assert missing == []
    s = Image.open(isaac)
    assert s.size == Image.open(vc.GAZEBO_SHEET).size          # same layout as Gazebo's sheet
    # tile i sits where Gazebo's tile i sits
    for i in (0, 5, 10):
        x, y = (i % vc.COLS) * vc.TILE[0] + 200, (i // vc.COLS) * vc.TILE[1] + 200
        assert s.getpixel((x, y))[0] == i * 20
    assert Image.open(sbs).size == (4 * vc.TILE[0], 6 * vc.TILE[1])


def test_sheet_reports_missing(tmp_path):
    (tmp_path / 'render' / 'rgb').mkdir(parents=True)
    _, _, missing = vc.sheet(tmp_path)
    assert missing == vc.camera_names()


def _fake_render(tmp_path):
    from PIL import Image
    for cname in vc.camera_names():
        d = tmp_path / 'render' / 'rgb' / cname
        d.mkdir(parents=True)
        Image.new('RGB', (640, 480), (90, 90, 90)).save(d / 'rgb_0000.png')


def test_sheet_without_pxr(tmp_path):
    """GPU session D1-1: `sheet` ran under Isaac's bare python.sh (no SimulationApp, so no pxr) and
    died at the module-level pxr import. Only `build` needs pxr."""
    import subprocess
    _fake_render(tmp_path)
    code = ("import sys; sys.modules['pxr'] = None; sys.argv = ['visual_check.py', 'sheet', '--out', sys.argv[1]]; "
            f"sys.path.insert(0, {str(vc.HERE)!r}); import runpy; runpy.run_path({str(vc.HERE / 'visual_check.py')!r}, run_name='__main__')")
    r = subprocess.run([sys.executable, '-c', code, str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / 'side_by_side.png').exists()


def test_sheet_without_gazebo_sheet(tmp_path, monkeypatch):
    """The GPU host has no results/ (the upload excludes it): grey Gazebo tiles, no crash."""
    _fake_render(tmp_path)
    monkeypatch.setattr(vc, 'GAZEBO_SHEET', tmp_path / 'nope.png')
    isaac, sbs, missing = vc.sheet(tmp_path)
    assert missing == [] and sbs.exists()
