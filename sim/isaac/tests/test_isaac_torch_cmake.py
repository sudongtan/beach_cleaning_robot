"""sim/isaac/tools/isaac_torch/TorchConfig.cmake: find_package(Torch) on Isaac's bundled torch, CPU only
(GPU session D1-1: the RL controller built against libtorch 2.5 failed in Isaac's process, which has torch
2.11 loaded; built against Isaac's torch, all six controllers activate)."""

import os
import shutil
import subprocess

import pytest

from conftest import ISAAC

CFG = ISAAC / 'tools' / 'isaac_torch'
SETUP = ISAAC / 'tools' / 'setup_ros_host.sh'
pytestmark = pytest.mark.skipif(shutil.which('cmake') is None, reason='needs cmake (Jazzy container)')


def _project(tmp_path):
    p = tmp_path / 'proj'
    p.mkdir()
    (p / 'CMakeLists.txt').write_text(
        'cmake_minimum_required(VERSION 3.16)\nproject(t NONE)\nfind_package(Torch REQUIRED)\n'
        'foreach(l ${TORCH_LIBRARIES})\n  get_target_property(loc ${l} IMPORTED_LOCATION)\n'
        '  message(STATUS "LIB ${loc}")\nendforeach()\nmessage(STATUS "INC ${TORCH_INCLUDE_DIRS}")\n'
        'message(STATUS "FLAGS ${CMAKE_CXX_FLAGS}")\n')
    return p


def _cmake(tmp_path, torch_root):
    env = dict(os.environ, ISAAC_TORCH=str(torch_root))
    return subprocess.run(['cmake', '-S', str(_project(tmp_path)), '-B', str(tmp_path / 'b'), f'-DTorch_DIR={CFG}'],
                          env=env, capture_output=True, text=True)


def test_finds_isaac_cpu_libraries(tmp_path):
    t = tmp_path / 'torch'
    (t / 'lib').mkdir(parents=True)
    (t / 'include' / 'torch' / 'csrc' / 'api' / 'include').mkdir(parents=True)
    for lib in ('torch', 'torch_cpu', 'c10', 'torch_cuda'):
        (t / 'lib' / f'lib{lib}.so').write_bytes(b'')
    r = _cmake(tmp_path, t)
    assert r.returncode == 0, r.stderr
    libs = [line.split('LIB ', 1)[1] for line in r.stdout.splitlines() if 'LIB ' in line]
    assert libs == [str(t / 'lib' / f'lib{x}.so') for x in ('torch', 'torch_cpu', 'c10')]   # no CUDA
    assert f'INC {t}/include;{t}/include/torch/csrc/api/include' in r.stdout
    assert '-D_GLIBCXX_USE_CXX11_ABI=1' in r.stdout


def test_missing_torch_fails_loudly(tmp_path):
    r = _cmake(tmp_path, tmp_path / 'nope')
    assert r.returncode != 0 and "Isaac's torch not found" in r.stderr


def test_setup_uses_it_when_isaac_torch_exists():
    s = SETUP.read_text()
    assert 'torch_dir=$REPO/sim/isaac/tools/isaac_torch' in s and 'TORCH_CMAKE=${TORCH_CMAKE:-auto}' in s
