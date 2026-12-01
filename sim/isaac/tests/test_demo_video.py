"""tools/demo_video.py on synthetic clips (D1_demo.md §3.4): both halves show the same sim time.

The Gazebo clip (25 fps, its first frame at sim 100 s) and the Isaac frames (every 0.1 sim s, frame_times.json) are
coloured by the sim second (red, green, blue, repeating); every sampled output frame must show the colour of its sim
time on both sides."""

import json
import shutil
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from conftest import ISAAC

sys.path.insert(0, str(ISAAC / 'tools'))
import demo_video as dv  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which('ffmpeg') is None, reason='needs ffmpeg')
COLORS = [(220, 0, 0), (0, 200, 0), (0, 0, 230)]
GZ_T0 = 100.0


def color_at(t):
    return COLORS[int(t) % 3]


@pytest.fixture(scope='module')
def clips(tmp_path_factory):
    d = tmp_path_factory.mktemp('clips')
    g = d / 'gz_png'
    g.mkdir()
    for k in range(25 * 20):                                           # sim 100 .. 120 s at 25 fps
        Image.new('RGB', (320, 180), color_at(GZ_T0 + k / 25)).save(g / f'g_{k:05d}.png')
    gz = d / 'gazebo.mp4'
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '25', '-i', str(g / 'g_%05d.png'),
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', str(gz)], check=True)
    i = d / 'isaac' / 'frames'
    i.mkdir(parents=True)
    times = [0.001] + [round(0.1 * k, 4) for k in range(1, 1201)]       # isaac_app: first step, then every 0.1 s
    for k, t in enumerate(times):
        Image.new('RGB', (256, 144), color_at(t)).save(i / f'rgb_{k:04d}.png')
    (i / 'frame_times.json').write_text(json.dumps(times))
    return gz, i


def decode(mp4, out):
    out.mkdir()
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', str(mp4), str(out / 'o_%05d.png')], check=True)
    return sorted(out.glob('o_*.png'))


def test_compose_aligns_both_sides_in_sim_time(clips, tmp_path):
    gz, frames = clips
    out = tmp_path / 'side.mp4'
    dv.main(['compose', '--gazebo', str(gz), '--gz-t0', str(GZ_T0), '--gz-rtf', '0.29', '--isaac-frames', str(frames),
             '--isaac-rtf', '0.143', '--start', '105', '--end', '111', '--speed', '2', '--out', str(out)])
    probe = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-show_streams', '-of', 'json', str(out)],
                                      capture_output=True, text=True, check=True).stdout)['streams'][0]
    assert (probe['codec_name'], probe['width'], probe['height'], probe['pix_fmt']) == ('h264', 1280, 360, 'yuv420p')
    assert out.stat().st_size < 10e6
    imgs = decode(out, tmp_path / 'dec')
    assert len(imgs) == 75                                              # 6 sim s at 2x = 3 s at 25 fps
    step = 2 / 25
    checked = 0
    for k, p in enumerate(imgs):
        t = 105 + k * step
        if min(t - int(t), int(t) + 1 - t) < 0.15:                      # near a colour change: skip
            continue
        a = np.asarray(Image.open(p).convert('RGB'), float)
        want = np.array(color_at(t), float)
        for x0 in (0, 640):                                             # Gazebo left, Isaac right; centre, off the labels
            got = a[150:210, x0 + 280:x0 + 360].mean(axis=(0, 1))
            assert np.abs(got - want).max() < 40, (k, t, x0, got, want)
        checked += 1
    assert checked > 40


def test_auto_speed_and_window_checks(clips, tmp_path):
    assert dv.auto_speed(0, 200) == 4.5 and dv.auto_speed(0, 30) == 1.0
    gz, frames = clips
    with pytest.raises(SystemExit):                                     # before the Gazebo clip starts
        dv.main(['compose', '--gazebo', str(gz), '--gz-t0', str(GZ_T0), '--gz-rtf', '0.29', '--isaac-frames',
                 str(frames), '--isaac-rtf', '0.14', '--start', '90', '--end', '95', '--out', str(tmp_path / 'x.mp4')])


def test_latest_frame_at_or_before():
    fr = [(0.001, 'a'), (0.1, 'b'), (0.2, 'c')]
    assert [dv.latest_at(fr, t) for t in (0.0, 0.05, 0.1, 0.15, 0.2, 9.0)] == [0, 0, 1, 1, 2, 2]


def test_sheet(clips, tmp_path):
    _, frames = clips
    out = tmp_path / 'sheet.png'
    dv.main(['sheet', '--frames', str(frames), '--out', str(out), '--n', '8'])
    img = Image.open(out)
    assert img.size == (4 * 320, 2 * 180)
