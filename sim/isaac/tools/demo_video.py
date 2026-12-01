#!/usr/bin/env python3
"""D1 demo video (notes/briefs/D1_demo.md §3.4, §5b): Gazebo left, Isaac right, the same sim-time window.

    demo_video.py compose --gazebo GZ.mp4 --gz-t0 S --gz-rtf R --isaac-frames DIR --isaac-rtf R
                          --start S --end S [--speed auto|X] [--fps 25] [--seed 3] [--max-mb 10] --out OUT.mp4
    demo_video.py sheet --frames DIR --out SHEET.png [--n 12] [--cols 4]

compose:
- Gazebo: record_video.py's MP4 (CameraVideoRecorder, sim time, 25 fps); --gz-t0 = the sim time of its first frame
  (from the laptop's run: when the recording started), so video time + gz_t0 = sim time.
- Isaac: isaac_app.py's frames (bridge.yaml frames: rgb_NNNN.png + frame_times.json, the sim time of each frame).
- Output frame k shows sim time start + k * speed / fps on both sides (Gazebo: the frame at that time, Isaac: the
  latest frame at or before it). Labels: the simulator, the sim time, each side's RTF, the speed-up. Composed in
  PIL (no ffmpeg drawtext needed: the Mac's ffmpeg has none), encoded with libx264 (H.264, yuv420p); the CRF goes up
  until the file is <= --max-mb.
- --speed auto: the window in about 45 s of video (D1_demo.md: ~30-60 s).

sheet: N frames spread over a frame folder in a grid, each labelled with its sim time (frame_times.json): the check
before the GPU instance is destroyed (the robot and the held item visible?).
"""

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HALF = (640, 360)


def font(size):
    try:
        return ImageFont.load_default(size=size)       # Pillow >= 10.1 (FreeType)
    except TypeError:
        return ImageFont.load_default()


def isaac_frames(d):
    """[(sim t, path)] sorted by time; frame_times.json maps rgb_NNNN.png (in name order) to sim times."""
    d = Path(d)
    pngs = sorted(d.rglob('rgb_*.png'))
    if not pngs:
        raise SystemExit(f'no rgb_*.png under {d}')
    tf = next(iter(sorted(d.rglob('frame_times.json'))), None)
    if tf is None:
        raise SystemExit(f'no frame_times.json under {d} (isaac_app.py writes it at the end of a frames run)')
    times = json.loads(tf.read_text())
    if len(times) != len(pngs):
        print(f'warning: {len(pngs)} frames, {len(times)} times: using the first {min(len(pngs), len(times))}',
              file=sys.stderr)
    return list(zip(times, pngs))[:min(len(pngs), len(times))]


def latest_at(frames, t):
    """Index of the latest frame at or before t (the first one if t is before all)."""
    lo, hi = 0, len(frames) - 1
    if t < frames[0][0]:
        return 0
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if frames[mid][0] <= t + 1e-9:
            lo = mid
        else:
            hi = mid - 1
    return lo


def auto_speed(start, end, target_s=45.0):
    return max(1.0, math.ceil((end - start) / target_s * 2) / 2)      # in 0.5 steps


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f'{" ".join(map(str, cmd))}\n{p.stderr[-2000:]}')
    return p.stdout


def gazebo_frames(mp4, gz_t0, start, end, step, tmp):
    """PNGs of the Gazebo clip at sim times start, start + step, ... (< end): [(sim t, path)]."""
    out = Path(tmp) / 'gz'
    out.mkdir()
    a = start - gz_t0
    if a < -1e-6:
        raise SystemExit(f'--start {start} is before the Gazebo clip begins (gz_t0 {gz_t0})')
    n = int(round((end - start) / step))
    # one output frame per step of sim time: select the clip frame nearest each sample time
    run(['ffmpeg', '-y', '-loglevel', 'error', '-ss', f'{a:.3f}', '-i', str(mp4), '-t', f'{end - start:.3f}',
         '-vf', f'fps={1.0 / step:.6f}:round=near,scale={HALF[0]}:{HALF[1]}:force_original_aspect_ratio=decrease,'
                f'pad={HALF[0]}:{HALF[1]}:(ow-iw)/2:(oh-ih)/2', '-frames:v', str(n), str(out / 'g_%06d.png')])
    pngs = sorted(out.glob('g_*.png'))
    if not pngs:
        raise SystemExit(f'no frames from {mp4} in [{a:.1f}, {a + end - start:.1f}] s of video')
    return [(start + k * step, p) for k, p in enumerate(pngs)]


def fit(img):
    img = img.convert('RGB')
    img.thumbnail(HALF)
    canvas = Image.new('RGB', HALF, (0, 0, 0))
    canvas.paste(img, ((HALF[0] - img.width) // 2, (HALF[1] - img.height) // 2))
    return canvas


def label(img, top, bottom, f_big, f_small):
    d = ImageDraw.Draw(img)
    for text, xy, f in ((top, (10, 8), f_big), (bottom, (10, HALF[1] - 30), f_small)):
        box = d.textbbox(xy, text, font=f)
        d.rectangle((box[0] - 5, box[1] - 4, box[2] + 5, box[3] + 4), fill=(0, 0, 0))
        d.text(xy, text, font=f, fill=(255, 255, 255))
    return img


def compose(a):
    speed = auto_speed(a.start, a.end) if a.speed == 'auto' else float(a.speed)
    step = speed / a.fps                                               # sim s per output frame
    isaac = isaac_frames(a.isaac_frames)
    if isaac[-1][0] < a.end - 0.5:
        print(f'warning: Isaac frames end at sim {isaac[-1][0]:.1f} s, before --end {a.end}', file=sys.stderr)
    f_big, f_small = font(22), font(16)
    tmp = tempfile.mkdtemp(prefix='demo_video_')
    try:
        gz = gazebo_frames(a.gazebo, a.gz_t0, a.start, a.end, step, tmp)
        comp = Path(tmp) / 'comp'
        comp.mkdir()
        cap = f'{speed:g}x sim speed' if speed != 1 else 'real sim speed'
        for k, (t, gp) in enumerate(gz):
            left = label(fit(Image.open(gp)), f'Gazebo  (RTF {a.gz_rtf:.2f})', f'seed {a.seed}   sim {t:7.1f} s   {cap}',
                         f_big, f_small)
            ti, ip = isaac[latest_at(isaac, t)]
            right = label(fit(Image.open(ip)), f'Isaac Sim  (RTF {a.isaac_rtf:.2f})',
                          f'seed {a.seed}   sim {t:7.1f} s   {cap}', f_big, f_small)
            frame = Image.new('RGB', (2 * HALF[0], HALF[1]))
            frame.paste(left, (0, 0))
            frame.paste(right, (HALF[0], 0))
            frame.save(comp / f'c_{k:06d}.png')
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        for crf in (23, 26, 29, 32, 35):
            run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(a.fps), '-i', str(comp / 'c_%06d.png'),
                 '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', str(crf), '-movflags', '+faststart', str(out)])
            mb = out.stat().st_size / 1e6
            if mb <= a.max_mb:
                break
        info = {'out': str(out), 'frames': len(gz), 'video_s': round(len(gz) / a.fps, 2), 'speed': speed,
                'sim_window': [a.start, round(a.start + len(gz) * step, 3)], 'crf': crf, 'mb': round(mb, 2),
                'isaac_frames_used': len({latest_at(isaac, t) for t, _ in gz})}
        print(json.dumps(info))
        if mb > a.max_mb:
            raise SystemExit(f'{out}: {mb:.1f} MB > {a.max_mb} MB even at CRF {crf}')
        return info
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def sheet(a):
    d = Path(a.frames)
    pngs = sorted(d.rglob('rgb_*.png'))
    if not pngs:
        raise SystemExit(f'no rgb_*.png under {d}')
    tf = next(iter(sorted(d.rglob('frame_times.json'))), None)
    times = json.loads(tf.read_text()) if tf else None
    n = min(a.n, len(pngs))
    idx = sorted({round(i * (len(pngs) - 1) / max(n - 1, 1)) for i in range(n)})
    cw, ch = 320, 180
    rows = math.ceil(len(idx) / a.cols)
    img = Image.new('RGB', (a.cols * cw, rows * ch), (128, 128, 128))
    f = font(14)
    for k, i in enumerate(idx):
        cell = Image.open(pngs[i]).convert('RGB')
        cell.thumbnail((cw, ch))
        x, y = (k % a.cols) * cw, (k // a.cols) * ch
        img.paste(cell, (x, y))
        t = f'sim {times[i]:.1f} s' if times and i < len(times) else pngs[i].name
        ImageDraw.Draw(img).text((x + 6, y + 4), f'{t}  ({pngs[i].name})', font=f, fill=(255, 255, 0))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    img.save(a.out)
    print(json.dumps({'out': a.out, 'frames': len(pngs), 'shown': len(idx),
                      'times': [times[0], times[-1]] if times else None}))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('compose')
    c.add_argument('--gazebo', required=True)
    c.add_argument('--gz-t0', type=float, required=True, help='sim time of the Gazebo clip\'s first frame')
    c.add_argument('--gz-rtf', type=float, required=True)
    c.add_argument('--isaac-frames', required=True)
    c.add_argument('--isaac-rtf', type=float, required=True)
    c.add_argument('--start', type=float, required=True)
    c.add_argument('--end', type=float, required=True)
    c.add_argument('--speed', default='auto')
    c.add_argument('--fps', type=int, default=25)
    c.add_argument('--seed', default='3')
    c.add_argument('--max-mb', type=float, default=10.0)
    c.add_argument('--out', required=True)
    s = sub.add_parser('sheet')
    s.add_argument('--frames', required=True)
    s.add_argument('--out', required=True)
    s.add_argument('--n', type=int, default=12)
    s.add_argument('--cols', type=int, default=4)
    a = ap.parse_args(argv)
    if a.cmd == 'compose':
        if a.end <= a.start:
            raise SystemExit('--end must be after --start')
        compose(a)
    else:
        sheet(a)


if __name__ == '__main__':
    main()
