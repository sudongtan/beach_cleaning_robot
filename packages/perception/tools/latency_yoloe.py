#!/usr/bin/env python3
"""C3 check 2, offline: ms per frame of YOLOE n / s / m, PyTorch vs OpenVINO, 2 and 4 threads, 640 x 480.

  ~/venvs/beach_perception/bin/python packages/perception/tools/latency_yoloe.py [--images results/b6/dataset/images]
      [--json results/b6/check2_latency.json] [--frames 40]

Every combination runs in its own process: OMP_NUM_THREADS must be set before the import, and it doesn't limit
OpenVINO's own thread pool, so the process is also pinned to that many CPUs (taskset). Exports must exist
(export_yoloe.py); no other load on the machine.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]


def child(a):
    from ultralytics import YOLO, YOLOE
    cfg = yaml.safe_load(open(REPO / 'config' / 'perception.yaml'))['perception']['yoloe']
    models, stem = REPO / cfg['export_dir'], f'yoloe-26{a.size}-seg'
    if a.backend == 'openvino':
        model = YOLO(str(models / f'{stem}_openvino_model'), task='segment')
    else:
        os.chdir(models)
        model = YOLOE(f'{stem}.pt')
        model.load_prompt_embeddings(f'{stem}_prompts.npz')
    images = sorted(Path(a.images).glob('*.png'))[:a.frames + 5]
    ms = [sum(model.predict(str(p), imgsz=cfg['imgsz'], conf=cfg['min_confidence'], verbose=False)[0].speed.values())
          for p in images][5:]
    ms.sort()
    print(json.dumps({'size': a.size, 'backend': a.backend, 'threads': a.threads, 'median_ms': round(ms[len(ms) // 2], 1),
                      'p95_ms': round(ms[int(len(ms) * 0.95)], 1), 'frames': len(ms)}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', default=str(REPO / 'results' / 'b6' / 'dataset' / 'images'))
    ap.add_argument('--json', default='')
    ap.add_argument('--frames', type=int, default=40)
    ap.add_argument('--child', action='store_true')
    ap.add_argument('--size', default='s')
    ap.add_argument('--backend', default='openvino')
    ap.add_argument('--threads', type=int, default=2)
    a = ap.parse_args()
    if a.child:
        child(a)
        return
    out = []
    for size in 'nsm':
        for backend in ('pytorch', 'openvino'):
            for threads in (2, 4):
                env = dict(os.environ, OMP_NUM_THREADS=str(threads))
                r = subprocess.run(['taskset', '-c', f'0-{threads - 1}', sys.executable, __file__, '--child', '--images', a.images,
                                    '--frames', str(a.frames), '--size', size, '--backend', backend, '--threads', str(threads)],
                                   env=env, capture_output=True, text=True)
                line = r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else None
                out.append(json.loads(line) if line else {'size': size, 'backend': backend, 'threads': threads,
                                                          'error': r.stderr[-300:]})
                print(out[-1], flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
