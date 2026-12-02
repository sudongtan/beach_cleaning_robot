"""gpu_session_demo.sh on the Mac with stub sub-sessions (D1_demo.md §3.2): what it refuses, what it passes on to
gpu_session_d1_3.sh for the measured runs and the video run, and that a restart skips finished steps."""

import json
import re
import os
import shutil
import subprocess

import pytest

from conftest import ISAAC, REPO

D13_STUB = r'''#!/bin/bash
# records how it was called; the video run makes frames like isaac_app.py
OUT=$1
mkdir -p "$OUT/.done"
python3 - "$OUT" <<'EOF'
import json, os, sys
keys = ('ROW', 'SEEDS', 'SIM_CAP', 'BEACH_BRIDGE_OVERRIDES', 'PAR', 'HEALTH_MAX_WALL', 'APP_RUNS')
with open(os.path.join(os.environ['CALLS']), 'a') as f:
    f.write(json.dumps(dict(out=sys.argv[1], **{k: os.environ.get(k) for k in keys})) + '\n')
over = json.loads(os.environ.get('BEACH_BRIDGE_OVERRIDES') or '{}')
fr = (over.get('frames') or {})
if fr.get('enabled'):
    os.makedirs(fr['dir'], exist_ok=True)
    from PIL import Image
    times = [0.001] + [round(0.1 * k, 4) for k in range(1, 30)]
    for k, t in enumerate(times):
        Image.new('RGB', (64, 36), (k * 8, 0, 0)).save(os.path.join(fr['dir'], f'rgb_{k:04d}.png'))
    json.dump(times, open(os.path.join(fr['dir'], 'frame_times.json'), 'w'))
EOF
exit ${STUB_D13_RC:-0}
'''


def _repo(tmp_path, q10=True):
    repo = tmp_path / 'repo'
    tools = repo / 'sim' / 'isaac' / 'tools'
    tools.mkdir(parents=True)
    shutil.copy(ISAAC / 'tools' / 'gpu_session_demo.sh', tools)
    shutil.copy(ISAAC / 'tools' / 'demo_video.py', tools)
    (tools / 'gpu_session_d1_3.sh').write_text(D13_STUB)
    (tools / 'gpu_session_d1.sh').write_text('#!/bin/bash\nmkdir -p "$1/.done"; date > "$1/.done/ros"; '
                                             'echo "d1 $SKIP" >> "$CALLS_D1"\n')
    (tools / 'probe_session.py').write_text('import os, sys; sys.exit(int(os.environ.get("STUB_P0_RC", "0")))\n')
    (repo / 'bench').mkdir()
    bench = (REPO / 'bench' / 'bench.yaml').read_text()
    has = re.search(r'^ *limits_by_sim:', bench, re.M)
    if q10 and not has:                         # as after `git apply notes/briefs/D1_q10.patch`
        bench = bench.replace('  infra_retries: 1', '  limits_by_sim:\n    isaac:\n      stall_s: 1200\n  infra_retries: 1')
    if not q10 and has:                         # the patch is in bench.yaml since 3afec53: take it out
        bench = re.sub(r'^ *limits_by_sim:.*\n(?:^    .*\n)*', '', bench, flags=re.M)
        assert 'limits_by_sim' not in bench
    (repo / 'bench' / 'bench.yaml').write_text(bench)
    return repo


def _run(tmp_path, repo, **env):
    out = tmp_path / 'demo'
    e = dict(os.environ, REPO=str(repo), D1=str(tmp_path / 'd1'), CALLS=str(tmp_path / 'calls.jsonl'),
             CALLS_D1=str(tmp_path / 'calls_d1.txt'), RTF_EVERY_S='3600',
             PATH=f'{os.path.dirname(shutil.which("python3"))}:{os.environ["PATH"]}', **env)
    # demo_video.py's sheet needs PIL: the venv's python first on PATH
    import sys
    e['PATH'] = f'{os.path.dirname(sys.executable)}:{e["PATH"]}'
    p = subprocess.run(['bash', str(repo / 'sim' / 'isaac' / 'tools' / 'gpu_session_demo.sh'), str(out)],
                       env=e, capture_output=True, text=True, timeout=120)
    calls = [json.loads(x) for x in (tmp_path / 'calls.jsonl').read_text().splitlines()] \
        if (tmp_path / 'calls.jsonl').exists() else []
    return p, out, calls


def test_refuses_without_a_sim_cap(tmp_path):
    p, _, calls = _run(tmp_path, _repo(tmp_path))
    assert p.returncode == 2 and 'set SIM_CAP' in p.stdout and calls == []


def test_refuses_without_question_10s_limits(tmp_path):
    p, _, calls = _run(tmp_path, _repo(tmp_path, q10=False), SIM_CAP='1500')
    assert p.returncode == 2 and 'D1_q10.patch' in p.stdout and calls == []
    p, _, calls = _run(tmp_path, _repo(tmp_path / 'b', q10=False), SIM_CAP='1500', REQUIRE_Q10='0')   # the override
    assert p.returncode == 0


def test_measured_runs_then_video(tmp_path):
    p, out, calls = _run(tmp_path, _repo(tmp_path), SIM_CAP='3600', VIDEO_SIM_S='420')
    assert p.returncode == 0, p.stdout + p.stderr
    assert (tmp_path / 'calls_d1.txt').read_text().strip() == 'd1 pick_frames,pick_video,visual,controllers_system'
    runs, video = calls
    assert (runs['ROW'], runs['SEEDS'], runs['SIM_CAP'], runs['PAR']) == ('d1_demo_isaac', '3 6', '3600', '')
    assert runs['BEACH_BRIDGE_OVERRIDES'] == ''                          # measured runs: bridge.yaml as committed
    assert (out / 'runs' / '.done' / 'build').exists()                  # P0 built the workspace: not again
    assert (video['ROW'], video['SEEDS'], video['SIM_CAP'], video['HEALTH_MAX_WALL']) == \
        ('d1_demo_isaac_video', '3', '420', '900')
    fr = json.loads(video['BEACH_BRIDGE_OVERRIDES'])['frames']
    assert fr == {'enabled': True, 'dir': str(out / 'video_frames'), 'every_s': 0.1}
    assert (out / 'video_frames.tgz').exists() and (out / 'video_sheet.png').exists()
    assert (tmp_path / 'demo.tgz').exists()
    # restart: everything marked, nothing runs again
    p, _, calls2 = _run(tmp_path, _repo(tmp_path / 'r'), SIM_CAP='3600', VIDEO_SIM_S='420')
    assert p.returncode == 0 and len(calls2) == 2                        # calls.jsonl unchanged


def test_one_seed_per_instance_no_video(tmp_path):
    p, out, calls = _run(tmp_path, _repo(tmp_path), SIM_CAP='1500', SEEDS='6')
    assert p.returncode == 0
    assert len(calls) == 1 and calls[0]['SEEDS'] == '6' and calls[0]['SIM_CAP'] == '1500'
    assert not (out / 'video_frames.tgz').exists()


def test_p0_or_health_failure_stops(tmp_path):
    p, _, calls = _run(tmp_path, _repo(tmp_path), SIM_CAP='3600', STUB_P0_RC='1')
    assert p.returncode == 1 and calls == [] and 'FAILED: P0' in p.stdout
    p, out, calls = _run(tmp_path / 'h', _repo(tmp_path / 'h'), SIM_CAP='3600', STUB_D13_RC='1', VIDEO_SIM_S='420')
    assert p.returncode == 1 and len(calls) == 1 and not (out / '.done' / 'runs').exists()
