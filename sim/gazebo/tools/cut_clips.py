"""Usage: cut_clips.py SRC.mp4 OUT_DIR.
Portfolio v1 clips from results/c3c4/video/full_s4.mp4 (c3c4_video.sh, seed 4, b5_single setup): segments in video
seconds, sped up, captioned; H.264 mp4 at 960x540 + a GIF preview of the highlight."""
import sys
import cv2
from PIL import Image

SRC, OUT = sys.argv[1], sys.argv[2]
CLIPS = {
    'highlight_s4': [(20, 100, 4, 'Picks a glass bottle, stores it in the recyclable compartment (4x)'),
                     (225, 305, 4, 'At the recyclable bin: places the bottle (4x)')],
    'failure_s4': [(328, 350, 2, 'Steps to the residual bin; its approach check fails (2x)'),
                   (350, 370, 2, 'Escape: backs out, turns, comes back (2x)'),
                   (370, 400, 2, 'Second approach settles on the bin axis; unload starts (2x)')],
}
W, H, FPS = 960, 540, 25
cap = cv2.VideoCapture(SRC)
for name, segs in CLIPS.items():
    w = cv2.VideoWriter(f'{OUT}/{name}.mp4', cv2.VideoWriter_fourcc(*'avc1'), FPS, (W, H))
    gif, n = [], 0
    for t0, t1, speed, text in segs:
        for k in range(int(t0 * FPS), int(t1 * FPS), speed):
            cap.set(cv2.CAP_PROP_POS_FRAMES, k)
            ok, f = cap.read()
            if not ok:
                break
            f = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
            cv2.rectangle(f, (0, H - 44), (W, H), (0, 0, 0), -1)
            cv2.putText(f, text, (14, H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            w.write(f)
            if name == 'highlight_s4' and n % 12 == 0:
                gif.append(Image.fromarray(cv2.cvtColor(cv2.resize(f, (320, 180), interpolation=cv2.INTER_AREA),
                                                        cv2.COLOR_BGR2RGB)).quantize(32, dither=Image.Dither.NONE))
            n += 1
    w.release()
    print(name, n, 'frames', round(n / FPS, 1), 's')
    if gif:
        gif[0].save(f'{OUT}/{name}.gif', save_all=True, disposal=1, append_images=gif[1:], duration=480, loop=0, optimize=True)
