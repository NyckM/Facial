"""Writes the frames of a clip as pictures, the way the Studio page samples them (24 per second, at most
300, longest side 1280).   .venv-gnm\\Scripts\\python tools\\dump_frames.py clip.mp4 out_dir [--max N]"""
import argparse
import shutil
from pathlib import Path

import cv2

ap = argparse.ArgumentParser()
ap.add_argument("clip"); ap.add_argument("out")
ap.add_argument("--fps", type=float, default=24.0)
ap.add_argument("--max", type=int, default=300)
ap.add_argument("--native", action="store_true", help="every frame of the clip, not 24 per second")
a = ap.parse_args()
out = Path(a.out)
shutil.rmtree(out, ignore_errors=True)
out.mkdir(parents=True)
cap = cv2.VideoCapture(a.clip)
src_fps = cap.get(cv2.CAP_PROP_FPS) or a.fps
n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
if a.native:
    a.fps, stride = src_fps, 1
    want = list(range(a.max))
else:
    count = max(1, int(n_src / src_fps * a.fps))
    stride = -(-count // 300)
    want = [min(n_src - 1, int(round(f / a.fps * src_fps))) for f in range(0, count, stride)][:a.max]
k, n = 0, 0
while n < len(want):
    okay, frame = cap.read()
    if not okay:
        break
    if k == want[n]:
        h, w = frame.shape[:2]
        s = min(1.0, 1280 / max(h, w))
        if s < 1:
            frame = cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / f"f{n:04d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 93])
        n += 1
    k += 1
print(f"{n} quadros de {a.clip} ({src_fps:.2f} fps na origem, {a.fps / stride:.2f} fps amostrado)")
(out / "fps.txt").write_text(str(a.fps / stride))
