"""Writes the clip's own frame for each frame of a tracking, at the clip's full size, as numbered JPEGs.

    .venv-gnm\\Scripts\\python tools\\clip_frames.py clip.mp4 out_dir --frames 147 --fps 24 [--shift 0]

The frame of the clip for a tracked frame is the one on screen at that time (refine_track.frame_map), moved by
--shift when the refinement found the stored clip a frame out of step. Runs in GNM Prediction's environment,
which has the video decoder; the app's own Python has none."""
import argparse
import shutil
from pathlib import Path

import cv2

ap = argparse.ArgumentParser()
ap.add_argument("clip"); ap.add_argument("out")
ap.add_argument("--frames", type=int, required=True)
ap.add_argument("--fps", type=float, required=True)
ap.add_argument("--shift", type=int, default=0)
a = ap.parse_args()
out = Path(a.out)
shutil.rmtree(out, ignore_errors=True)
out.mkdir(parents=True)
cap = cv2.VideoCapture(a.clip)
n_video, v_fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or a.fps
want = [min(n_video - 1, max(0, int(round(f / a.fps * v_fps)) + a.shift)) for f in range(a.frames)]
pos, frame, wrote = -1, None, 0
for f, k in enumerate(want):
    while pos < k:
        okay, got = cap.read()
        pos += 1
        if okay:
            frame = got
        elif frame is None:
            break
    if frame is None:
        break
    cv2.imwrite(str(out / f"{f:05d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 97])
    wrote += 1
    print(f"quadro {f + 1}/{a.frames}", flush=True)
print(f"{wrote} quadros do clipe em {out}", flush=True)
raise SystemExit(0 if wrote == a.frames else 1)
