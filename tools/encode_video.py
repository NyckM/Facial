"""Numbered PNG or JPEG frames -> one .mp4.   python tools/encode_video.py frames_dir out.mp4 fps
Runs in GNM Prediction's environment, which has OpenCV; the Studio's own Python has no video encoder."""
import sys
from pathlib import Path

import cv2

frames = sorted(p for p in Path(sys.argv[1]).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
out, fps = sys.argv[2], float(sys.argv[3])
first = cv2.imread(str(frames[0]))
h, w = first.shape[:2]
writer = None
for codec in ("avc1", "mp4v"):                       # H.264 when this OpenCV build has it, MPEG-4 otherwise
    wtr = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*codec), fps, (w, h))
    if wtr.isOpened():
        writer = wtr
        break
if writer is None:
    sys.exit("nenhum codec de video disponivel")
for p in frames:
    writer.write(cv2.imread(str(p)))
writer.release()
print(f"{len(frames)} quadros, {w}x{h}, {fps} fps, {codec}")
