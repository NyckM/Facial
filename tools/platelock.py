"""Locks a tracked mesh to the picture it was tracked on.

A face tracker fits every frame a little differently: seen over the clip, the mesh trembles a pixel or two
against the skin from one frame to the next, more around the jaw and mouth. Whatever is painted on the mesh,
or parented to it, trembles with it.

The clip itself says how the skin really moved: the optical flow between two consecutive frames. For every
vertex seen by the camera, the step the mesh took minus the step the image took is the tracker's error for
that frame pair. Summed over time it is how far the mesh has run ahead of the image; its slow part is kept
(the mesh does not drift, a flow summed over many frames does) and its fast part, the tremble, is removed:

    Q[f] = P[f] - (E[f] - lowpass_time(E)[f]),   E[f] = sum over k <= f of (mesh step k - image step k)

Vertices the camera does not see take what their neighbours on the image did. Where something passes in front
of the face (a hand, a blade) the flow there is someone else's motion: the forward and backward flows disagree
and those samples are left out.

Used by tools/refine_track.py (the Studio's tracking) and tools/relight_composite.py (clean skin on a shot).
Needs OpenCV; no GPU.
"""
from __future__ import annotations

import cv2
import numpy as np


def blur(img, sigma):
    k = int(sigma * 3) * 2 + 1
    return cv2.GaussianBlur(img, (k, k), sigma)


def sample(field, pts):
    """field[H, W, C] at float pixel positions pts[N, 2] (x, y)."""
    n, wide = len(pts), 4096
    pad = (-n) % wide
    mx = np.concatenate([pts[:, 0], np.zeros(pad)]).astype(np.float32).reshape(-1, wide)
    my = np.concatenate([pts[:, 1], np.zeros(pad)]).astype(np.float32).reshape(-1, wide)
    out = cv2.remap(field, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(mx.size, -1)[:n]


def gauss_time(arr, sigma):
    """Gaussian along the first axis (time), ends held."""
    if sigma <= 0 or len(arr) < 2:
        return arr.astype(np.float32)
    r = int(np.ceil(sigma * 3))
    w = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2); w /= w.sum()
    n = len(arr)
    out = np.zeros(arr.shape, np.float32)
    for k, wk in zip(range(-r, r + 1), w):
        out += wk * arr[np.clip(np.arange(n) + k, 0, n - 1)]
    return out


def smooth_field(pts, vec, W, H, sigma, step=8):
    """Scattered 2D vectors as a smooth field over the image (on a grid of `step` pixels)."""
    h, w = H // step + 2, W // step + 2
    gx = np.clip((pts[:, 0] / step).astype(int), 0, w - 1); gy = np.clip((pts[:, 1] / step).astype(int), 0, h - 1)
    num = np.zeros((h, w, 2), np.float32); den = np.zeros((h, w), np.float32)
    np.add.at(num, (gy, gx), vec.astype(np.float32)); np.add.at(den, (gy, gx), 1.0)
    out = np.zeros((h, w, 2), np.float32); filled = np.zeros((h, w), bool)
    for s in (sigma / step, 3 * sigma / step, 10 * sigma / step):       # nearer evidence first, then further out
        d = blur(den, max(s, 0.8)); n2 = blur(num, max(s, 0.8))
        ok = (d > 1e-3) & ~filled
        out[ok] = n2[ok] / d[ok][:, None]; filled |= ok
    return out, step


def _gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame


def lock(PX, VIS, plate_at, fps, reach=0.012, hold=0.35, most=8.0, log=print, tick=lambda: None):
    """PX [n, V, 2]: where the tracker put every vertex on the plate, in the plate's pixels.
    VIS [n, V] bool: vertices on skin that faces the camera and is inside the frame.
    plate_at(f): the plate's frame for mesh frame f (BGR or grey), asked for in order.
    hold: seconds; motion slower than this stays the tracker's, faster comes from the image.
    Returns Q [n, V, 2] float32, and how much the mesh trembled (median px per frame, as tracked)."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    n, V = PX.shape[:2]
    E = np.zeros((n, V, 2), np.float32)
    prev, moved = None, []
    for f in range(n):
        gray = _gray(plate_at(f))
        H, W = gray.shape[:2]
        if prev is not None:
            E[f] = E[f - 1]
            use = VIS[f - 1] & VIS[f]
            if use.sum() > 50:
                px0, px = PX[f - 1], PX[f]
                fwd = dis.calc(prev, gray, None); bwd = dis.calc(gray, prev, None)
                p0 = px0[use].astype(np.float32)
                fl = sample(fwd, p0); back = sample(bwd, p0 + fl)
                d = (px[use] - p0) - fl                                  # the mesh's step minus the image's step
                good = (np.linalg.norm(fl + back, axis=1) < 1.0) & (np.linalg.norm(d, axis=1) < 12.0)
                if good.sum() > 50:
                    size = np.sqrt(np.ptp(p0[:, 0]) * np.ptp(p0[:, 1]) + 1.0)
                    field, step = smooth_field(p0[good], d[good], W, H, reach * size)
                    step_d = sample(field, px0.astype(np.float32) / step)   # vertices not seen: what their neighbours did
                    step_d[np.nonzero(use)[0][good]] = d[good]           # each vertex seen: its own, the tracker's noise is not smooth
                    E[f] += step_d
                    moved.append(float(np.median(np.linalg.norm(d[good], axis=1))))
        prev = gray
        tick()
    tremble = E - gauss_time(E, hold * fps)
    far = np.linalg.norm(tremble, axis=2, keepdims=True)                 # a correction of many pixels is a flow gone wrong
    tremble *= np.minimum(1.0, most / np.maximum(far, 1e-6))
    return (PX - tremble).astype(np.float32), (float(np.mean(moved)) if moved else 0.0)


def tremble(sets, VIS, plate_at, tick=lambda: None):
    """How far the mesh steps away from the image's own motion, median px per frame, for each [n, V, 2] in `sets`.
    Measured with a different flow than lock() uses, so a lock is not judged by the flow it was made with."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    n = len(VIS)
    prev, rows = None, [[] for _ in sets]
    for f in range(n):
        gray = _gray(plate_at(f))
        if prev is not None:
            use = VIS[f - 1] & VIS[f]
            if use.sum() > 50:
                fl = dis.calc(prev, gray, None)
                for row, P in zip(rows, sets):
                    p0 = P[f - 1][use].astype(np.float32)
                    row.append(float(np.median(np.linalg.norm((P[f][use] - p0) - sample(fl, p0), axis=1))))
        prev = gray
        tick()
    return [float(np.mean(r)) if r else 0.0 for r in rows]
