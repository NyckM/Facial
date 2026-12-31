"""Driving an avatar with another video, tracked by GNM Prediction.

The video is fitted by Google's GNM Prediction (skin.fit_video: the same fit "De um ajuste GNM" and "Pele limpa"
use, so a video already fitted is not fitted again). The take is what changes over the clip, measured from its
calmest frame: the expression coefficients, the turn of the head and the gaze. The performer's own fit goes
along (`driver`) so the page can draw their mesh over the video and show where the tracking sits.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import gnmfit
import skin

STEPS = [("track", "GNM Prediction no vídeo: achando e seguindo o rosto (GLR, 729 pontos)", 20),
         ("calibrate", "GNM Prediction no vídeo: formato da cabeça e câmera", 35),
         ("temporal", "GNM Prediction no vídeo: expressão e pose quadro a quadro", 43),
         ("take", "Montando a tomada", 2)]


def take_from_fit(g, fit_dir: Path, duration: float = 0.0, neutral: int | None = None) -> dict:
    """A take (fps, active, frames[{e, h, g}], driver, report) from a GNM Prediction fit folder.
    duration: length of the video in seconds, to time the fitted frames when the fit did not record its rate."""
    data = dict(np.load(fit_dir / "fit.npz"))
    summary = json.loads((fit_dir / "summary.json").read_text(encoding="utf-8"))
    data["summary"] = summary
    width, height = (int(x) for x in data["studio.size"])
    fits, report = gnmfit.to_fits(g, data, height)
    F = len(fits)
    ex = np.stack([fits[f]["expression"] for f in range(F)])
    R = data["studio.head_R"].astype(np.float64); T = data["studio.head_T"].astype(np.float64)
    K = data["studio.K"].astype(np.float64)
    if summary.get("fps"):
        fps = float(summary["fps"]) / max(1, int(summary.get("stride", 1)))
    elif duration > 0:
        fps = F / duration                                               # the fitted frames are spread evenly over the video
    else:
        fps = 24.0
    # eyes: GNM's own joint rotations, as the two angles the rig's gaze takes (yaw, pitch)
    if "studio.eye_R" in data:
        rv = Rotation.from_matrix(data["studio.eye_R"].reshape(-1, 3, 3).astype(np.float64)).as_rotvec().reshape(F, 2, 3).mean(1)
        gaze = np.stack([rv[:, 1], -rv[:, 0]], 1)
    else:
        gaze = np.zeros((F, 2))
    active = np.nonzero(np.abs(ex).max(0) > 1e-9)[0]
    if neutral is None or not (0 <= int(neutral) < F):
        scales = np.asarray(g.expression_scales, np.float64)[:ex.shape[1]] if hasattr(g, "expression_scales") else 1.0
        neutral = int(np.argmin(np.linalg.norm(ex * scales, axis=1)))    # the frame with the least expression
    neutral = int(neutral)
    R0 = R[neutral]
    r4 = lambda v: [round(float(x), 4) for x in v]
    frames = []
    for t in range(F):
        aa = Rotation.from_matrix(R0.T @ R[t]).as_rotvec()               # head turn since the neutral frame, in model axes
        frames.append(dict(e=r4(ex[t, active] - ex[neutral, active]), c={}, h=r4(aa), g=r4(gaze[t] - gaze[neutral])))
    drv = dict(identity=r4(fits[0]["identity"]), focal=float(K[:, 0, 0].mean()), focal_y=float(K[:, 1, 1].mean()),
               centre=[float(K[:, 0, 2].mean()), float(K[:, 1, 2].mean())], width=width, height=height,
               neutral=neutral, neutralExpression=r4(ex[neutral, active]),
               pose=[[round(float(v), 5) for v in np.concatenate([R[t].reshape(-1), T[t]])] for t in range(F)],
               gaze=[r4(v) for v in gaze], tracker="gnm", fit=fit_dir.name)
    res = summary.get("residual_px") or {}
    return dict(fps=fps, active=active.tolist(), frames=frames, video=True, driver=drv,
                report=dict(frames=F, median_px=round(float(res.get("median", 0.0)), 2), p90_px=round(float(res.get("p90", 0.0)), 2),
                            seconds=round(float(summary.get("seconds_fit", 0.0)), 1), tracker="GNM Prediction",
                            same_pixels_as_gnm_px=report["same_pixels_as_gnm_px"], fit=fit_dir.name))


def track_video(g, video: Path, duration: float, progress=lambda *_: None, log=lambda *_: None) -> dict:
    fit_dir = skin.fit_video(video, progress, log)
    progress("take")
    return take_from_fit(g, fit_dir, duration)
