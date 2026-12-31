"""How one frame sees the avatar's canonical (bind-pose) head.

Everything that puts pixels on the mesh works in "image axes": for a point p of the mesh,

    q = lens.to_image(p)      q_x * H = pixel x,   -q_y * H = pixel y,   q_z = depth, larger is nearer

and `lens.from_image(q)` goes back. Two cameras give those:

  * orthographic (the old landmark fit):   q = (p - t) R / s
  * perspective (GNM Prediction's fit):    X = Rm p + T  in the camera's axes (x right, y down, z ahead),
        pixel = (fx X_x / X_z + cx,  fy X_y / X_z + cy),   q_z = (Z0 - X_z) / s
    with Z0 the depth of the middle of the head and s = H Z0 / fx, so q_z is measured with the same
    yardstick as q_x and q_y at the head, and both cameras agree there.

`s` (metres per image-normalised unit at the head), `R` (columns: camera right, up, towards the viewer, in
mesh axes) and `t` are kept for the code that only needs "roughly which way is the camera, how big is a
pixel"; for the perspective camera they describe its weak-perspective stand-in at the head.
"""
from __future__ import annotations

import numpy as np


class Lens:
    def __init__(self, fit: dict, height: int):
        self.h = float(height)
        self.s = float(fit["cam_scale"])
        self.R = np.asarray(fit["cam_rotation"], float)
        self.t = np.asarray(fit["cam_translation"], float)
        self.persp = fit.get("persp")
        if self.persp is not None:
            p = self.persp
            self.Rm, self.T = np.asarray(p["R"], float), np.asarray(p["T"], float)
            self.fx, self.fy, self.cx, self.cy = (float(p[k]) for k in ("fx", "fy", "cx", "cy"))
            self.z0 = float(p["z0"])

    @property
    def pixel(self) -> float:
        """Metres per pixel at the head."""
        return self.s / self.h

    def to_image(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, float)
        if self.persp is None:
            return (p - self.t) @ self.R / self.s
        X = p @ self.Rm.T + self.T
        z = np.maximum(X[..., 2], 1e-6)
        return np.stack([(self.fx * X[..., 0] / z + self.cx) / self.h,
                         -(self.fy * X[..., 1] / z + self.cy) / self.h,
                         (self.z0 - X[..., 2]) / self.s], -1)

    def from_image(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, float)
        if self.persp is None:
            return self.s * q @ self.R.T + self.t
        z = self.z0 - q[..., 2] * self.s
        X = np.stack([(q[..., 0] * self.h - self.cx) * z / self.fx, (-q[..., 1] * self.h - self.cy) * z / self.fy, z], -1)
        return (X - self.T) @ self.Rm

    def pixels(self, p: np.ndarray):
        """(pixel xy [n,2], depth [n]) of mesh points."""
        q = self.to_image(p)
        return np.stack([q[..., 0] * self.h, -q[..., 1] * self.h], -1), q[..., 2]


def weak_perspective(Rm: np.ndarray, T: np.ndarray, fx: float, fy: float, cx: float, cy: float, centre: np.ndarray, height: int) -> dict:
    """The orthographic camera that agrees with a perspective one at `centre` (a point of the mesh).
    Returns the fit entries cam_scale, cam_rotation, cam_translation and persp."""
    Rm, T = np.asarray(Rm, float), np.asarray(T, float)
    z0 = float(Rm[2] @ centre + T[2])
    s = height * z0 / fx
    R = np.stack([Rm[0], -Rm[1], -Rm[2]], 1)
    t = Rm.T @ np.array([-(T[0] + cx * z0 / fx), -(T[1] + cy * z0 / fy), float(Rm[2] @ centre)])
    return dict(cam_scale=s, cam_rotation=R, cam_translation=t,
                persp=dict(R=Rm, T=T, fx=float(fx), fy=float(fy), cx=float(cx), cy=float(cy), z0=z0))
