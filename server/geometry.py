"""Small geometry helpers shared by registration and binding."""
from __future__ import annotations

import numpy as np


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """(w, x, y, z) quaternions [N,4] (any norm) -> rotation matrices [N,3,3]."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True).clip(1e-12)
    w, x, y, z = q.T
    R = np.empty((len(q), 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z); R[:, 0, 1] = 2 * (x * y - w * z); R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z); R[:, 1, 1] = 1 - 2 * (x * x + z * z); R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y); R[:, 2, 1] = 2 * (y * z + w * x); R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def fit_similarity(src: np.ndarray, dst: np.ndarray, w: np.ndarray | None = None):
    """Weighted Umeyama: s, R, t minimising sum w |s R src + t - dst|^2."""
    w = np.ones(len(src)) if w is None else np.asarray(w, float)
    w = w / w.sum()
    mu_s = (w[:, None] * src).sum(0); mu_d = (w[:, None] * dst).sum(0)
    a = src - mu_s; b = dst - mu_d
    H = (w[:, None] * b).T @ a
    U, S, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    var = (w * (a * a).sum(1)).sum()
    s = float((S * np.diag(D)).sum() / var)
    t = mu_d - s * R @ mu_s
    return s, R, t


def closest_point_on_triangles(p, a, b, c):
    """Closest points on triangles (a,b,c) to points p, all [N,3].

    Returns (points [N,3], barycentric [N,3]). Ericson, Real-Time Collision
    Detection 5.1.5, vectorised by evaluating every region and selecting.
    """
    ab = b - a; ac = c - a; ap = p - a
    d1 = (ab * ap).sum(1); d2 = (ac * ap).sum(1)
    bp = p - b; d3 = (ab * bp).sum(1); d4 = (ac * bp).sum(1)
    cp = p - c; d5 = (ab * cp).sum(1); d6 = (ac * cp).sum(1)
    vc = d1 * d4 - d3 * d2; vb = d5 * d2 - d1 * d6; va = d3 * d6 - d5 * d4
    eps = 1e-20
    bary = np.zeros((len(p), 3))
    done = np.zeros(len(p), bool)

    def put(mask, u, v, w):
        m = mask & ~done
        bary[m, 0] = np.broadcast_to(u, mask.shape)[m]
        bary[m, 1] = np.broadcast_to(v, mask.shape)[m]
        bary[m, 2] = np.broadcast_to(w, mask.shape)[m]
        done[m] = True

    put((d1 <= 0) & (d2 <= 0), 1.0, 0.0, 0.0)
    put((d3 >= 0) & (d4 <= d3), 0.0, 1.0, 0.0)
    v = d1 / (d1 - d3 + eps)
    put((vc <= 0) & (d1 >= 0) & (d3 <= 0), 1 - v, v, 0.0)
    put((d6 >= 0) & (d5 <= d6), 0.0, 0.0, 1.0)
    w_ = d2 / (d2 - d6 + eps)
    put((vb <= 0) & (d2 >= 0) & (d6 <= 0), 1 - w_, 0.0, w_)
    w2 = (d4 - d3) / ((d4 - d3) + (d5 - d6) + eps)
    put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), 0.0, 1 - w2, w2)
    denom = 1.0 / (va + vb + vc + eps)
    v3 = vb * denom; w3 = vc * denom
    put(np.ones(len(p), bool), 1 - v3 - w3, v3, w3)
    pts = bary[:, [0]] * a + bary[:, [1]] * b + bary[:, [2]] * c
    return pts, bary


def vertex_normals(v: np.ndarray, tri: np.ndarray) -> np.ndarray:
    n = np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]])
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, tri[:, k], n)
    return vn / np.linalg.norm(vn, axis=1, keepdims=True).clip(1e-12)


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrices [N,3,3] -> quaternions (w, x, y, z) [N,4]."""
    m = R
    q = np.empty((len(m), 4))
    tr = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    q[:, 0] = np.sqrt(np.maximum(1 + tr, 0)) / 2
    q[:, 1] = np.sqrt(np.maximum(1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2], 0)) / 2
    q[:, 2] = np.sqrt(np.maximum(1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2], 0)) / 2
    q[:, 3] = np.sqrt(np.maximum(1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2], 0)) / 2
    # Fix signs relative to the largest component for numerical robustness.
    k = np.argmax(q, 1)
    s = np.ones((len(m), 4))
    c0 = k == 0
    s[c0, 1] = np.sign(m[c0, 2, 1] - m[c0, 1, 2]); s[c0, 2] = np.sign(m[c0, 0, 2] - m[c0, 2, 0]); s[c0, 3] = np.sign(m[c0, 1, 0] - m[c0, 0, 1])
    c1 = k == 1
    s[c1, 0] = np.sign(m[c1, 2, 1] - m[c1, 1, 2]); s[c1, 2] = np.sign(m[c1, 1, 0] + m[c1, 0, 1]); s[c1, 3] = np.sign(m[c1, 0, 2] + m[c1, 2, 0])
    c2 = k == 2
    s[c2, 0] = np.sign(m[c2, 0, 2] - m[c2, 2, 0]); s[c2, 1] = np.sign(m[c2, 1, 0] + m[c2, 0, 1]); s[c2, 3] = np.sign(m[c2, 2, 1] + m[c2, 1, 2])
    c3 = k == 3
    s[c3, 0] = np.sign(m[c3, 1, 0] - m[c3, 0, 1]); s[c3, 1] = np.sign(m[c3, 0, 2] + m[c3, 2, 0]); s[c3, 2] = np.sign(m[c3, 2, 1] + m[c3, 1, 2])
    s[s == 0] = 1
    q *= s
    return q / np.linalg.norm(q, axis=1, keepdims=True)
