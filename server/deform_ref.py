"""NumPy reference of the runtime deformation (mirrors web/src/deform.js).

Used by the tests; the browser does the same maths per frame, with the final
blend in the vertex shader.
"""
from __future__ import annotations

import numpy as np


def vertex_affines(tris: np.ndarray, rest: np.ndarray, cur: np.ndarray) -> np.ndarray:
    """Per-vertex 3x3: area-weighted mean of incident triangle deformation gradients."""
    def frames(v):
        e1 = v[tris[:, 1]] - v[tris[:, 0]]; e2 = v[tris[:, 2]] - v[tris[:, 0]]
        n = np.cross(e1, e2)
        area2 = np.linalg.norm(n, axis=1, keepdims=True).clip(1e-18)
        return np.stack([e1, e2, n / area2], 2), area2[:, 0]         # columns e1, e2, unit normal
    D0, a0 = frames(rest)
    D1, _ = frames(cur)
    F = D1 @ np.linalg.inv(D0)
    A = np.zeros((len(rest), 3, 3)); wsum = np.zeros(len(rest))
    for k in range(3):
        np.add.at(A, tris[:, k], F * a0[:, None, None]); np.add.at(wsum, tris[:, k], a0)
    lone = wsum < 1e-18
    A[lone] = np.eye(3); wsum[lone] = 1
    return A / wsum[:, None, None]


def palette(g, sec: dict, rest: np.ndarray, cur: np.ndarray) -> np.ndarray:
    """[V + M + 1, 3, 4] affine palette: x -> A x + t."""
    A = vertex_affines(g.triangles, rest, cur)
    tv = cur - np.einsum("vab,vb->va", A, rest)
    pal = [np.concatenate([A, tv[:, :, None]], 2)]
    if "node_vertex" in sec:
        offs = sec["node_offsets"].astype(int); ni = sec["node_nbr_idx"].astype(int); nw = sec["node_nbr_w"].astype(np.float64)
        M = len(sec["node_vertex"])
        owner = np.repeat(np.arange(M), np.diff(offs))
        An = np.zeros((M, 3, 3)); c0 = np.zeros((M, 3)); c1 = np.zeros((M, 3))
        np.add.at(An, owner, A[ni] * nw[:, None, None])
        np.add.at(c0, owner, rest[ni] * nw[:, None]); np.add.at(c1, owner, cur[ni] * nw[:, None])
        tn = c1 - np.einsum("mab,mb->ma", An, c0)
        pal.append(np.concatenate([An, tn[:, :, None]], 2))
    ident = np.zeros((1, 3, 4)); ident[0, :, :3] = np.eye(3)
    pal.append(ident)
    return np.concatenate(pal)


def deform(sec: dict, pal: np.ndarray):
    idx = sec["bind_idx"].astype(int); w = sec["bind_w"].astype(np.float64)
    M = (pal[idx] * w[:, :, None, None]).sum(1)                   # [N, 3, 4]
    pos = sec["pos"].astype(np.float64)
    out = np.einsum("nab,nb->na", M[:, :, :3], pos) + M[:, :, 3]
    c = sec["cov"].astype(np.float64)
    S = np.stack([np.stack([c[:, 0], c[:, 1], c[:, 2]], 1), np.stack([c[:, 1], c[:, 3], c[:, 4]], 1),
                  np.stack([c[:, 2], c[:, 4], c[:, 5]], 1)], 1)
    F = M[:, :, :3]
    return out, F @ S @ F.transpose(0, 2, 1)
