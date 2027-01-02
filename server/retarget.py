"""The animation of a GNM take on any character: a sculpt of a goat, an orc, a stylised head.

The method is the one Julian (@JulianDropsit) describes in "From Google's GNM to a Goat"; the code is Facial's own.

  1. 53 vertices of the GNM head are paired with points picked on the sculpt (LANDMARKS; the page has the picker).
  2. fit(): the neutral GNM head is laid on the sculpt by those pairs (position, rotation, one scale), its 53
     vertices are moved onto their targets with the move spread smoothly over the neighbours, and the face is then
     projected on the sculpt and relaxed along its surface. The topology and the vertex numbers stay Google's.
  3. The face of that fitted head is the skin mask (the same region the app draws over a clip).
  4. bind(): every vertex of the sculpt near the mask is tied to the closest point of the mask at rest. When the mask
     moves 3 mm there, the vertex moves 3 mm: the relief of the sculpt is kept. The tie fades to nothing at the border
     of the mask and with the distance from it, so ears, horns and the back of the head stay still.
  5. animate(): each expression of the take moves the mask's vertices; the move is turned and scaled to the
     character's proportions vertex by vertex (how the fit stretched and turned the surface there), carried to the
     sculpt through the binding, and written as shape keys with one weight per frame (write_glb).

Everything after the fit is linear in the expression, which is why a take becomes a handful of shape keys.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from geometry import closest_point_on_triangles, fit_similarity, vertex_normals

# GNM Head v4 vertex numbers, left and right of the head alternating inside each group.
GROUPS = [
    ("Sobrancelhas", [1440, 7568, 965, 7093, 1450, 7578]),
    ("Cantos internos dos olhos", [1287, 7415]),
    ("Cantos externos dos olhos", [1297, 7425]),
    ("Pálpebras de cima", [1141, 7268, 1144, 7272, 1151, 11035]),
    ("Pálpebras de baixo", [612, 6740, 604, 6732, 594, 6722]),
    ("Ponta do nariz", [12296]),
    ("Narinas", [1974, 8103, 472, 6600]),
    ("Cantos da boca", [4572, 10701]),
    ("Lábio de cima", [4606, 10734, 4605, 10733, 12276]),
    ("Lábio de baixo", [4585, 10713, 4595, 10723, 12270]),
    ("Linha entre os lábios", [4647, 10775, 4659, 10803, 12282]),
    ("Maçãs do rosto", [686, 6814]),
    ("Contorno do queixo", [711, 6839, 3899, 10027, 3857, 9985]),
    ("Queixo", [12258]),
]
LANDMARKS = [v for _, ids in GROUPS for v in ids]


# ---- reading a sculpt --------------------------------------------------------------------------------
def read_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices [n, 3] and triangles [m, 3] of an .obj, a binary .stl or a .glb (all its meshes, in world position)."""
    kind = path.suffix.lower()
    if kind == ".obj":
        V, F = _read_obj(path)
    elif kind == ".stl":
        V, F = _read_stl(path)
    elif kind == ".glb":
        V, F = _read_glb(path)
    else:
        raise ValueError("formato não aceito: use .obj, .glb ou .stl")
    if len(V) < 4 or len(F) < 4:
        raise ValueError("o arquivo não tem uma malha de triângulos")
    good = np.isfinite(V).all(1)
    if not good.all():
        raise ValueError("a malha tem vértices sem posição")
    return np.ascontiguousarray(V, np.float64), np.ascontiguousarray(F, np.int32)


def _read_obj(path: Path):
    verts, faces = [], []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("f "):
                idx = [int(tok.split("/")[0]) for tok in line.split()[1:]]
                idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
                for k in range(1, len(idx) - 1):
                    faces.append((idx[0], idx[k], idx[k + 1]))
    return np.array(verts, np.float64).reshape(-1, 3), np.array(faces, np.int64).reshape(-1, 3)


def _read_stl(path: Path):
    raw = path.read_bytes()
    count = struct.unpack_from("<I", raw, 80)[0] if len(raw) >= 84 else 0
    if len(raw) != 84 + 50 * count:
        raise ValueError("só o .stl binário é aceito: exporte de novo como binário, ou como .obj")
    tri = np.frombuffer(raw, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count, 84)["v"].reshape(-1, 3)
    V, inverse = np.unique(tri, axis=0, return_inverse=True)            # an .stl repeats every vertex: weld them
    return V.astype(np.float64), inverse.reshape(-1, 3)


def _read_glb(path: Path):
    raw = path.read_bytes()
    if raw[:4] != b"glTF":
        raise ValueError("o arquivo não é um .glb")
    n = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20:20 + n])
    blob = raw[20 + n + 8:]
    ctype = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}

    def read(i):
        a = doc["accessors"][i]
        view = doc["bufferViews"][a["bufferView"]]
        dt, w = np.dtype(ctype[a["componentType"]]), width[a["type"]]
        start, stride = view.get("byteOffset", 0) + a.get("byteOffset", 0), view.get("byteStride") or dt.itemsize * w
        if stride == dt.itemsize * w:
            return np.frombuffer(blob, dt, a["count"] * w, start).reshape(a["count"], w)
        rows = np.lib.stride_tricks.as_strided(np.frombuffer(blob, np.uint8, offset=start), (a["count"], dt.itemsize * w), (stride, 1))
        return np.ascontiguousarray(rows).view(dt).reshape(a["count"], w)

    def local(node):
        if "matrix" in node:
            return np.array(node["matrix"], float).reshape(4, 4).T
        M = np.eye(4)
        x, y, z, w = node.get("rotation", (0, 0, 0, 1))
        M[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                              [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                              [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * np.array(node.get("scale", (1, 1, 1)))
        M[:3, 3] = node.get("translation", (0, 0, 0))
        return M

    Vs, Fs, base = [], [], 0

    def walk(i, parent):
        nonlocal base
        node = doc["nodes"][i]
        M = parent @ local(node)
        if "mesh" in node:
            for prim in doc["meshes"][node["mesh"]]["primitives"]:
                if prim.get("mode", 4) != 4 or "POSITION" not in prim["attributes"]:
                    continue
                P = read(prim["attributes"]["POSITION"]).astype(np.float64)
                idx = read(prim["indices"]).reshape(-1) if "indices" in prim else np.arange(len(P))
                Vs.append(P @ M[:3, :3].T + M[:3, 3]); Fs.append(idx.reshape(-1, 3).astype(np.int64) + base)
                base += len(P)
        for c in node.get("children", []):
            walk(c, M)

    scene = doc.get("scenes", [{}])[doc.get("scene", 0)]
    for root in scene.get("nodes", range(len(doc.get("nodes", [])))):
        walk(root, np.eye(4))
    if not Vs:
        raise ValueError("o .glb não tem malha")
    V, F = np.concatenate(Vs), np.concatenate(Fs)
    V, inverse = np.unique(V, axis=0, return_inverse=True)              # seams split vertices: weld them
    F = inverse.reshape(-1)[F]
    return V, F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]


# ---- closest points on a surface ---------------------------------------------------------------------
class Surface:
    """A triangle mesh that answers "which point of you is closest to p"."""

    def __init__(self, V: np.ndarray, F: np.ndarray, per_vertex: int = 10):
        self.V, self.F = V, F
        order = np.argsort(F.reshape(-1), kind="stable")
        vert, face = F.reshape(-1)[order], np.repeat(np.arange(len(F)), 3)[order]
        rank = np.arange(len(vert)) - np.searchsorted(vert, vert)
        self.around = np.full((len(V), per_vertex), -1, np.int64)       # some triangles of each vertex
        keep = rank < per_vertex
        self.around[vert[keep], rank[keep]] = face[keep]
        self.centres = V[F].mean(1)
        self.tree = cKDTree(np.concatenate([V, self.centres]))
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        self.normals = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-20)

    def closest(self, P: np.ndarray, k: int = 6, chunk: int = 20000):
        """For each point: the closest point of the surface, its triangle, and its weights in that triangle."""
        Q, T, B = np.empty_like(P), np.empty(len(P), np.int64), np.empty_like(P)
        nv = len(self.V)
        for s in range(0, len(P), chunk):
            p = P[s:s + chunk]
            near = self.tree.query(p, k)[1]
            cand = np.where(near[..., None] < nv, self.around[np.minimum(near, nv - 1)], -1)
            cand[..., 0] = np.where(near >= nv, near - nv, cand[..., 0])
            cand = cand.reshape(len(p), -1)
            valid = cand >= 0
            tri = self.F[np.maximum(cand, 0)]
            pp = np.repeat(p[:, None], cand.shape[1], 1)
            q, bary = closest_point_on_triangles(pp.reshape(-1, 3), *(self.V[tri[..., c]].reshape(-1, 3) for c in range(3)))
            d = np.where(valid.reshape(-1), ((q - pp.reshape(-1, 3)) ** 2).sum(1), np.inf).reshape(cand.shape)
            best = d.argmin(1)
            row = np.arange(len(p))
            Q[s:s + chunk] = q.reshape(*cand.shape, 3)[row, best]
            B[s:s + chunk] = bary.reshape(*cand.shape, 3)[row, best]
            T[s:s + chunk] = cand[row, best]
        return Q, T, B


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _warp(centres: np.ndarray, moves: np.ndarray, points: np.ndarray) -> np.ndarray:
    """The smooth field that moves each centre by its move (biharmonic spline with an affine part), read at points."""
    n = len(centres)
    A = np.zeros((n + 4, n + 4))
    A[:n, :n] = np.linalg.norm(centres[:, None] - centres[None], axis=2)
    A[:n, n] = 1; A[:n, n + 1:] = centres
    A[n:, :n] = A[:n, n:].T
    rhs = np.zeros((n + 4, 3)); rhs[:n] = moves
    w = np.linalg.solve(A + 1e-9 * np.eye(n + 4), rhs)
    out = np.empty_like(points)
    for s in range(0, len(points), 4000):
        p = points[s:s + 4000]
        out[s:s + 4000] = np.linalg.norm(p[:, None] - centres[None], axis=2) @ w[:n] + w[n] + p @ w[n + 1:]
    return out


# ---- the skin mask ------------------------------------------------------------------------------------
def skin_mask(g) -> dict:
    """The face of the GNM head: its vertices (GNM numbers), its triangles (numbered inside the mask), its edges,
    and how much each vertex carries an expression (1 on the face, fading to 0 at the outer border)."""
    keep = (g.component_id == 0) & (g.region_id != 255)
    tris = g.triangles[keep[g.triangles].all(1)]
    verts = np.unique(tris)
    local = np.full(g.V, -1, np.int64); local[verts] = np.arange(len(verts))
    F = local[tris]
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    edges, count = np.unique(e, axis=0, return_counts=True)
    T = g.template[verts]
    length = np.linalg.norm(T[edges[:, 0]] - T[edges[:, 1]], axis=1)
    n = len(verts)
    graph = coo_matrix((length, (edges[:, 0], edges[:, 1])), (n, n)).tocsr()
    border = edges[count == 1]                                          # the outer border and the holes: eyes, mouth, nostrils
    loops = connected_components(coo_matrix((np.ones(len(border)), (border[:, 0], border[:, 1])), (n, n)), directed=False)[1]
    size = np.bincount(loops[border[:, 0]], np.linalg.norm(T[border[:, 0]] - T[border[:, 1]], axis=1), n)
    outer = np.unique(border[loops[border[:, 0]] == size.argmax()])
    far = dijkstra(graph, directed=False, indices=outer, min_only=True)
    on_border = np.zeros(n, bool); on_border[np.unique(border)] = True
    return dict(verts=verts, F=F, edges=edges, weight=_smooth(far / 0.02), border=on_border, outer=outer)


def fit(g, V: np.ndarray, F: np.ndarray, targets: dict[int, np.ndarray], rounds: int = 6) -> dict:
    """Lays the neutral GNM head on the sculpt. Returns the fitted positions of all GNM vertices ("X"), the mask,
    the size of the face in the sculpt's units and how far each landmark and mask vertex ended from the sculpt."""
    ids = np.array(sorted(targets), np.int64)
    if len(ids) < 12:
        raise ValueError("marque pelo menos 12 dos 53 pontos antes de ajustar")
    dst = np.array([targets[int(i)] for i in ids], np.float64)
    s, R, t = fit_similarity(g.template[ids], dst)
    X = s * g.template @ R.T + t
    X += _warp(X[ids], dst - X[ids], X)
    mask = skin_mask(g)
    mv = mask["verts"]
    size = float(np.linalg.norm(dst.max(0) - dst.min(0)))
    surface = Surface(V, F)
    pin = np.isin(mv, ids)
    n = len(mv)
    A = coo_matrix((np.ones(len(mask["edges"]) * 2), (np.r_[mask["edges"][:, 0], mask["edges"][:, 1]], np.r_[mask["edges"][:, 1], mask["edges"][:, 0]])), (n, n)).tocsr()
    degree = np.asarray(A.sum(1)).reshape(-1, 1)
    free = ~(pin | mask["border"])
    flip = None
    for it in range(rounds + 1):
        normal = vertex_normals(X, g.triangles)[mv]
        q, tri, _ = surface.closest(X[mv])
        agree = (normal * surface.normals[tri]).sum(1)
        if flip is None:
            flip = -1.0 if np.median(agree) < 0 else 1.0                # a sculpt whose faces point inwards
        ok = (agree * flip > 0.1) & (np.linalg.norm(q - X[mv], axis=1) < 0.15 * size)
        P = X[mv]
        P[ok] = q[ok]
        if it < rounds:                                                 # slide along the surface: even rows, no folds
            move = A @ P / degree - P
            move -= (move * normal).sum(1, keepdims=True) * normal
            P[free] += 0.6 * move[free]
        X[mv] = P
        X[ids] = dst
    q, _, _ = surface.closest(X[mv])
    off = np.linalg.norm(q - X[mv], axis=1)
    return dict(X=X, mask=mask, size=size, scale=s, rotation=R, translation=t, ids=ids,
                stats=dict(landmarks=int(len(ids)), maskVertices=int(n), onSurface=float((off < 0.004 * size).mean()),
                           medianOff=float(np.median(off) / size), worstOff=float(off.max() / size)))


def bind(fitted: dict, V: np.ndarray, near: float = 0.03, far: float = 0.10) -> dict:
    """Ties the sculpt's vertices to the mask at rest: for each one that moves, its triangle of the mask (three mask
    vertices), its weights there, and how much of the move it takes (1 on the face, 0 from `far` face-sizes away)."""
    mask = fitted["mask"]
    M = fitted["X"][mask["verts"]]
    q, tri, bary = Surface(M, mask["F"]).closest(V)
    d = np.linalg.norm(q - V, axis=1) / fitted["size"]
    corners = mask["F"][tri]
    w = (bary * mask["weight"][corners]).sum(1) * (1 - _smooth((d - near) / (far - near)))
    keep = np.nonzero(w > 1e-3)[0]
    return dict(vertex=keep.astype(np.uint32), corners=corners[keep], bary=bary[keep], weight=w[keep])


def local_frames(g, fitted: dict, rigid: bool = False) -> np.ndarray:
    """[mask vertices, 3, 3]: how the fit turned, scaled and stretched the surface at each vertex of the mask, from its
    edges and its normal (rigid: turn and one scale only). A move of the GNM head times this is the same move on the
    character: a smile gets wider on a wider mouth, and follows a muzzle forward."""
    mask = fitted["mask"]
    mv, e = mask["verts"], mask["edges"]
    T, X = g.template[mv], fitted["X"][mv]
    nt, nx = vertex_normals(g.template, g.triangles)[mv], vertex_normals(fitted["X"], g.triangles)[mv]
    a = np.concatenate([T[e[:, 1]] - T[e[:, 0]], T[e[:, 0]] - T[e[:, 1]]])
    b = np.concatenate([X[e[:, 1]] - X[e[:, 0]], X[e[:, 0]] - X[e[:, 1]]])
    who = np.concatenate([e[:, 0], e[:, 1]])
    n = len(mv)
    la = np.sqrt(np.bincount(who, (a * a).sum(1), n) / np.bincount(who, minlength=n))
    lb = np.sqrt(np.bincount(who, (b * b).sum(1), n) / np.bincount(who, minlength=n))
    BA, AA = np.zeros((n, 3, 3)), np.zeros((n, 3, 3))
    np.add.at(BA, who, b[:, :, None] * a[:, None, :]); np.add.at(AA, who, a[:, :, None] * a[:, None, :])
    BA += (nx * lb[:, None])[:, :, None] * (nt * la[:, None])[:, None, :] * 2
    AA += (nt * la[:, None])[:, :, None] * (nt * la[:, None])[:, None, :] * 2
    J = BA @ np.linalg.inv(AA + 1e-12 * np.eye(3) * (la ** 2)[:, None, None])
    U, S, Vt = np.linalg.svd(J)
    sign = np.sign(np.linalg.det(U @ Vt))
    U[:, :, 2] *= sign[:, None]
    mean = S.mean(1, keepdims=True)
    if rigid:
        S = np.repeat(mean, 3, 1)
    else:                                                               # keep the stretch of a muzzle or a wide mouth, within reason
        S = np.clip(S, mean / 2.5, mean * 2.5)
    return (U * S[:, None, :]) @ Vt


def animate(g, fitted: dict, binding: dict, active, frames: np.ndarray, rest: int | None = None, most: int = 40) -> dict:
    """A take (frames [F, K]: the values of the expressions `active`) as shape keys of the sculpt.
    Returns keys [r, bound vertices, 3] and weights [F, r] in 0..1; the first key stays at 1 when the take never
    passes through the neutral face (it holds what all frames share)."""
    E = np.asarray(frames, np.float64)
    if rest is not None:
        E = E - E[int(np.clip(rest, 0, len(E) - 1))]
    U, S, Vt = np.linalg.svd(E, full_matrices=False)
    r = int(max(1, min(most, (S > 1e-4 * max(S[0], 1e-12)).sum())))
    coef, Vt = U[:, :r] * S[:r], Vt[:r].copy()
    turn = np.where(np.abs(coef.min(0)) > np.abs(coef.max(0)), -1.0, 1.0)      # each key grows with its own weight
    coef, Vt = coef * turn, Vt * turn[:, None]
    mv = fitted["mask"]["verts"]
    basis = np.tensordot(Vt[:r], g.expression_basis(np.asarray(active, np.int64), verts=mv), 1)      # [r, mask, 3], GNM's frame
    basis = np.einsum("nij,rnj->rni", local_frames(g, fitted), basis)                                   # the character's frame
    keys = (binding["bary"][None, :, :, None] * basis[:, binding["corners"]]).sum(2) * binding["weight"][None, :, None]
    low, high = coef.min(0), coef.max(0)
    span = np.where(high - low > 1e-9, high - low, 1.0)
    weights = (coef - low) / span
    offset = np.tensordot(low, keys, 1)
    keys = keys * span[:, None, None]
    names = [f"facial_{k + 1:02d}" for k in range(r)]
    if np.abs(offset).max() > 1e-7 * fitted["size"]:
        keys = np.concatenate([offset[None], keys]); weights = np.concatenate([np.ones((len(E), 1)), weights], 1); names = ["facial_base"] + names
    return dict(keys=keys, weights=weights, names=names)


def write_glb(V: np.ndarray, F: np.ndarray, binding: dict, anim: dict, fps: float, path: Path, name: str = "personagem") -> dict:
    """The sculpt with its shape keys and one weight per frame, as a .glb Blender opens with the animation playing."""
    chunks, views, accessors = [], [], []

    def add(arr, ctype, kind=None, target=None, minmax=False, view_only=False):
        raw = np.ascontiguousarray(arr).tobytes()
        start = sum(len(c) for c in chunks)
        chunks.append(raw + b"\0" * (-len(raw) % 4))
        views.append(dict(buffer=0, byteOffset=start, byteLength=len(raw), **({"target": target} if target else {})))
        if view_only:
            return len(views) - 1
        acc = dict(bufferView=len(views) - 1, componentType=ctype, count=len(arr), type=kind)
        if minmax:
            acc.update(min=np.asarray(arr).min(0).tolist(), max=np.asarray(arr).max(0).tolist())
        accessors.append(acc)
        return len(accessors) - 1

    pos = add(V.astype(np.float32), 5126, "VEC3", 34962, minmax=True)
    nrm = add(vertex_normals(V, F).astype(np.float32), 5126, "VEC3", 34962)
    idx = add(F.astype(np.uint32).reshape(-1), 5125, "SCALAR", 34963)
    which = add(binding["vertex"].astype(np.uint32), 5125, view_only=True)
    targets = []
    for key in anim["keys"]:                                             # only the vertices that move are stored
        values = add(key.astype(np.float32), 5126, view_only=True)
        lo, hi = np.minimum(key.min(0), 0).astype(np.float32), np.maximum(key.max(0), 0).astype(np.float32)
        accessors.append(dict(componentType=5126, count=len(V), type="VEC3", min=lo.tolist(), max=hi.tolist(),
                              sparse=dict(count=len(binding["vertex"]), indices=dict(bufferView=which, componentType=5125), values=dict(bufferView=values))))
        targets.append(dict(POSITION=len(accessors) - 1))
    W = anim["weights"].astype(np.float32)
    times = add((np.arange(len(W)) / float(fps)).astype(np.float32), 5126, "SCALAR", minmax=True)
    accessors[times]["min"], accessors[times]["max"] = [0.0], [float((len(W) - 1) / fps)]
    out = add(W.reshape(-1), 5126, "SCALAR")
    doc = dict(asset=dict(version="2.0", generator="Facial by @bruxosdovfx"), scene=0, scenes=[dict(nodes=[0])],
               nodes=[dict(name=name, mesh=0)],
               meshes=[dict(name=name, primitives=[dict(attributes=dict(POSITION=pos, NORMAL=nrm), indices=idx, targets=targets)],
                            weights=W[0].tolist(), extras=dict(targetNames=anim["names"]))],
               animations=[dict(name="Facial", samplers=[dict(input=times, output=out, interpolation="LINEAR")],
                                channels=[dict(sampler=0, target=dict(node=0, path="weights"))])],
               buffers=[dict(byteLength=sum(len(c) for c in chunks))], bufferViews=views, accessors=accessors)
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    blob = b"".join(chunks)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(text) + 8 + len(blob)))
        f.write(struct.pack("<I4s", len(text), b"JSON")); f.write(text)
        f.write(struct.pack("<I4s", len(blob), b"BIN\0")); f.write(blob)
    return dict(path=str(path), megabytes=round(path.stat().st_size / 1e6, 1), keys=len(anim["names"]), frames=int(len(W)),
                moving=int(len(binding["vertex"])), vertices=int(len(V)))
