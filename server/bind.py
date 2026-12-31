"""Bind a Gaussian splat to the GNM head mesh and write the avatar package.

Every Gaussian is skinned to up to four *control points*:

  * near the surface: the three vertices of the closest triangle, weighted by
    the barycentric coordinates of the closest point. Each vertex carries an
    affine transform averaged from the deformation gradients of its triangles,
    so both the Gaussian's centre and its covariance follow the skin, stretch
    included.
  * away from the surface (hair, beard, clothes): nodes of a sparse deformation
    graph on the skin, whose transforms are the geodesic neighbourhood average
    of the vertex transforms. Hair follows the scalp without picking up every
    wrinkle underneath it.

The front-end turns the control table into a matrix palette each frame and
does the blend in the vertex shader. Regions the photo never saw (teeth,
tongue, the inside of the mouth, the hidden part of the eyeballs) are filled
with procedural Gaussians bound to GNM's own anatomy and flagged as synthetic.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from container import write_container
from geometry import closest_point_on_triangles, quat_to_mat, vertex_normals
from gnmw import GNMHead
from splat_io import SH_C0

FLAG_SYNTHETIC = 1
FLAG_FAR = 2
FLAG_EYE = 4
FLAG_MOUTH = 8        # bound to teeth, gums, tongue or the lining of the mouth: the viewer draws those as mesh

NEAR_START = 0.004      # metres from the surface where node binding starts to mix in
NEAR_END = 0.012        # ... and where it has fully taken over
NUM_NODES = 1536
NODE_RADIUS = 0.016
NODE_SIGMA = 0.008

# sRGB colours for the procedural interior.
COL_TEETH = (0.80, 0.76, 0.66)
COL_GUMS = (0.60, 0.29, 0.30)
COL_TONGUE = (0.66, 0.34, 0.35)
COL_CAVITY = (0.20, 0.06, 0.06)
COL_SCLERA = (0.80, 0.78, 0.75)
COL_IRIS = (0.30, 0.24, 0.19)
COL_PUPIL = (0.04, 0.03, 0.03)


def farthest_point_sampling(points: np.ndarray, count: int, start: int = 0) -> np.ndarray:
    count = min(count, len(points))
    chosen = np.empty(count, int)
    dist = np.full(len(points), np.inf)
    cur = start
    for i in range(count):
        chosen[i] = cur
        dist = np.minimum(dist, ((points - points[cur]) ** 2).sum(1))
        cur = int(np.argmax(dist))
    return chosen


def build_node_graph(g: GNMHead, rest: np.ndarray, num_nodes: int = NUM_NODES):
    """Deformation-graph nodes on the skin.

    Returns node_vertex [M], CSR neighbourhood (offsets, vertex ids, weights)
    used to average vertex transforms into node transforms, and per-skin-vertex
    tables of the 4 geodesically nearest nodes.
    """
    skin = np.nonzero(g.component_id == 0)[0]
    local = np.full(g.V, -1); local[skin] = np.arange(len(skin))
    tris = g.triangles[g.tri_component == 0]
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    length = np.linalg.norm(rest[e[:, 0]] - rest[e[:, 1]], axis=1)
    n = len(skin)
    graph = coo_matrix((np.concatenate([length, length]),
                        (np.concatenate([local[e[:, 0]], local[e[:, 1]]]),
                         np.concatenate([local[e[:, 1]], local[e[:, 0]]]))), shape=(n, n)).tocsr()
    nodes_local = farthest_point_sampling(rest[skin], num_nodes)
    M = len(nodes_local)
    best_d = np.full((n, 4), np.inf); best_n = np.zeros((n, 4), int)
    offs, nbr_idx, nbr_w = [0], [], []
    limit = 0.06
    for a in range(0, M, 128):
        d = dijkstra(graph, directed=False, indices=nodes_local[a:a + 128], limit=limit)   # [m, n]
        for j in range(d.shape[0]):
            row = d[j]
            near = np.nonzero(row < NODE_RADIUS)[0]
            wgt = np.exp(-0.5 * (row[near] / NODE_SIGMA) ** 2)
            nbr_idx.append(skin[near]); nbr_w.append(wgt / wgt.sum()); offs.append(offs[-1] + len(near))
        cat_d = np.concatenate([best_d, d.T], 1)
        cat_n = np.concatenate([best_n, np.broadcast_to(np.arange(a, a + d.shape[0]), d.T.shape)], 1)
        order = np.argsort(cat_d, 1)[:, :4]
        best_d = np.take_along_axis(cat_d, order, 1); best_n = np.take_along_axis(cat_n, order, 1)
    # Vertices farther than `limit` from every node cannot happen with this many nodes, but stay safe.
    lost = ~np.isfinite(best_d[:, 0])
    if lost.any():
        tree = cKDTree(rest[skin][nodes_local])
        dd, ii = tree.query(rest[skin][lost], k=4)
        best_d[lost] = dd; best_n[lost] = ii
    vnode = np.zeros((g.V, 4), int); vnode_d = np.full((g.V, 4), np.inf)
    vnode[skin] = best_n; vnode_d[skin] = best_d
    return dict(node_vertex=skin[nodes_local], offsets=np.array(offs), nbr_idx=np.concatenate(nbr_idx),
                nbr_w=np.concatenate(nbr_w), vnode=vnode, vnode_d=vnode_d)


def _surface_samples(rest, tris):
    a, b, c = rest[tris[:, 0]], rest[tris[:, 1]], rest[tris[:, 2]]
    cen = (a + b + c) / 3
    pts = np.concatenate([cen, 0.6 * a + 0.2 * b + 0.2 * c, 0.2 * a + 0.6 * b + 0.2 * c, 0.2 * a + 0.2 * b + 0.6 * c])
    return pts, np.tile(np.arange(len(tris)), 4)


def closest_surface(points, rest, tris, penalty=None, k=8, chunk=60000):
    """Closest point on a triangle soup. Returns tri index, barycentric, distance."""
    samples, owner = _surface_samples(rest, tris)
    tree = cKDTree(samples)
    N = len(points)
    out_t = np.zeros(N, int); out_b = np.zeros((N, 3)); out_d = np.zeros(N)
    for s in range(0, N, chunk):
        p = points[s:s + chunk]
        _, nn = tree.query(p, k=k)
        cand = owner[nn]                                   # [n, k]
        n = len(p)
        pp = np.repeat(p, k, 0); tt = cand.reshape(-1)
        q, bary = closest_point_on_triangles(pp, rest[tris[tt, 0]], rest[tris[tt, 1]], rest[tris[tt, 2]])
        d = np.linalg.norm(q - pp, axis=1).reshape(n, k)
        eff = d * penalty[cand] if penalty is not None else d
        best = np.argmin(eff, 1)
        rows = np.arange(n)
        out_t[s:s + n] = cand[rows, best]
        out_b[s:s + n] = bary.reshape(n, k, 3)[rows, best]
        out_d[s:s + n] = d[rows, best]
    return out_t, out_b, out_d


def _sample_on_triangles(rest, tris, density, rng, inset=0.0, thickness=0.25):
    """Flat Gaussians scattered on triangles. Returns pos, cov6, tri index, bary, normals."""
    a, b, c = rest[tris[:, 0]], rest[tris[:, 1]], rest[tris[:, 2]]
    cr = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    n_hat = cr / (2 * area[:, None]).clip(1e-14)
    cnt = np.floor(area * density + rng.random(len(tris))).astype(int)
    ti = np.repeat(np.arange(len(tris)), cnt)
    u = rng.random((len(ti), 2)); flip = u.sum(1) > 1
    u[flip] = 1 - u[flip]
    bary = np.stack([1 - u.sum(1), u[:, 0], u[:, 1]], 1)
    nrm = n_hat[ti]
    pos = bary[:, [0]] * a[ti] + bary[:, [1]] * b[ti] + bary[:, [2]] * c[ti] - nrm * inset
    r_t = 0.8 / np.sqrt(density)
    r_n = r_t * thickness
    e1 = (b - a)[ti]; e1 /= np.linalg.norm(e1, axis=1, keepdims=True).clip(1e-14)
    e2 = np.cross(nrm, e1)
    S = r_t ** 2 * (e1[:, :, None] * e1[:, None, :] + e2[:, :, None] * e2[:, None, :]) + \
        r_n ** 2 * (nrm[:, :, None] * nrm[:, None, :])
    return pos, S, ti, bary, nrm


def mouth_bag_vertices(g: GNMHead, T: np.ndarray) -> np.ndarray:
    """Unlabelled skin vertices that line the mouth, around the teeth and tongue and behind the lips.
    The same sheet of mesh runs on down the throat; that part is left out."""
    lips = np.isin(g.region_id, [g.region_names.index("upper_lip"), g.region_names.index("lower_lip")])
    z_front = T[lips, 2].max()
    unl = (g.component_id == 0) & (g.region_id == 255)
    inner = T[(g.component_id >= 3)]
    lo, hi = inner.min(0) - 0.006, inner.max(0) + 0.006
    return unl & (T >= lo).all(1) & (T <= hi).all(1) & (T[:, 2] < z_front - 0.012)


def mouth_lining_vertices(g: GNMHead) -> np.ndarray:
    """Unlabelled skin reached from the lips without crossing labelled skin: the inner side of the lips and
    everything behind them. (The nostrils are unlabelled too, but hang off the nose, not the lips.)"""
    if "_mouth_lining" in g.__dict__:
        return g.__dict__["_mouth_lining"]
    skin = g.component_id == 0
    lips = skin & np.isin(g.region_id, [g.region_names.index("upper_lip"), g.region_names.index("lower_lip")])
    free = skin & (g.region_id == 255)
    tris = g.triangles
    reach = lips.copy()
    while True:
        touched = reach[tris].any(1)
        grown = reach.copy()
        grown[tris[touched].ravel()] = True
        grown &= free | lips
        if grown.sum() == reach.sum():
            break
        reach = grown
    g.__dict__["_mouth_lining"] = reach & free
    return g.__dict__["_mouth_lining"]


def synth_interior(g: GNMHead, rest: np.ndarray, rng, iris_rgb=None, density_mm2: float = 5.0, sclera_rgb=None):
    """Procedural Gaussians for anatomy the source photo never showed."""
    T = rest
    comp = g.tri_component
    mat = g.material_id
    names = g.material_names
    lips = np.isin(g.region_id, [g.region_names.index("upper_lip"), g.region_names.index("lower_lip")])
    z_front = T[lips, 2].max(); y_mid = T[lips, 1].mean(); half_w = np.abs(T[lips, 0]).max()
    depth_scale = max(z_front - T[g.component_id == 5, 2].min(), 0.03)
    parts = []

    def add(tri_mask, colors_fn, density, inset=0.0, flag=FLAG_SYNTHETIC, alpha=0.97, thickness=0.25):
        tris = g.triangles[tri_mask]
        if not len(tris):
            return
        pos, S, ti, bary, nrm = _sample_on_triangles(T, tris, density, rng, inset, thickness)
        rgb = colors_fn(pos, nrm, tris[ti], bary)
        idx = np.concatenate([tris[ti], np.zeros((len(ti), 1), int)], 1)
        w = np.concatenate([bary, np.zeros((len(ti), 1))], 1)
        parts.append((pos, S, rgb, np.full(len(pos), alpha), idx, w, np.full(len(pos), flag, np.uint8)))

    dens = density_mm2 * 1e6

    def mouth_shade(pos, nrm):
        depth = np.clip((z_front - pos[:, 2]) / depth_scale, 0, 1)
        lit = 0.55 + 0.45 * np.clip(nrm @ np.array([0.0, 0.25, 0.97]), 0, 1)
        return ((1.0 - 0.72 * depth ** 0.8) * lit)[:, None]

    def by_material(table):
        def fn(pos, nrm, tv, bary):
            m = mat[tv[np.arange(len(tv)), np.argmax(bary, 1)]]
            col = np.array([table.get(names[i], COL_CAVITY) for i in range(len(names))])[m]
            jitter = 1 + 0.05 * rng.standard_normal((len(pos), 1))
            return np.clip(col * mouth_shade(pos, nrm) * jitter, 0, 1)
        return fn

    add((comp == 3) | (comp == 4), by_material({"teeth": COL_TEETH, "gums": COL_GUMS}), dens)
    add(comp == 5, by_material({"tongue": COL_TONGUE}), dens * 0.6)

    # Mouth cavity: the unlabelled skin that lines the inside of the mouth.
    unl = (g.component_id == 0) & (g.region_id == 255)
    # ... and only the part around the teeth and tongue. The same sheet of mesh runs on
    # down the throat, which a thin (photo-built) splat would show below the jaw.
    inner = T[(g.component_id >= 3)]
    lo, hi = inner.min(0) - 0.006, inner.max(0) + 0.006
    box = unl & (T >= lo).all(1) & (T <= hi).all(1) & (T[:, 2] < z_front - 0.012)
    cav = (comp == 0) & box[g.triangles].all(1)
    add(cav, lambda pos, nrm, tv, bary: np.clip(
        np.array(COL_CAVITY) * (1.0 - 0.6 * np.clip((z_front - pos[:, [2]]) / depth_scale, 0, 1)), 0, 1),
        dens * 0.35, thickness=0.4)

    iris = np.array(COL_IRIS if iris_rgb is None else iris_rgb)

    def eye_colors(pos, nrm, tv, bary):
        m = mat[tv[np.arange(len(tv)), np.argmax(bary, 1)]]
        table = np.array([COL_SCLERA if sclera_rgb is None else sclera_rgb] * len(names))
        table[names.index("irises")] = iris; table[names.index("pupils")] = COL_PUPIL
        lit = 0.7 + 0.3 * np.clip(nrm @ np.array([0.0, 0.3, 0.95]), 0, 1)
        return np.clip(table[m] * lit[:, None], 0, 1)

    add((comp == 1) | (comp == 2), eye_colors, dens * 0.8, inset=0.0005, flag=FLAG_SYNTHETIC | FLAG_EYE, alpha=0.99)
    if not parts:
        z3 = np.zeros((0, 3))
        return z3, np.zeros((0, 3, 3)), z3, np.zeros(0), np.zeros((0, 4), int), np.zeros((0, 4)), np.zeros(0, np.uint8)
    return tuple(np.concatenate([p[i] for p in parts]) for i in range(7))


def bind_splat(g: GNMHead, ply: dict, fit: dict, seed: int = 7, min_alpha: float = 0.004,
               synthesize: bool = True) -> tuple[dict, dict]:
    """Returns (meta, sections) of the avatar package."""
    rng = np.random.default_rng(seed)
    s, R, t = fit["scale"], np.asarray(fit["rotation"]), np.asarray(fit["translation"])
    identity, expression = np.asarray(fit["identity"]), np.asarray(fit["expression"])
    rest = g.bind_vertices(identity, expression)

    alpha = 1.0 / (1.0 + np.exp(-ply["opacity"].astype(np.float64)))
    keep = alpha >= min_alpha
    xyz = ply["xyz"][keep].astype(np.float64)
    pos = (xyz - t) @ R / s                                         # canonical GNM space, metres
    Rq = quat_to_mat(ply["rot"][keep].astype(np.float64))
    sc = np.exp(np.clip(ply["scale"][keep].astype(np.float64), -30, 10))
    M = np.einsum("ab,nbc->nac", R.T, Rq) * sc[:, None, :] / s      # canonical axes * radii
    cov = np.einsum("nab,ncb->nac", M, M)
    rgb = np.clip(0.5 + SH_C0 * ply["f_dc"][keep].astype(np.float64), 0, 1)
    alpha = alpha[keep]
    N = len(pos)

    graph = build_node_graph(g, rest)
    Mn = len(graph["node_vertex"])
    node_base = g.V
    static_index = g.V + Mn

    # ---- closest surface over every component --------------------------------
    comp_pen = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    tri_all, bary_all, d_all = closest_surface(pos, rest, g.triangles, comp_pen[g.tri_component])
    skin_tris = g.triangles[g.tri_component == 0]
    comp_hit = g.tri_component[tri_all]
    need_skin = np.ones(N, bool)
    tri_s = np.zeros(N, int); bary_s = np.zeros((N, 3)); d_s = d_all.copy()
    tri_s[:], bary_s[:] = 0, 0
    on_skin = comp_hit == 0
    # For hits on eyes/teeth/tongue the skin distance is still needed for the far branch.
    off = np.nonzero(~on_skin)[0]
    if len(off):
        ts, bs, ds = closest_surface(pos[off], rest, skin_tris)
        tri_s[off], bary_s[off], d_s[off] = ts, bs, ds
    skin_index = np.cumsum(g.tri_component == 0) - 1
    tri_s[on_skin] = skin_index[tri_all[on_skin]]
    bary_s[on_skin] = bary_all[on_skin]

    beta = np.clip((d_all - NEAR_START) / (NEAR_END - NEAR_START), 0, 1)
    beta = beta * beta * (3 - 2 * beta)
    far = rng.random(N) < beta                         # stochastic cross-fade between the two regimes

    idx = np.zeros((N, 4), int); w = np.zeros((N, 4))
    near = ~far
    idx[near, :3] = g.triangles[tri_all[near]]
    w[near, :3] = bary_all[near]
    # Far: nodes around the closest skin vertex, wider the farther the Gaussian floats above it.
    fv = skin_tris[tri_s[far], np.argmax(bary_s[far], 1)]
    nd = graph["vnode_d"][fv]
    sig = np.clip(0.6 * d_s[far], 0.008, 0.04)[:, None]
    wf = np.exp(-0.5 * (nd / sig) ** 2) + 1e-12
    idx[far] = node_base + graph["vnode"][fv]
    w[far] = wf / wf.sum(1, keepdims=True)
    flags = np.where(far, FLAG_FAR, 0).astype(np.uint8)
    flags[near & ((comp_hit == 1) | (comp_hit == 2))] |= FLAG_EYE
    # The lining of the mouth, from the inner side of the lips back, is drawn as mesh by the viewer.
    # Triangles that straddle the lips' inner edge count too: what the photo put there is the dark line of a
    # closed mouth, and it would be stretched across the opening.
    bag = mouth_lining_vertices(g)[g.triangles[tri_all]].any(1)
    flags[near & ((comp_hit >= 3) | bag)] |= FLAG_MOUTH

    stats = dict(source=int(N), near=int(near.sum()), far=int(far.sum()),
                 by_component={g.component_names[c]: int((near & (comp_hit == c)).sum()) for c in range(6)},
                 median_surface_mm=float(np.median(d_all) * 1000), p95_surface_mm=float(np.percentile(d_all, 95) * 1000))

    # Iris colour of the hidden eyeball: take it from the Gaussians the photo did give us.
    iris_rgb = None
    sclera_rgb = None
    eye_near = near & ((comp_hit == 1) | (comp_hit == 2)) & (alpha > 0.5)
    if eye_near.sum() > 20:
        dom = g.triangles[tri_all[eye_near], np.argmax(bary_all[eye_near], 1)]
        is_iris = g.material_id[dom] == g.material_names.index("irises")
        if is_iris.sum() > 10:
            iris_rgb = np.median(rgb[eye_near][is_iris], 0)
        is_white = g.material_id[dom] == g.material_names.index("scleras")
        if is_white.sum() > 10:
            # The white of the eye, not everything that fell on it: where the lids of the mesh stand a little
            # more open than the real ones, lid skin and lashes land on the eyeball too, and a plain average
            # comes out a muddy brown that shows as a grey crescent when the eye opens wider. The brightest,
            # least coloured tenth is the white itself.
            white = rgb[eye_near][is_white]
            score = white.mean(1) - 1.5 * (white.max(1) - white.min(1))
            sclera_rgb = np.median(white[score >= np.percentile(score, 90 if len(white) >= 120 else 67)], 0) * 0.96

    if synthesize:
        sp, sS, srgb, sa, sidx, sw, sflag = synth_interior(g, rest, rng, iris_rgb, sclera_rgb=sclera_rgb)
        pos = np.concatenate([pos, sp]); cov = np.concatenate([cov, sS]); rgb = np.concatenate([rgb, srgb])
        alpha = np.concatenate([alpha, sa]); idx = np.concatenate([idx, sidx]); w = np.concatenate([w, sw])
        flags = np.concatenate([flags, sflag])
        stats["synthetic"] = int(len(sp))
    # How the photo lit this face: observed skin colour. The viewer lights the mesh teeth with it.
    dom_all = g.triangles[tri_all, np.argmax(bary_all, 1)]
    face_skin = near[:len(dom_all)] & (comp_hit == 0) & (g.region_id[dom_all] < len(g.region_names)) & (alpha[:len(dom_all)] > 0.5)
    if face_skin.sum() > 200:
        stats["skin_rgb"] = [round(float(x), 4) for x in np.median(rgb[:len(dom_all)][face_skin], 0)]
    lip_ids = [g.region_names.index("upper_lip"), g.region_names.index("lower_lip")]
    on_lips = near[:len(dom_all)] & (comp_hit == 0) & np.isin(g.region_id[dom_all], lip_ids) & (alpha[:len(dom_all)] > 0.5)
    if on_lips.sum() > 200:
        lc = rgb[:len(dom_all)][on_lips]
        sat = lc.max(1) - lc.min(1)
        stats["lip_rgb"] = [round(float(x), 4) for x in np.median(lc[sat >= np.percentile(sat, 70)], 0)]
    if iris_rgb is not None:
        stats["iris_rgb"] = [round(float(x), 4) for x in iris_rgb]
    if sclera_rgb is not None:
        stats["sclera_rgb"] = [round(float(x), 4) for x in sclera_rgb]

    rgba = np.concatenate([rgb, alpha[:, None]], 1)
    sections = _sections(pos, cov, rgba, idx, w, flags, rest, graph)
    meta = dict(format="mesh-avatar", version=1, registered=True, numGaussians=int(len(pos)),
                numVertices=int(g.V), numNodes=int(Mn), staticIndex=int(static_index),
                gnmVersion=g.meta.get("gnmVersion"),
                identity=[round(float(x), 5) for x in identity],
                bindExpression=[round(float(x), 5) for x in expression],
                transform=dict(scale=float(s), rotation=np.asarray(R).reshape(-1).tolist(), translation=np.asarray(t).tolist()),
                bboxMin=pos.min(0).tolist(), bboxMax=pos.max(0).tolist(), stats=stats,
                fit={k: fit[k] for k in ("residual_mm", "points", "peak", "lifted_per_view") if k in fit})
    return meta, sections


def _sections(pos, cov, rgba, idx, w, flags, rest, graph) -> dict:
    cov6 = np.stack([cov[:, 0, 0], cov[:, 0, 1], cov[:, 0, 2], cov[:, 1, 1], cov[:, 1, 2], cov[:, 2, 2]], 1)
    sec = dict(pos=pos.astype(np.float32), cov=cov6.astype(np.float32),
               rgba=np.round(np.clip(rgba, 0, 1) * 255).astype(np.uint8),
               bind_idx=idx.astype(np.uint16), bind_w=w.astype(np.float32), flags=flags.astype(np.uint8))
    if rest is not None:
        sec["rest_vertices"] = rest.astype(np.float32)
    if graph is not None:
        sec["node_vertex"] = graph["node_vertex"].astype(np.uint16)
        sec["node_offsets"] = graph["offsets"].astype(np.int32)
        sec["node_nbr_idx"] = graph["nbr_idx"].astype(np.uint16)
        sec["node_nbr_w"] = graph["nbr_w"].astype(np.float32)
    return sec


def raw_package(ply: dict, num_vertices: int, min_alpha: float = 0.004) -> tuple[dict, dict]:
    """Unregistered preview: every Gaussian on the static control, in the file's own frame."""
    alpha = 1.0 / (1.0 + np.exp(-ply["opacity"].astype(np.float64)))
    keep = alpha >= min_alpha
    pos = ply["xyz"][keep].astype(np.float64)
    Rq = quat_to_mat(ply["rot"][keep].astype(np.float64))
    sc = np.exp(np.clip(ply["scale"][keep].astype(np.float64), -30, 10))
    M = Rq * sc[:, None, :]
    cov = np.einsum("nab,ncb->nac", M, M)
    rgb = np.clip(0.5 + SH_C0 * ply["f_dc"][keep].astype(np.float64), 0, 1)
    N = len(pos)
    idx = np.zeros((N, 4), int); idx[:, 0] = num_vertices
    w = np.zeros((N, 4)); w[:, 0] = 1
    sections = _sections(pos, cov, np.concatenate([rgb, alpha[keep][:, None]], 1), idx, w,
                         np.zeros(N, np.uint8), None, None)
    # Robust bounds: generated splats often carry a few stray floaters.
    lo, hi = np.percentile(pos, 2, 0), np.percentile(pos, 98, 0)
    meta = dict(format="mesh-avatar", version=1, registered=False, numGaussians=int(N),
                numVertices=int(num_vertices), numNodes=0, staticIndex=int(num_vertices),
                bboxMin=lo.tolist(), bboxMax=hi.tolist(), stats=dict(source=int(N)))
    return meta, sections


def write_package(path, meta, sections) -> int:
    return write_container(path, meta, sections)
