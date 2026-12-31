"""Portrait splat from a single photo.

A quick way to get a photoreal avatar without an image-to-splat run: the GNM
head is fitted to the photo by GNM Prediction (gnmfit.py), and every pixel of the person
becomes one Gaussian — on the mesh surface where the mesh covers it, on a
relief extended from the mesh silhouette elsewhere (hair, shoulders).

From the front it reproduces the photo; it is a 2.5D relief, so it holds up to
roughly +-25 degrees of rotation and has no back of the head. A full splat
(H3 Image-to-Splat, splat-people) goes through "Importar .ply" instead.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from geometry import fit_similarity, mat_to_quat
from gnmw import GNMHead
from lens import Lens
from splat_io import SH_C0

def lip_rings(g: GNMHead):
    """The inner edge of each lip on the mesh: lip vertices that touch the lining of the mouth."""
    if "_lip_rings" not in g.__dict__:
        from bind import mouth_lining_vertices
        lining = mouth_lining_vertices(g)
        touch = np.zeros(len(g.template), bool)
        touch[g.triangles[lining[g.triangles].any(1)].ravel()] = True
        skin = g.component_id == 0
        g.__dict__["_lip_rings"] = tuple(np.nonzero(touch & skin & (g.region_id == g.region_names.index(n)))[0]
                                         for n in ("upper_lip", "lower_lip"))
    return g.__dict__["_lip_rings"]


def person_matte(rgb: np.ndarray, alpha: np.ndarray | None = None) -> np.ndarray:
    """Soft matte [H, W] in 0..1. Uses the alpha channel if the image has one,
    otherwise assumes a plain studio backdrop and models it from the frame's edges."""
    h, w = rgb.shape[:2]
    if alpha is not None and (alpha < 250).mean() > 0.02:
        return alpha.astype(np.float64) / 255.0
    img = rgb.astype(np.float64)
    band = max(4, int(0.035 * min(h, w)))
    edge = np.zeros((h, w), bool)
    edge[:band] = True
    edge[: int(h * 0.6), :band] = True
    edge[: int(h * 0.6), -band:] = True
    yy, xx = np.mgrid[0:h, 0:w]
    X = np.stack([np.ones(h * w), xx.ravel() / w, yy.ravel() / h, (xx.ravel() / w) ** 2, (yy.ravel() / h) ** 2,
                  (xx.ravel() / w) * (yy.ravel() / h)], 1)
    sel = edge.ravel()
    bg = np.zeros((h * w, 3))
    for ch in range(3):
        y = img[..., ch].ravel()
        coef = np.linalg.lstsq(X[sel], y[sel], rcond=None)[0]
        res = np.abs(X[sel] @ coef - y[sel])
        keep = res < np.percentile(res, 80)                      # drop hair wisps that reach the edge
        coef = np.linalg.lstsq(X[sel][keep], y[sel][keep], rcond=None)[0]
        bg[:, ch] = X @ coef
    dist = np.linalg.norm(img.reshape(-1, 3) - bg, axis=1).reshape(h, w)
    noise = np.percentile(dist[edge], 90)
    lo, hi = noise * 1.3 + 6.0, noise * 1.3 + 34.0
    soft = np.clip((dist - lo) / (hi - lo), 0, 1)
    solid = ndimage.binary_opening(soft > 0.5, iterations=1)
    lab, n = ndimage.label(solid)
    if n == 0:
        return np.ones((h, w))
    sizes = ndimage.sum(solid, lab, np.arange(1, n + 1))
    main = lab == (1 + int(np.argmax(sizes)))
    main = ndimage.binary_fill_holes(main)
    near = ndimage.binary_dilation(main, iterations=max(3, band // 2))
    return np.where(main, 1.0, np.where(near, soft, 0.0)) * (soft > 0.02) + 0.0


def rasterize(px: np.ndarray, depth: np.ndarray, tris: np.ndarray, width: int, height: int):
    """Orthographic z-buffer (larger depth wins). Returns tri id [H,W] (-1 empty), barycentric [H,W,3], depth [H,W]."""
    tri_id = np.full((height, width), -1, np.int32)
    zbuf = np.full((height, width), -np.inf)
    bary = np.zeros((height, width, 3), np.float32)
    a, b, c = px[tris[:, 0]], px[tris[:, 1]], px[tris[:, 2]]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    lo = np.floor(np.minimum(np.minimum(a, b), c)).astype(int)
    hi = np.ceil(np.maximum(np.maximum(a, b), c)).astype(int)
    front = np.nonzero((area < -1e-9) & (hi[:, 0] >= 0) & (hi[:, 1] >= 0) & (lo[:, 0] < width) & (lo[:, 1] < height))[0]
    for i in front:                                   # image y points down, so front faces have negative area
        x0, x1 = max(lo[i, 0], 0), min(hi[i, 0], width - 1)
        y0, y1 = max(lo[i, 1], 0), min(hi[i, 1], height - 1)
        if x1 < x0 or y1 < y0:
            continue
        xs = np.arange(x0, x1 + 1) + 0.5; ys = np.arange(y0, y1 + 1) + 0.5
        X, Y = np.meshgrid(xs, ys)
        w0 = ((b[i, 0] - X) * (c[i, 1] - Y) - (b[i, 1] - Y) * (c[i, 0] - X)) / area[i]
        w1 = ((c[i, 0] - X) * (a[i, 1] - Y) - (c[i, 1] - Y) * (a[i, 0] - X)) / area[i]
        w2 = 1 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not inside.any():
            continue
        z = w0 * depth[tris[i, 0]] + w1 * depth[tris[i, 1]] + w2 * depth[tris[i, 2]]
        sub = zbuf[y0:y1 + 1, x0:x1 + 1]
        win = inside & (z > sub)
        if not win.any():
            continue
        sub[win] = z[win]
        tri_id[y0:y1 + 1, x0:x1 + 1][win] = i
        bb = bary[y0:y1 + 1, x0:x1 + 1]
        bb[win, 0] = w0[win]; bb[win, 1] = w1[win]; bb[win, 2] = w2[win]
    return tri_id, bary, zbuf


def _smooth(x: np.ndarray, lo: float, hi) -> np.ndarray:
    t = np.clip((x - lo) / np.maximum(hi - lo, 1e-6), 0, 1)
    return t * t * (3 - 2 * t)


def frame_bust(g: GNMHead, matte: np.ndarray, tri_id: np.ndarray, px: np.ndarray, framing: str = "head") -> np.ndarray:
    """Turns a person matte into the matte of this avatar.

    * the fitted face is always in: whatever the matte thinks, the mesh says a face is there;
    * only the matte region attached to that face stays (other people, lamps, tables go);
    * framing "head": a floating head, as a face avatar is shown. Hair and ears stay; under the jaw
      the neck feathers out, and shoulders that rise beside the face go too.
      framing "bust": everything fades out below the chin by row, collar and shoulders stay.
    """
    h, w = matte.shape
    face_v = (g.component_id == 0) & (g.region_id < len(g.region_names))
    tri_face = face_v[g.triangles].all(1)
    face_px = (tri_id >= 0) & tri_face[np.maximum(tri_id, 0)]
    out = np.maximum(matte, face_px.astype(np.float64))
    lab, n = ndimage.label(out > 0.5)
    if n > 1:
        keep = np.unique(lab[face_px]); keep = keep[keep > 0]
        solid = np.isin(lab, keep)
        out = np.where(solid | (ndimage.binary_dilation(solid, iterations=6) & (out <= 0.5)), out, 0.0)
    skin = g.component_id == 0
    chin = float(px[face_v, 1].max()); top = float(px[skin, 1].min())
    head = max(chin - top, 1.0)
    rows = (np.arange(h) + 0.5)[:, None]
    if framing == "bust":
        return out * (1 - _smooth(rows, chin + 0.38 * head, chin + 0.80 * head))
    # Distance, in head heights, from the part of the head mesh that lies above the chin.
    tri_skin = skin[g.triangles].all(1)
    core = (tri_id >= 0) & tri_skin[np.maximum(tri_id, 0)] & (rows <= chin)
    d = ndimage.distance_transform_edt(~core) / head
    below = _smooth(rows, chin - 0.50 * head, chin - 0.04 * head)   # 0 beside the skull, 1 from the jaw down
    lo = 0.26 * (1 - below) + 0.00 * below                          # room for hair above, a short neck below
    hi = 0.46 * (1 - below) + 0.13 * below
    return out * (1 - _smooth(d, lo, hi))


def _lip_margin(g: GNMHead, width: float = 0.004) -> np.ndarray:
    """Lip vertices within `width` of the mouth lining: the inner margin of the lips, where they meet."""
    key = ("_lip_margin", width)
    if key not in g.__dict__:
        from scipy.spatial import cKDTree
        from bind import mouth_lining_vertices
        lips = (g.component_id == 0) & np.isin(g.region_id, [g.region_names.index("upper_lip"), g.region_names.index("lower_lip")])
        d, _ = cKDTree(g.template[mouth_lining_vertices(g)]).query(g.template)
        g.__dict__[key] = lips & (d < width)
    return g.__dict__[key]


def _lip_colour(g: GNMHead, rgb, tri_id):
    """Colour of the vermilion in this photo (0..1), or None when too little of the lips is in view."""
    lips = (g.component_id == 0) & np.isin(g.region_id, [g.region_names.index("upper_lip"), g.region_names.index("lower_lip")])
    lip_px = (tri_id >= 0) & lips[g.triangles[np.maximum(tri_id, 0)]].all(-1)
    if lip_px.sum() <= 200:
        return None
    lc = rgb[lip_px].astype(np.float64) / 255.0
    sat = lc.max(1) - lc.min(1)
    return np.median(lc[sat >= np.percentile(sat, 70)], 0)             # the vermilion, not the skin around it


def _lip_colour_map(g: GNMHead, rgb, tri_id):
    """The colour the lips have at each place of the photo, [H, W, 3] in 0..1, or None when too little of them is in view.

    One colour for the whole mouth is wrong under a light from the side: it is the lit half's, and whatever is painted
    with it on the dark half (the inner margin of the lips, the samples that fill the corners) shows as a pale stain
    right beside the mouth. The map is the vermilion's own colour, spread from where it is seen."""
    lip_rgb = _lip_colour(g, rgb, tri_id)
    if lip_rgb is None:
        return None
    lips = (g.component_id == 0) & np.isin(g.region_id, [g.region_names.index("upper_lip"), g.region_names.index("lower_lip")])
    lip_px = (tri_id >= 0) & lips[g.triangles[np.maximum(tri_id, 0)]].all(-1)
    out = np.broadcast_to(lip_rgb.astype(np.float32), rgb.shape).copy()
    ys, xs = np.nonzero(lip_px)
    sigma = max(2.0, 0.07 * max(np.ptp(xs), np.ptp(ys)))
    pad = int(4 * sigma) + 2
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, rgb.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, rgb.shape[1])
    f = rgb[y0:y1, x0:x1].astype(np.float32) / 255.0
    sub = lip_px[y0:y1, x0:x1]
    lum, sat = f.mean(2), f.max(2) - f.min(2)
    verm = sub & (sat >= np.percentile(sat[sub], 50)) & (lum > 0.35 * np.median(lum[sub]))   # the vermilion: not beard, not the dark line
    if verm.sum() < 50:
        return out
    w = ndimage.gaussian_filter(verm.astype(np.float32), sigma)
    local = np.stack([ndimage.gaussian_filter(f[..., c] * verm, sigma) for c in range(3)], -1) / np.maximum(w, 1e-4)[..., None]
    out[y0:y1, x0:x1] = np.where((w > 0.02)[..., None], local, lip_rgb.astype(np.float32))
    return out


def _clean_lip_seam(g: GNMHead, rgb, tri_id):
    """A closed mouth is photographed with a dark line where the lips meet. Those pixels belong to the lips'
    inner margin, and once the mouth opens they would hang from the lips as a dark band across the teeth.
    Returns the photo with them painted in the colour the lips have right there."""
    local = _lip_colour_map(g, rgb, tri_id)
    if local is None:
        return rgb
    margin = _lip_margin(g)[g.triangles].any(1)
    px = (tri_id >= 0) & margin[np.maximum(tri_id, 0)]
    lum = rgb.astype(np.float32).mean(2) / 255.0
    dark = px & (lum < 0.62 * local.mean(2))
    out = rgb.copy()
    out[dark] = np.clip(local[dark] * 0.82 * 255.0, 0, 255).astype(np.uint8)
    return out


def _extend_eyes(g: GNMHead, rest, tri_id, R, pixel, pos_vis, col_vis, tri_vis, bary_vis):
    """The part of each eyeball the photo did not see: under the lids, and a little past the corners.

    When the avatar opens its eyes wider than in the photo that part comes into view, and the plain mesh
    eyeball there showed as a flat crescent next to the photographed white. It gets samples of its own,
    each coloured from the nearest photographed points of the same kind (white with white, iris with
    iris), so the white carries on in the photo's own tone and the iris in its own colour.
    """
    from scipy.spatial import cKDTree
    from bind import _sample_on_triangles
    tris = g.triangles
    empty = (np.zeros((0, 3)), np.zeros((0, 3, 3)), np.zeros((0, 3)), np.zeros(0))
    if not len(pos_vis):
        return empty
    P0, P1, P2 = rest[tris[:, 0]], rest[tris[:, 1]], rest[tris[:, 2]]
    nrm = np.cross(P1 - P0, P2 - P0)
    area = 0.5 * np.linalg.norm(nrm, axis=1)
    nrm /= (2 * area[:, None]).clip(1e-14)
    facing = nrm @ R[:, 2]
    have = np.bincount(tri_id[tri_id >= 0], minlength=len(tris))
    want = area / (pixel * pixel)
    sclera = g.material_names.index("scleras")
    dom_vis = tris[tri_vis, np.argmax(bary_vis, 1)]
    out = []
    rng = np.random.default_rng(23)
    for comp in (1, 2):
        seen = g.tri_component[tri_vis] == comp
        if seen.sum() < 40:
            continue
        pick = (g.tri_component == comp) & (facing > 0.2) & (have < 0.55 * want)
        if not pick.any():
            continue
        pos, S, ti, bary, _ = _sample_on_triangles(rest, tris[pick], 0.5 / (pixel * pixel), rng, 0.0, 0.25)
        white_s = g.material_id[tris[pick][ti][np.arange(len(ti)), np.argmax(bary, 1)]] == sclera
        white_v = g.material_id[dom_vis[seen]] == sclera
        p_seen, c_seen = pos_vis[seen], col_vis[seen].astype(np.float64) / 255.0
        col = np.zeros((len(pos), 3)); done = np.zeros(len(pos), bool)
        for is_white in (True, False):
            src, dst = white_v == is_white, white_s == is_white
            if is_white and src.sum() >= 30:                           # lid skin and lashes that fell on the white stay out
                score = c_seen.mean(1) - 1.5 * (c_seen.max(1) - c_seen.min(1))
                src &= score >= np.percentile(score[src], 40)
            if src.sum() < 8 or not dst.any():
                continue
            k = min(8, int(src.sum()))
            dist, nn = cKDTree(p_seen[src]).query(pos[dst], k=k)
            wgt = 1.0 / (dist + 3e-4)
            col[dst] = (c_seen[src][nn] * wgt[..., None]).sum(1) / wgt.sum(1, keepdims=True)
            done[dst] = True
        out.append((pos[done], S[done], col[done]))
    if not out:
        return empty
    pos = np.concatenate([o[0] for o in out])
    return pos, np.concatenate([o[1] for o in out]), np.concatenate([o[2] for o in out]), np.full(len(pos), 0.92)


def _densify(g: GNMHead, rest, q, px, zbuf, tri_id, matte, rgb, lens, pixel, pos_vis, col_vis, max_add: int = 220_000):
    """Skin the photo saw edge-on or just missed: sides and underside of the nose, the roll of the lips,
    the lower lids, under the chin. One pixel there covers millimetres of surface, so per-pixel splats
    leave it open from any other angle. Those triangles get samples spread over their true area, coloured
    from the photo where the point is visible and from the nearest visible skin, darkened, where it is not.
    """
    from scipy.spatial import cKDTree
    h, w = matte.shape
    R, s = lens.R, lens.s
    tris = g.triangles
    P0, P1, P2 = rest[tris[:, 0]], rest[tris[:, 1]], rest[tris[:, 2]]
    nrm = np.cross(P1 - P0, P2 - P0)
    area = 0.5 * np.linalg.norm(nrm, axis=1)
    nrm /= (2 * area[:, None]).clip(1e-14)
    facing = nrm @ R[:, 2]
    cen_px = px[tris].mean(1); cen_z = q[tris, 2].mean(1)
    xi = np.clip(np.round(cen_px[:, 0] - 0.5).astype(int), 0, w - 1); yi = np.clip(np.round(cen_px[:, 1] - 0.5).astype(int), 0, h - 1)
    inside = (cen_px[:, 0] >= 0) & (cen_px[:, 0] < w) & (cen_px[:, 1] >= 0) & (cen_px[:, 1] < h)
    z_at = zbuf[yi, xi]
    close = np.isfinite(z_at) & ((z_at - cen_z) * s < 0.016)          # at most 16 mm behind what the camera sees
    skin = (g.tri_component == 0)
    named = ((g.component_id == 0) & (g.region_id < len(g.region_names)))[tris].any(1)
    have = np.bincount(tri_id[tri_id >= 0], minlength=len(tris))
    want = area / (pixel * pixel)                                     # pixels this triangle would get seen head-on
    # Unlabelled skin tucked just behind the face (the inside of the nostrils) has no good side to be seen
    # from, so it is taken whatever way it faces. The lining of the mouth, from the inner side of the lips
    # back, is drawn as mesh by the viewer and stays out.
    from bind import mouth_lining_vertices
    bag = mouth_lining_vertices(g)[tris].any(1)
    front = tri_id[yi, xi]
    behind_face = (front >= 0) & named[np.maximum(front, 0)] & skin[np.maximum(front, 0)]
    oriented = np.where(named, facing < 0.6, behind_face) & ~bag
    pick = skin & inside & close & (matte[yi, xi] > 0.5) & oriented & (have < 0.55 * want)
    if not pick.any():
        z = np.zeros((0, 3)); return z, np.zeros((0, 3, 3)), z, np.zeros(0)
    density = 0.5 / (pixel * pixel)
    total = density * area[pick].sum()
    if total > max_add:
        density *= max_add / total
    from bind import _sample_on_triangles
    rng = np.random.default_rng(11)
    pos, S, ti, bary, n_s = _sample_on_triangles(rest, tris[pick], density, rng, 0.0, 0.25)
    cam = lens.to_image(pos)                                          # same camera map as the vertices
    sx, sy = cam[:, 0] * h, -cam[:, 1] * h
    ix = np.clip(np.round(sx - 0.5).astype(int), 0, w - 1); iy = np.clip(np.round(sy - 0.5).astype(int), 0, h - 1)
    zb = zbuf[iy, ix]
    visible = np.isfinite(zb) & ((zb - cam[:, 2]) * s < 0.0015) & (matte[iy, ix] > 0.5) & (facing[pick][ti] > 0.05)
    col = rgb[iy, ix].astype(np.float64) / 255.0
    hidden = ~visible
    if hidden.any() and len(pos_vis):
        tree = cKDTree(pos_vis)
        dist, nn = tree.query(pos[hidden], k=6)
        wgt = 1.0 / (dist + 1e-4)
        near_col = (col_vis[nn].astype(np.float64) / 255.0 * wgt[..., None]).sum(1) / wgt.sum(1, keepdims=True)
        # The farther from anything the photo saw, the deeper in a fold it is.
        shade = np.clip(1.0 - dist[:, 0] / 0.012, 0.35, 0.85)
        col[hidden] = near_col * shade[:, None]
    # Inside the lips the photo is no guide. Hidden points would borrow the chin's or the moustache's
    # stubble from the nearest visible skin, and points the camera did reach saw the dark line where the
    # closed lips meet. Both get the lips' own colour, a little darker the deeper they sit.
    lip_ids = [g.region_names.index("upper_lip"), g.region_names.index("lower_lip")]
    lip_v = np.isin(g.region_id, lip_ids) & (g.component_id == 0)
    lip_map = _lip_colour_map(g, rgb, tri_id)
    if lip_map is not None:
        lip_at = lip_map[iy, ix].astype(np.float64)                      # the lips' colour where each sample falls on the photo
        lo, hi = rest[lip_v].min(0) - 0.004, rest[lip_v].max(0) + 0.004
        tri_s = tris[pick][ti]
        lining = (g.region_id[tri_s] == 255).any(1) & (pos >= lo).all(1) & (pos <= hi).all(1)
        on_lips = lip_v[tri_s].all(1) & _lip_margin(g)[tri_s].any(1)     # the margin only: the lip regions run on into plain skin
        lum = col.mean(1)
        red = (col[:, 0] - col[:, 1]) / col.sum(1).clip(1e-3)
        lip_red = (lip_at[:, 0] - lip_at[:, 1]) / lip_at.sum(1).clip(1e-3)
        off = (lum < 0.72 * lip_at.mean(1)) | (red < 0.5 * lip_red)
        fix = lining | (on_lips & (hidden | off))
        depth = np.ones(len(pos))
        if hidden.any() and len(pos_vis):
            depth[hidden] = np.clip(shade, 0.6, 0.9)
        col[fix] = lip_at[fix] * np.where(lining, np.minimum(depth, 0.8), depth)[fix, None]
    return pos, S, col, np.full(len(pos), 0.92)


def build_photo_ply(g: GNMHead, fit: dict, rgb: np.ndarray, matte: np.ndarray, max_gaussians: int = 900_000,
                    framing: str = "head") -> dict:
    """One Gaussian per person pixel, in canonical GNM space. Returns a ply-style dict."""
    h, w = rgb.shape[:2]
    lens = Lens(fit, h)
    s, R, t = lens.s, lens.R, lens.t
    rest = g.bind_vertices(fit["identity"], fit["expression"])
    q = lens.to_image(rest)                                        # camera axes, image-normalised units
    px = np.stack([q[:, 0] * h, -q[:, 1] * h], 1)                  # x_norm * W == q_x * H because aspect = W / H
    tri_id, bary, zbuf = rasterize(px, q[:, 2], g.triangles, w, h)
    rgb = _clean_lip_seam(g, rgb, tri_id)
    matte = frame_bust(g, matte, tri_id, px, framing)
    person = matte > 0.04
    on_mesh = (tri_id >= 0) & person
    pixel = s / h                                                  # metres per pixel on the face
    k = 0.62

    # ---- pixels on the mesh --------------------------------------------------
    ys, xs = np.nonzero(on_mesh)
    ti = tri_id[ys, xs]
    bc = bary[ys, xs].astype(np.float64)
    tv = g.triangles[ti]
    pos_m = (rest[tv] * bc[..., None]).sum(1)
    # 3D step per pixel along u and v on each triangle's plane.
    P0, P1, P2 = rest[g.triangles[:, 0]], rest[g.triangles[:, 1]], rest[g.triangles[:, 2]]
    U = px[g.triangles]                                            # [T, 3, 2]
    D = np.stack([U[:, 1] - U[:, 0], U[:, 2] - U[:, 0]], 2)        # [[du1, du2], [dv1, dv2]]
    det = D[:, 0, 0] * D[:, 1, 1] - D[:, 0, 1] * D[:, 1, 0]
    det = np.where(np.abs(det) < 1e-9, 1e-9, det)
    Dinv = np.stack([np.stack([D[:, 1, 1], -D[:, 0, 1]], 1), np.stack([-D[:, 1, 0], D[:, 0, 0]], 1)], 1) / det[:, None, None]
    E = np.stack([P1 - P0, P2 - P0], 2)                            # [T, 3, 2]
    J = E @ Dinv                                                   # [T, 3, 2]: columns dP/du, dP/dv
    nrm = np.cross(P1 - P0, P2 - P0); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True).clip(1e-14)
    tu, tvv = J[ti, :, 0], J[ti, :, 1]
    for vec in (tu, tvv):                                          # grazing triangles would give needle splats
        n = np.linalg.norm(vec, axis=1, keepdims=True)
        vec *= np.minimum(1.0, 3.0 * pixel / np.maximum(n, 1e-12))
    nn = nrm[ti]
    cov_m = k * k * (tu[:, :, None] * tu[:, None, :] + tvv[:, :, None] * tvv[:, None, :]) + \
        (0.2 * pixel) ** 2 * nn[:, :, None] * nn[:, None, :]
    ex, ey, ez = R[:, 0], R[:, 1], R[:, 2]
    cov_flat = (k * pixel) ** 2 * (np.outer(ex, ex) + np.outer(ey, ey)) + (0.35 * pixel) ** 2 * np.outer(ez, ez)
    # Triangles seen nearly edge-on would turn their pixels into needles along the view axis.
    grazing = (nn @ ez) < 0.3
    cov_m[grazing] = cov_flat

    # ---- pixels off the mesh: relief hung from the silhouette ------------------
    off_mesh = person & (tri_id < 0)
    # Depth is taken a few pixels inside the silhouette (its rim is edge-on and noisy) and
    # smoothed, so the relief is one continuous sheet rather than a fan of ridges.
    inner = ndimage.binary_erosion(tri_id >= 0, iterations=4)
    dist, (iy, ix) = ndimage.distance_transform_edt(~inner, return_indices=True)
    relief = zbuf[iy, ix] - 0.35 * np.maximum(dist - 4, 0) / h
    wgt = (~inner).astype(np.float64)
    sigma = max(3.0, 0.006 * h)
    relief = ndimage.gaussian_filter(np.where(inner, 0.0, relief) * wgt, sigma) / np.maximum(ndimage.gaussian_filter(wgt, sigma), 1e-6)
    yo, xo = np.nonzero(off_mesh)
    obs = np.stack([(xo + 0.5) / h, -(yo + 0.5) / h, relief[yo, xo]], 1)
    pos_o = lens.from_image(obs)
    cov_o = np.broadcast_to(cov_flat, (len(yo), 3, 3))

    # ---- under-layer at depth edges ------------------------------------------------
    # Where a near surface overlaps a far one (jaw over neck, ear over hair) the photo
    # holds nothing of the far surface behind the edge, and any parallax opens a crack.
    # The far side is continued under the near one, hidden from the front.
    # An edge is a jump in depth between neighbouring pixels, measured in metres: a
    # range inside a window would also fire on every curved part of a face.
    mm = s                                                           # obs units -> metres
    jump, clear = 0.005 / mm, 0.003 / mm
    reach = int(np.clip(0.010 / pixel, 3, 0.04 * h))                 # how far under the near surface it runs
    settle = int(np.clip(0.004 / pixel, 2, 0.02 * h))
    depth_map = np.where(on_mesh, zbuf, np.where(off_mesh, relief, np.nan))
    d_far = np.where(person, depth_map, np.inf)
    near_nb = ndimage.maximum_filter(np.where(person, depth_map, -np.inf), size=3, mode="nearest")
    step = person & (near_nb - d_far > jump)                         # far side, touching a nearer surface
    # Inside the face (nose over cheek, lid over eye, lip over teeth) the far side is real anatomy that
    # the mesh already carries; a sheet hung there shows up as flat patches from any other angle.
    face_or_inner = np.zeros(len(g.triangles), bool)
    named = (g.component_id == 0) & (g.region_id < len(g.region_names))
    face_or_inner[named[g.triangles].any(1) | (g.tri_component >= 1)] = True
    step &= ~(on_mesh & face_or_inner[np.maximum(tri_id, 0)])
    yu = xu = np.zeros(0, int); fy = fx = np.zeros((h, w), int); far_z = depth_map
    if step.any():
        # Right at the step the far side is still the steep flank of the near one (the underside
        # of the chin), so the layer is hung at the deepest point the far surface reaches nearby.
        floor = ndimage.minimum_filter(d_far, size=2 * settle + 1, mode="nearest")
        fd, (fy, fx) = ndimage.distance_transform_edt(~step, return_indices=True)
        far_z = floor[fy, fx]
        with np.errstate(invalid="ignore"):
            covered = person & (fd <= reach) & (depth_map - far_z > clear)       # only where it ends up behind
        yu, xu = np.nonzero(covered)
    obs_u = np.stack([(xu + 0.5) / h, -(yu + 0.5) / h, far_z[yu, xu]], 1)
    pos_u = lens.from_image(obs_u)
    col_u = rgb[fy[yu, xu], fx[yu, xu]]

    pos_d, cov_d, col_d, a_d = _densify(g, rest, q, px, zbuf, tri_id, matte, rgb, lens, pixel, pos_m, rgb[ys, xs])

    pos = np.concatenate([pos_m, pos_o, pos_u])
    cov = np.concatenate([cov_m, cov_o, np.broadcast_to(cov_flat * 1.6, (len(yu), 3, 3))])
    col = np.concatenate([rgb[ys, xs], rgb[yo, xo], col_u]).astype(np.float64) / 255.0
    # Neighbouring pixel splats overlap about 2.4 deep (2 pi k^2), so a splat's own opacity has to be
    # lower than the coverage wanted there or every soft edge comes out harder than the matte.
    cover = np.clip(np.concatenate([matte[ys, xs], matte[yo, xo], 0.97 * matte[yu, xu]]), 0.0, 1.0)
    alpha = np.clip(1.0 - (1.0 - cover) ** (1.0 / (2.0 * np.pi * k * k)), 0.02, 0.985)
    alpha = np.where(cover > 0.97, 0.985, alpha)
    if len(pos) > max_gaussians:
        # Thin out the relief and the under-layer; the face keeps every pixel.
        n_face, n_rest = len(pos_m), len(pos) - len(pos_m)
        take = max(max_gaussians - n_face, n_rest // 4)
        pick = np.sort(np.random.default_rng(0).choice(n_rest, take, replace=False)) + n_face
        keep = np.concatenate([np.arange(n_face), pick])
        cov = cov.copy(); cov[pick] *= n_rest / take
        pos, cov, col, alpha = pos[keep], cov[keep], col[keep], alpha[keep]
    if len(pos_d):
        pos = np.concatenate([pos, pos_d]); cov = np.concatenate([cov, cov_d])
        col = np.concatenate([col, col_d]); alpha = np.concatenate([alpha, a_d])
    pos_e, cov_e, col_e, a_e = _extend_eyes(g, rest, tri_id, R, pixel, pos_m, rgb[ys, xs], tri_id[ys, xs], bc)
    if len(pos_e):
        pos = np.concatenate([pos, pos_e]); cov = np.concatenate([cov, cov_e])
        col = np.concatenate([col, col_e]); alpha = np.concatenate([alpha, a_e])
    evals, evecs = np.linalg.eigh(cov)
    evecs[np.linalg.det(evecs) < 0, :, 0] *= -1
    return dict(xyz=pos.astype(np.float32), f_dc=((col - 0.5) / SH_C0).astype(np.float32),
                f_rest=np.zeros((len(pos), 0), np.float32), opacity=np.log(alpha / (1 - alpha)).astype(np.float32),
                scale=(0.5 * np.log(np.maximum(evals, 1e-14))).astype(np.float32), rot=mat_to_quat(evecs).astype(np.float32),
                sh_degree=0, coverage=dict(on_mesh=int(len(ys)), relief=int(len(yo)), under_layer=int(len(yu)), densified=int(len(pos_d)), eyes=int(len(pos_e))))
