"""Avatar from a clip of one person going through expressions.

The avatar itself is built from the calmest frame, exactly like a photo avatar. The other frames
become an appearance bank: every skin Gaussian keeps the colour it has in a few dozen key frames,
and the viewer blends, per region of the face, the key frames whose expression is closest to the
one being shown. That is what makes wrinkles appear and go instead of one skin being stretched.

Region = GNM's own split (left eye, right eye, lower face). An expression is described, per region,
by the displacement it gives a fixed set of probe vertices; the viewer reads the same displacement
from its rig, so sliders, handles and tracking all index the bank the same way.
"""
from __future__ import annotations

import numpy as np

import photo
from geometry import vertex_normals
from bind import FLAG_EYE, FLAG_FAR, FLAG_MOUTH, FLAG_SYNTHETIC as FLAG_SYNTH
from gnmw import GNMHead
from lens import Lens

BUDGET = {"left_eye_region": 16, "right_eye_region": 16, "lower_face_region": 28}
REGIONS = ("left_eye_region", "right_eye_region", "lower_face_region")
PROBES = 48
KEY_FRAMES = 28
SIGMA_FLOOR_M = 0.0005
STABILISE_MM = 4.0          # how far skin may be taken to have slid over the mesh between a key frame and the base          # rms probe displacement below which two expressions count as the same


def _fps_pick(points: np.ndarray, k: int, first: int = 0) -> np.ndarray:
    """Farthest-point sampling: k rows of `points` that spread out as much as possible."""
    k = min(k, len(points))
    chosen = [first]
    d = np.linalg.norm(points - points[first], axis=1)
    for _ in range(k - 1):
        nxt = int(np.argmax(d))
        if d[nxt] <= 1e-12:
            break
        chosen.append(nxt)
        d = np.minimum(d, np.linalg.norm(points - points[nxt], axis=1))
    return np.asarray(chosen)


def _bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x = np.clip(x, 0, w - 1.001); y = np.clip(y, 0, h - 1.001)
    x0 = x.astype(np.int64); y0 = y.astype(np.int64)
    fx = (x - x0)[:, None]; fy = (y - y0)[:, None]
    a = img[y0, x0].astype(np.float32); b = img[y0, x0 + 1].astype(np.float32)
    c = img[y0 + 1, x0].astype(np.float32); d = img[y0 + 1, x0 + 1].astype(np.float32)
    return a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) + c * (1 - fx) * fy + d * fx * fy


def _contrast(lum: np.ndarray, sigma: float = 6.0) -> np.ndarray:
    """Luminance with the local mean and contrast taken out: creases and pores stay, light and tan go."""
    from scipy.ndimage import gaussian_filter
    d = lum - gaussian_filter(lum, sigma)
    return d / (np.sqrt(gaussian_filter(d * d, sigma)) + 0.02)


def skin_flow(a: np.ndarray, b: np.ndarray, mask: np.ndarray, limit: float, levels: int = 4, passes: int = 6,
              window: float = 5.0) -> np.ndarray:
    """Dense displacement f [h, w, 2] (x, y) with  b(p + f(p)) ~ a(p)  wherever `mask` holds.

    Coarse-to-fine Lucas-Kanade on contrast-normalised luminance, each pixel weighted by the mask, the
    field smoothed after every pass and held within `limit` pixels. It is meant for one thing: skin that
    slid a few millimetres over the mesh between two frames. Where nothing matches it stays near zero.
    """
    from scipy.ndimage import gaussian_filter, map_coordinates, zoom
    pyramid = [(a.astype(np.float32), b.astype(np.float32), mask.astype(np.float32))]
    for _ in range(levels - 1):
        pa, pb, pm = pyramid[-1]
        if min(pa.shape) < 48:
            break
        pyramid.append(tuple(gaussian_filter(x, 1.0)[::2, ::2] for x in (pa, pb, pm)))
    flow = np.zeros(pyramid[-1][0].shape + (2,), np.float32)
    for level in range(len(pyramid) - 1, -1, -1):
        pa, pb, pm = pyramid[level]
        h, w = pa.shape
        if flow.shape[:2] != (h, w):
            flow = np.stack([zoom(flow[..., c], (h / flow.shape[0], w / flow.shape[1]), order=1) * 2.0 for c in (0, 1)], -1)
        ca, cb = _contrast(pa), _contrast(pb)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cap = limit / (2 ** level)
        for _ in range(passes):
            at = [yy + flow[..., 1], xx + flow[..., 0]]
            bw = map_coordinates(cb, at, order=1, mode="nearest")
            wt = pm * map_coordinates(pm, at, order=1, mode="constant")
            gy, gx = np.gradient(0.5 * (bw + ca))
            it = bw - ca
            sxx, sxy, syy = (gaussian_filter(wt * u, window) for u in (gx * gx, gx * gy, gy * gy))
            sxt, syt = gaussian_filter(wt * gx * it, window), gaussian_filter(wt * gy * it, window)
            lam = 0.05 * float((sxx + syy).mean()) + 1e-6          # flat skin has no say: it follows its surroundings
            det = (sxx + lam) * (syy + lam) - sxy * sxy
            step = np.stack([-((syy + lam) * sxt - sxy * syt) / det, -((sxx + lam) * syt - sxy * sxt) / det], -1)
            flow = flow + np.clip(step, -1.5, 1.5)
            flow = np.stack([gaussian_filter(flow[..., c], 2.0) for c in (0, 1)], -1)
            flow = np.clip(flow, -cap, cap)
    return flow


def project(g: GNMHead, fit: dict, height: int):
    """Mesh of one frame, where each vertex falls in the picture, and its depth (larger is nearer; times
    cam_scale it is in metres). Orthographic or perspective, whichever the fit carries (see lens.py)."""
    verts = g.bind_vertices(fit["identity"], fit["expression"])
    px, depth = Lens(fit, height).pixels(verts)
    return verts, px, depth


# The steps of building the avatar once the head is tracked, with the seconds each one took on a 243-frame
# clip (only their proportions matter). The page shows them as "step k of n" with one bar for the whole job.
BUILD_STEPS = [("bind", "Prendendo os gaussianos à malha", 7),
               ("bank", "Banco de rugas por expressão, cada quadro-chave registrado ao quadro base", 62),
               ("check", "Conferindo o encaixe da boca", 12),
               ("write", "Gravando o avatar", 3)]


def calmest(g: GNMHead, fits: dict, ok: list) -> int:
    """The frame whose face is nearest to rest: least movement of the skin of the face against the
    neutral head, whatever components the tracker used to describe it."""
    face = np.nonzero((g.component_id == 0) & (g.region_id < len(g.region_names)))[0][::7]
    used = np.nonzero(np.abs(np.stack([fits[i]["expression"] for i in ok])).max(0) > 0)[0]
    if not len(used):
        return ok[0]
    B = g.expression_basis(used, face)                                   # [K, n, 3]
    move = [float(np.sqrt((np.tensordot(fits[i]["expression"][used], B, axes=1) ** 2).sum(1).mean())) for i in ok]
    return ok[int(np.argmin(move))]


GNM_STEPS = [("load", "GNM Prediction: carregando as redes do Google na GPU", 12),
             ("track", "GNM Prediction: achando e seguindo o rosto (GLR, 729 pontos)", 14),
             ("calibrate", "GNM Prediction: formato da cabeça e câmera (uma identidade para o clipe)", 30),
             ("temporal", "GNM Prediction: expressão e pose quadro a quadro", 40),
             ("gaussians", "Recortando a pessoa e montando os gaussianos do quadro base", 8)]


def prepare_gnm(g: GNMHead, frames: list, track: dict, matte_fn, log=lambda *_: None, progress=lambda *_: None) -> dict:
    """The tracked clip and the avatar's Gaussians, built from the calmest frame, from a fit made by GNM Prediction
    (track = gnmfit.to_fits + gnmfit.mouth_marks). `progress(step, done, total)` is called as the work advances."""
    fits = track["fits"]
    ok = sorted(fits)
    if len(ok) < 8:
        raise ValueError("fewer than 8 frames with a face")
    base = calmest(g, fits, ok)
    progress("gaussians", 0, 0)
    matte, matte_kind = matte_fn(frames[base])
    ply = photo.build_photo_ply(g, fits[base], frames[base], matte, framing="head")
    resid = np.array([fits[i]["residual_mm"]["median"] for i in ok])
    log(f"quadro base {base}; GNM Prediction: {track['report']}")
    return dict(base=base, ok=ok, fits=fits, mouth=track.get("mouth"), identity=fits[base]["identity"], matte=matte,
                matte_kind=matte_kind, ply=ply, outline=None, tracker="gnm", gnm=track["report"],
                residual_mm=dict(median=float(np.median(resid)), worst=float(resid.max())))


def tracking_sheet(g: GNMHead, prep: dict, frames: list, path, count: int = 8, width: int = 640) -> None:
    """A picture to judge the tracking by eye: `count` frames spread over the clip, each with the fitted
    head drawn over it as a wire (the skin that faces the camera, ears and scalp included)."""
    from PIL import Image, ImageDraw
    from bind import mouth_lining_vertices
    ok = prep["ok"]
    pick = [ok[int(round(k))] for k in np.linspace(0, len(ok) - 1, min(count, len(ok)))]
    head = g.skinning_weights[g.joint_names.index("head")] > 0.5
    keep = (g.component_id == 0) & head & ~mouth_lining_vertices(g)
    quads = g.quads[keep[g.quads].all(1)]
    h, w = frames[0].shape[:2]
    k = width / w
    cols = min(4, len(pick)); rows = int(np.ceil(len(pick) / cols))
    sheet = Image.new("RGB", (cols * width, rows * int(round(h * k))), (0, 0, 0))
    for n, i in enumerate(pick):
        fit = prep["fits"][i]
        verts, px, _ = project(g, fit, h)
        nrm = vertex_normals(verts, g.triangles)
        lens = Lens(fit, h)
        if lens.persp is not None:                                       # towards the camera, per vertex
            eye = -lens.Rm.T @ lens.T
            to_cam = eye - verts
            to_cam /= np.linalg.norm(to_cam, axis=1, keepdims=True)
            facing = (nrm * to_cam).sum(1) > 0.05
        else:
            facing = nrm @ lens.R[:, 2] > 0.05
        im = Image.fromarray(frames[i]).resize((width, int(round(h * k))), Image.BILINEAR)
        draw = ImageDraw.Draw(im, "RGBA")
        p = px * k
        for q in quads[facing[quads].all(1)]:
            draw.line([tuple(p[v]) for v in (*q, q[0])], fill=(60, 230, 255, 110), width=1)
        draw.text((8, 6), f"quadro {i}", fill=(255, 255, 255, 255))
        sheet.paste(im, ((n % cols) * width, (n // cols) * im.height))
    sheet.save(path, quality=90)


def probes_and_membership(g: GNMHead):
    """Per region: probe vertices, and how strongly each vertex belongs to the region."""
    V = len(g.template)
    allv = np.arange(V)
    skin = g.component_id == 0
    energy, probes = [], []
    for name in REGIONS:
        a, n = g.regions[name]
        e = np.sqrt((g.expression_basis(np.arange(a, a + min(n, BUDGET[name])), allv) ** 2).sum((0, 2)))
        energy.append(e)
        # Probes go where the region actually moves the skin. (A percentile over all skin does not do it:
        # most of the head has no energy at all in an eye region, so every vertex passed and the three regions
        # got the same probes, spread over the whole head and bust.)
        cand = np.nonzero(skin & (e >= 0.3 * e[skin].max()))[0]
        probes.append(cand[_fps_pick(g.template[cand], PROBES)])
    E = np.stack(energy, 1)
    floor = 0.15 * np.percentile(E.max(1), 90)
    return np.stack(probes), E / (E.sum(1, keepdims=True) + floor)


def descriptor(g: GNMHead, expression: np.ndarray, probes: np.ndarray) -> np.ndarray:
    """[R, P, 3] displacement the expression gives each region's probe vertices, in metres."""
    comps = np.nonzero(expression)[0]
    flat = probes.ravel()
    if len(comps) == 0:
        return np.zeros((*probes.shape, 3))
    return np.tensordot(expression[comps], g.expression_basis(comps, flat), axes=1).reshape(*probes.shape, 3)


def make_bank(g: GNMHead, sections: dict, prep: dict, frames: list, log=lambda *_: None, progress=lambda *_: None) -> tuple[dict, dict]:
    """Adds the appearance bank to a bound package. Returns (extra sections, meta entry)."""
    V = len(g.template)
    idx = sections["bind_idx"].astype(np.int64); bw = sections["bind_w"].astype(np.float64)
    flags = sections["flags"]
    N = len(idx)
    on_surface = ((idx < V) | (bw <= 0)).all(1) & ((flags & (FLAG_FAR | FLAG_SYNTH | FLAG_MOUTH | FLAG_EYE)) == 0)
    safe = np.where(idx < V, idx, 0)
    wsafe = np.where(idx < V, bw, 0.0)
    skin = (g.component_id[safe[:, 0]] == 0)
    cand = np.nonzero(on_surface & skin & (wsafe.sum(1) > 0.5))[0]
    ci, cw = safe[cand], wsafe[cand] / wsafe[cand].sum(1, keepdims=True)
    ok, fits, base = prep["ok"], prep["fits"], prep["base"]

    def facing(fit, vi, vw):
        verts = g.bind_vertices(fit["identity"], fit["expression"])
        n = (vertex_normals(verts, g.triangles)[vi] * vw[..., None]).sum(1)
        return (n / np.linalg.norm(n, axis=1, keepdims=True).clip(1e-9)) @ fit["cam_rotation"][:, 2]

    # Only skin the camera looks at: the inner side of the lips and the nostrils also sit "on the surface",
    # and through an open mouth they would pick up the colour of the real teeth behind them.
    elig = cand[facing(fits[base], ci, cw) > 0.25]
    ei, ew = safe[elig], wsafe[elig] / wsafe[elig].sum(1, keepdims=True)
    lip_regions = [g.region_names.index("upper_lip"), g.region_names.index("lower_lip")]
    dom = ei[np.arange(len(ei)), np.argmax(ew, 1)]
    lip_v = np.isin(g.region_id, lip_regions) & (g.component_id == 0)
    lo, hi = g.template[lip_v].min(0) - 0.012, g.template[lip_v].max(0) + 0.012
    by_mouth = (g.region_id == 255) & (g.template >= lo).all(1) & (g.template <= hi).all(1)
    on_lip = lip_v[dom] | by_mouth[dom]                                # lips, and the unlabelled skin that rolls into the mouth
    rest = sections["rest_vertices"].reshape(-1, 3).astype(np.float64)
    from scipy.spatial import cKDTree
    canon = (rest[ei] * ew[..., None]).sum(1)                          # where each sample sits on the avatar at rest
    lip_idx = np.nonzero(on_lip)[0]
    lip_nn = lip_idx[cKDTree(canon[lip_idx]).query(canon[lip_idx], k=12)[1]] if len(lip_idx) > 12 else lip_idx[:, None]
    base_rgb = sections["rgba"].reshape(-1, 4)[elig, :3].astype(np.float32) / 255.0
    base_lum, base_sat = base_rgb.mean(1), base_rgb.max(1) - base_rgb.min(1)
    base_red = np.maximum((base_rgb[:, 0] - base_rgb[:, 1]) / base_rgb.sum(1).clip(1e-3), 0.02)

    probes, vert_mem = probes_and_membership(g)
    mem = (vert_mem[ei] * ew[..., None]).sum(1)                         # [n, R]
    desc_all = np.stack([descriptor(g, fits[i]["expression"], probes) for i in ok])      # [T, R, P, 3]
    pick = _fps_pick(desc_all.reshape(len(ok), -1), KEY_FRAMES, first=ok.index(base))
    keys = [ok[i] for i in pick]
    h, w = frames[0].shape[:2]
    tris = g.triangles

    # Every key frame is brought into register with the base frame before it is stored. The mesh follows
    # the face to a millimetre or two; skin slides further than that, so the same crease sat on slightly
    # different Gaussians in different key frames, and a mix of two key frames showed it twice, faintly,
    # like a double exposure. Each key frame is laid out in the base frame's pixels through the mesh, the
    # shift left between the two pictures is measured, and every Gaussian takes its colour from where its
    # own patch of skin went. A crease then stays on the same Gaussians in all key frames and only deepens.
    from scipy.ndimage import zoom
    from bind import mouth_lining_vertices
    _, px_b, z_b = project(g, fits[base], h)
    tri_b, bary_b, _ = photo.rasterize(px_b, z_b, tris, w, h)
    tb = np.maximum(tri_b, 0)
    skin_px = (tri_b >= 0) & (g.tri_component[tb] == 0) & ~mouth_lining_vertices(g)[tris[tb]].any(-1)
    ys, xs = np.nonzero(skin_px)
    tv, bc = tris[tri_b[ys, xs]], bary_b[ys, xs].astype(np.float64)
    p0 = (px_b[ei] * ew[..., None]).sum(1)                              # each Gaussian in the base frame's pixels
    mm_px = fits[base]["cam_scale"] / h * 1000.0
    to_lum = lambda rgb: rgb.astype(np.float32).mean(2) / 255.0
    base_half = to_lum(frames[base])[::2, ::2]
    base_contrast = _contrast(to_lum(frames[base]))
    shifts, gains = [], []

    bank = np.zeros((len(keys), N, 4), np.uint8)
    seen = np.zeros(len(keys))
    for k, fi in enumerate(keys):
        progress("bank", k, len(keys))
        verts, px, z = project(g, fits[fi], h)
        _, _, zb = photo.rasterize(px, z, tris, w, h)
        # where each skin pixel of the base frame is in this frame, and whether this frame sees it
        pk = (px[tv] * bc[..., None]).sum(1); zk = (z[tv] * bc).sum(1)
        xi = np.clip(np.round(pk[:, 0] - 0.5).astype(int), 0, w - 1); yi = np.clip(np.round(pk[:, 1] - 0.5).astype(int), 0, h - 1)
        there = (pk[:, 0] >= 0) & (pk[:, 0] < w) & (pk[:, 1] >= 0) & (pk[:, 1] < h) & np.isfinite(zb[yi, xi]) & \
            ((zb[yi, xi] - zk) * fits[fi]["cam_scale"] < 0.002)
        where = np.zeros((h, w, 3), np.float32)                         # x, y in this frame; 1 where seen
        where[ys, xs, 0], where[ys, xs, 1], where[ys, xs, 2] = pk[:, 0], pk[:, 1], there
        flow = np.zeros((h, w, 2), np.float32)
        if fi != base:
            laid = np.zeros((h, w), np.float32)
            laid[ys, xs] = _bilinear(frames[fi], pk[:, 0] - 0.5, pk[:, 1] - 0.5).mean(1) / 255.0
            half = skin_flow(base_half, laid[::2, ::2], where[::2, ::2, 2], limit=0.5 * STABILISE_MM / mm_px)
            flow = np.stack([zoom(half[..., c], (h / half.shape[0], w / half.shape[1]), order=1) * 2.0 for c in (0, 1)], -1)
            m = where[..., 2] > 0.5
            mag = np.linalg.norm(flow[m], axis=1) * mm_px
            shifts.append(np.percentile(mag, [50, 95]))
            ca, cb = base_contrast, _contrast(laid)
            moved = _bilinear(cb[..., None], xs + flow[ys, xs, 0], ys + flow[ys, xs, 1])[:, 0]
            sel = m[ys, xs]
            gains.append((float(np.abs(cb[ys, xs] - ca[ys, xs])[sel].mean()), float(np.abs(moved - ca[ys, xs])[sel].mean())))
        f0 = _bilinear(flow, p0[:, 0] - 0.5, p0[:, 1] - 0.5)
        at = _bilinear(where, p0[:, 0] + f0[:, 0] - 0.5, p0[:, 1] + f0[:, 1] - 0.5)
        vis = (at[:, 2] > 0.999) & (facing(fits[fi], ei, ew) > 0.2)
        col = _bilinear(frames[fi], at[:, 0] - 0.5, at[:, 1] - 0.5)
        # Around the mouth the fit is never exact to the pixel: a lip sample can land on a tooth or on the
        # dark of the mouth. Lips keep their hue; a sample that turned pale and bright, or very dark, is not lip.
        c01 = col / 255.0
        lum, sat = c01.mean(1), c01.max(1) - c01.min(1)
        red = (c01[:, 0] - c01[:, 1]) / c01.sum(1).clip(1e-3)
        not_lip = on_lip & (((lum > base_lum + 0.15) & (sat < 0.75 * base_sat)) | (lum < 0.5 * base_lum)
                            | (red < 0.55 * base_red))
        # Teeth come in patches: where much of the neighbourhood was thrown out, the rest of it goes too.
        frac = (not_lip | ~vis)[lip_nn].mean(1)
        not_lip[lip_idx] |= frac > 0.35
        vis &= ~not_lip
        seen[k] = vis.mean()
        # A sample this frame could not give (hidden, or landed on a tooth) takes the frame's colour from the
        # skin next to it. Falling back to the rest colour instead leaves patches lit like another frame.
        miss = np.nonzero(~vis)[0]
        have = vis.copy()
        if len(miss) and vis.sum() > 50:
            d, nn = cKDTree(canon[vis]).query(canon[miss], k=4)
            wn = 1.0 / (d + 1e-4)
            near = d[:, 0] < 0.02
            filled = (col[vis][nn] * wn[..., None]).sum(1) / wn.sum(1, keepdims=True)
            col[miss[near]] = filled[near]
            have[miss[near]] = True
        bank[k, elig, :3] = np.clip(np.round(col), 0, 255).astype(np.uint8)
        bank[k, elig, 3] = np.where(have, 255, 0)
    mem8 = np.zeros((N, 4), np.uint8)
    mem8[elig, :3] = np.clip(np.round(mem * 255), 0, 255).astype(np.uint8)
    log(f"banco: {len(keys)} quadros-chave, {len(elig)} de {N} gaussianos, visibilidade média {seen.mean():.2f}")
    stab = None
    if shifts:
        sh, gn = np.array(shifts), np.array(gains)
        stab = dict(shift_mm=dict(median=round(float(np.median(sh[:, 0])), 2), p95=round(float(np.median(sh[:, 1])), 2), worst=round(float(sh[:, 1].max()), 2)),
                    mismatch=dict(before=round(float(gn[:, 0].mean()), 3), after=round(float(gn[:, 1].mean()), 3)))
        log(f"registro das rugas: a pele estava deslocada {stab['shift_mm']['median']} mm em mediana (95% até {stab['shift_mm']['p95']} mm) "
            f"entre os quadros-chave e o quadro base; diferença de textura {stab['mismatch']['before']} -> {stab['mismatch']['after']}")
    extra = dict(bank_rgba=bank.reshape(-1), bank_mem=mem8.reshape(-1), bank_probes=probes.astype(np.int32).reshape(-1),
                 bank_desc=desc_all[pick].astype(np.float32).reshape(-1))
    meta = dict(frames=int(len(keys)), regions=list(REGIONS), probes=int(PROBES), sigmaFloor=SIGMA_FLOOR_M * np.sqrt(PROBES),
                sourceFrames=[int(x) for x in keys], gaussians=int(len(elig)), stabilised=stab)
    return extra, meta


def make_take(prep: dict, total: int, fps: float, name: str, size: tuple | None = None) -> dict:
    """The clip's own performance as a take: expression of each frame relative to the avatar's rest.

    With `size` = (width, height) of the frames, the take also carries the camera each frame was fitted
    with, so the page can lay the avatar's mesh over the clip: a point p of the mesh falls at
    q = (p - t) R / s,  pixel (q_x, -q_y) * height. Each camera is [R row by row (9), s, t (3)]; a fit made by
    GNM Prediction appends its perspective camera, [Rm row by row (9), T (3), fx, fy, cx, cy], for which
    X = Rm p + T  and  pixel = (fx X_x / X_z + cx, fy X_y / X_z + cy)."""
    fits, base, ok = prep["fits"], prep["base"], prep["ok"]
    stack = np.stack([fits[i]["expression"] for i in ok])
    active = np.nonzero(np.abs(stack).max(0) > 0)[0]
    rest = fits[base]["expression"][active]
    frames, last = [], np.zeros(len(active))
    for i in range(total):
        if i in fits:
            last = fits[i]["expression"][active] - rest
        frames.append({"e": [round(float(x), 4) for x in last]})
    take = dict(name=name, fps=fps, active=active.tolist(), frames=frames)
    if size is not None:
        cams, cam = [], None
        for i in range(total):
            if i in fits:
                f = fits[i]
                cam = [round(float(x), 6) for x in (*f["cam_rotation"].ravel(), f["cam_scale"], *f["cam_translation"])]
                if f.get("persp") is not None:                                    # perspective: R (9), T (3), fx, fy, cx, cy
                    p = f["persp"]
                    cam += [round(float(x), 6) for x in (*np.asarray(p["R"]).ravel(), *p["T"])] + \
                        [round(float(p[k]), 3) for k in ("fx", "fy", "cx", "cy")]
            cams.append(cam)
        first = next((c for c in cams if c is not None), None)
        take["clip"] = dict(width=int(size[0]), height=int(size[1]), cameras=[c if c is not None else first for c in cams])
        if all("eye_R" in fits[i] for i in ok):                              # the gaze GNM Prediction fitted: each eyeball against the head
            from scipy.spatial.transform import Rotation
            eyes, eye = [], [0.0] * 6
            for i in range(total):
                if i in fits:
                    eye = [round(float(x), 5) for x in Rotation.from_matrix(fits[i]["eye_R"]).as_rotvec().ravel()]
                eyes.append(eye)
            take["clip"]["eyes"] = eyes                                      # per frame: rotation vector of the left eye, of the right eye
    return take


def convex_mix(vectors: np.ndarray):
    """Weights w >= 0, sum 1, on at most three of the given vectors [M, D] that make |sum w_i v_i| smallest.
    Returns (indices, weights), largest weight first. The viewer does the same in JavaScript."""
    from itertools import combinations
    G = vectors @ vectors.T
    best = (np.inf, (0,), np.ones(1))
    for size in (1, 2, 3):
        for idx in combinations(range(len(vectors)), size):
            sub = G[np.ix_(idx, idx)]
            try:
                w = np.linalg.solve(sub + 1e-15 * np.trace(sub) * np.eye(size), np.ones(size))
            except np.linalg.LinAlgError:
                continue
            if w.sum() <= 0:
                continue
            w = w / w.sum()
            if (w <= 0).any():
                continue
            cost = float(w @ sub @ w)
            if cost < best[0] - 1e-18:
                best = (cost, idx, w)
    order = np.argsort(-best[2])
    return np.array(best[1])[order], best[2][order]


def blend_weights(desc: np.ndarray, bank_desc: np.ndarray, candidates: int = 6):
    """Reference of what the viewer does. Per region: the key frames to show and how much of each, as the
    mix of at most three (out of the `candidates` nearest) whose displacement at the region's probes comes
    closest to the current one. Weights are positive, sum to one, and change in step with the expression:
    halfway between two key frames it is half of each, so a wrinkle deepens as the face moves."""
    sel, wts = [], []
    for r in range(bank_desc.shape[1]):
        diff = (bank_desc[:, r] - desc[r]).reshape(len(bank_desc), -1)
        near = np.argsort(np.linalg.norm(diff, axis=1))[:candidates]
        idx, w = convex_mix(diff[near])
        pad = 3 - len(idx)
        sel.append(np.concatenate([near[idx], np.full(pad, near[idx[0]])])); wts.append(np.concatenate([w, np.zeros(pad)]))
    return np.stack(sel), np.stack(wts)


def calibrate_teeth(g: GNMHead, prep: dict, frames, log=lambda s: None) -> dict:
    """Where this person's teeth sit, read off the clip itself.

    The head model's teeth are generic and nothing in the landmarks pins them down. In every frame with
    the mouth open, the strip between the lips over the central incisors is searched for tooth-coloured
    pixels hanging from the upper lip and standing on the lower one. Comparing the upper run with where
    the mesh puts its incisors gives how far to lift the upper teeth (they are fixed to the skull, so one
    number serves all frames); the lower run gives how much of the lower teeth this person shows above
    the lip, which the viewer uses to keep them seated behind it.
    """
    fits, marks, ident = prep["fits"], prep.get("mouth"), prep["identity"]
    if not marks:
        log("dentes: o rastreador não deu o contorno da boca, ficam os do modelo")
        return dict(frames=0)
    T = g.template
    mid = np.abs(T[:, 0]) < 0.006
    tooth = g.material_id == g.material_names.index("teeth")
    upper = np.nonzero((g.component_id == 3) & tooth & mid)[0]
    lift, low, used = [], [], 0
    for i in prep["ok"]:
        img = frames[i]
        h, w = img.shape[:2]
        if i not in marks or fits[i]["cam_rotation"][2, 2] < 0.85:       # only frames seen within about 30 degrees of head-on
            continue
        mk, fit = marks[i], fits[i]
        mm = fit["cam_scale"] / h * 1000.0                              # millimetres per pixel
        y_up, y_lo = float(mk["upper"][1]), float(mk["lower"][1])
        if (y_lo - y_up) * mm < 8.0:
            continue
        x0, x1 = mk["span"]
        xs = np.arange(int(np.ceil(x0)), int(np.floor(x1)) + 1)
        ya, yb = int(round(y_up)) - 2, int(round(y_lo)) + 2
        if len(xs) < 4 or ya < 0 or yb >= h or xs[0] < 0 or xs[-1] >= w:
            continue
        strip = img[ya:yb + 1, xs].astype(np.float32) / 255.0           # [rows, cols, 3]
        lum = strip.mean(2)
        red = (strip[..., 0] - strip[..., 1]) / strip.sum(2).clip(1e-3)
        # how red this frame's lower lip is: teeth, however yellow, are well under it, the tongue is not
        yl = int(round(y_lo))
        patch = img[min(yl + 10, h - 1):min(yl + 22, h), xs].astype(np.float32).reshape(-1, 3) / 255.0
        lip_red = float(np.percentile((patch[:, 0] - patch[:, 1]) / patch.sum(1).clip(1e-3), 75)) if len(patch) else 0.2
        is_tooth = (red < max(0.7 * lip_red, 0.08)) & (lum > 0.22)

        def run(col):                                                   # tooth pixels from the top, small gaps allowed
            start = next((k for k in range(min(9, len(col))) if col[k]), None)
            if start is None:
                return 0
            n, gap = 0, 0
            for k in range(start, len(col)):
                if col[k]:
                    n += 1 + gap; gap = 0
                else:
                    gap += 1
                    if gap > 1:
                        break
            return n
        ups = np.array([run(is_tooth[:, c]) for c in range(len(xs))], float)
        lo_px = float(np.median([run(is_tooth[::-1, c]) for c in range(len(xs))]))
        low.append(max(lo_px - 2.0, 0.0) * mm)
        used += 1
        # The upper teeth say where the skull is only when their tips are in the open: seen in most columns,
        # and ending well above the lower lip (in a smile the lip hides them and the run just stops there).
        up_px = float(np.median(ups))
        if (ups > 3).mean() < 0.6 or (yb - ya - up_px) * mm < 4.0:
            continue
        verts = g.bind_vertices(ident, fit["expression"])
        tip_px = Lens(fit, h).pixels(verts[upper])[0][:, 1].max()                                  # lowest point of the mesh's incisors in the image
        lift.append((tip_px - (ya + up_px)) * mm)
    if used < 3:
        log("dentes: poucos quadros de boca aberta para calibrar, ficam os do modelo")
        return dict(frames=used)
    if not lift:
        lift = [0.0]
    out = dict(frames=used, upperFrames=len(lift), upperLiftMm=round(float(np.clip(np.median(lift), 0.0, 7.0)), 2),
               lowerShowMm=round(float(np.clip(np.percentile(low, 90), 3.0, 8.0)), 2),
               measured=dict(upper_lift_median=round(float(np.median(lift)), 2), upper_lift_iqr=[round(float(x), 2) for x in np.percentile(lift, [25, 75])],
                             lower_show_mm=[round(float(x), 2) for x in np.percentile(low, [50, 75, 90, 100])]))
    log(f"dentes: {used} quadros de boca aberta; superiores sobem {out['upperLiftMm']} mm, inferiores aparecem até {out['lowerShowMm']} mm acima do lábio")
    return out


def fit_report(g: GNMHead, prep: dict, height: int, width: int, every: int = 6, progress=lambda *_: None) -> dict:
    """How well the fitted mesh sits on the clip where two surfaces meet: the mouth and the eyes.

    In each sampled frame the opening GNM Prediction's landmarks saw (their ring around the mouth) is
    compared with the opening of the mesh as drawn. "skin over opening" is skin of the mesh lying where the
    clip shows teeth, tongue or eyeball: those splats would be painted with the wrong thing. "opening over
    skin" is the reverse. Edges are in millimetres at the middle of the opening, + = mesh edge lower.
    """
    from PIL import Image, ImageDraw
    from bind import mouth_lining_vertices
    T, tris = g.template, g.triangles
    lining = mouth_lining_vertices(g)
    lips = (g.component_id == 0) & np.isin(g.region_id, [g.region_names.index("upper_lip"), g.region_names.index("lower_lip")])
    zones = [dict(name="boca", inner=(g.tri_component >= 3) | lining[tris].any(1), centre=T[lips].mean(0), reach=0.06)]
    for z in zones:
        z["keep"] = np.nonzero((np.linalg.norm(T - z["centre"], axis=1) < z["reach"])[tris].all(1) | (z["inner"] & (z["name"] != "boca")))[0]
        z["rows"] = []
    sampled = prep["ok"][::every]
    for n, i in enumerate(sampled):
        progress("check", n, len(sampled))
        fit = prep["fits"][i]
        mk = (prep.get("mouth") or {}).get(i)
        _, px, depth = project(g, fit, height)
        mm = fit["cam_scale"] / height * 1000.0
        for z in zones:
            if mk is None:
                continue
            ring = np.asarray(mk["ring"], float)
            mid_cols = (mk["span"][0], float(mk["upper"][0]), mk["span"][1])
            gap_px = float(mk["lower"][1] - mk["upper"][1])
            x0, y0 = np.maximum(np.floor(ring.min(0)).astype(int) - 24, 0)
            x1, y1 = np.minimum(np.ceil(ring.max(0)).astype(int) + 24, [width, height])
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            tri_id, _, _ = photo.rasterize(px - [x0, y0], depth, tris[z["keep"]], x1 - x0, y1 - y0)
            mesh = (tri_id >= 0) & z["inner"][z["keep"][np.maximum(tri_id, 0)]]
            canvas = Image.new("L", (int(x1 - x0), int(y1 - y0)), 0)
            ImageDraw.Draw(canvas).polygon([(float(a), float(b)) for a, b in ring - [x0, y0]], fill=1)
            real = np.asarray(canvas, bool)
            cols = sorted(int(round(c)) - x0 for c in mid_cols)
            up_e, lo_e = [], []
            for x in range(max(cols[0], 0), min(cols[-1], x1 - x0 - 1) + 1):
                a, b = np.nonzero(mesh[:, x])[0], np.nonzero(real[:, x])[0]
                if len(a) and len(b):
                    up_e.append((a[0] - b[0]) * mm); lo_e.append((a[-1] - b[-1]) * mm)
            z["rows"].append((float((real & ~mesh).sum() * mm * mm), float((mesh & ~real).sum() * mm * mm),
                              float(np.median(up_e)) if up_e else np.nan, float(np.median(lo_e)) if lo_e else np.nan,
                              gap_px * mm, float(real.sum() * mm * mm)))
    out = {}
    for z in zones:
        r = np.array(z["rows"], float)
        if not len(r):
            continue
        opened = r[:, 4] > (4.0 if z["name"] == "boca" else 2.0)
        sel = r[opened] if opened.sum() >= 3 else r
        out[z["name"]] = dict(frames=int(len(r)), open_frames=int(opened.sum()), opening_mm2=round(float(sel[:, 5].mean()), 1),
                              skin_over_opening_mm2=dict(mean=round(float(sel[:, 0].mean()), 1), worst=round(float(r[:, 0].max()), 1)),
                              opening_over_skin_mm2=dict(mean=round(float(sel[:, 1].mean()), 1), worst=round(float(r[:, 1].max()), 1)),
                              upper_edge_mm=dict(median=round(float(np.nanmedian(sel[:, 2])), 2), p90=round(float(np.nanpercentile(np.abs(sel[:, 2]), 90)), 2)),
                              lower_edge_mm=dict(median=round(float(np.nanmedian(sel[:, 3])), 2), p90=round(float(np.nanpercentile(np.abs(sel[:, 3]), 90)), 2)))
    return out
