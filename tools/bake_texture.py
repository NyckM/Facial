"""Skin texture of a person, in GNM's UV layout, from a clip in which the head turns.

    python tools/bake_texture.py fit.npz clip.mp4 out.png [--size 0] [--views 48]
    python tools/bake_texture.py avatars/<id> - out.png            (the avatar's own clip, with its own tracking)

fit.npz is GNM Prediction's fit of that clip (tools/gnm_fit.py). The clip may be larger than the frames the
fit was made on (same aspect): the texture is sampled from the clip's own pixels.
Given an avatar's folder instead, the head of every frame is the avatar's tracking as the Studio exports it
(exporter.load_track: with the refinement against the clip when there is one) and the clip is the avatar's.

For every texel of the UV map: its point on the posed head in each chosen frame, where the camera puts it,
whether the camera really sees it (depth test against the whole head), and how squarely it faces the
camera. The texel takes the colours of the frames that see it most squarely.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
from geometry import vertex_normals  # noqa: E402
from gnmw import GNMHead, read_container, rodrigues  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def uv_layout(g: GNMHead):
    _, s = read_container(ROOT / "models" / "gnm_head_uvs.bin")
    uv, src, tris = s["vertex_uvs"].astype(np.float64), s["uv_source"].astype(int), s["uv_triangles"].astype(int)
    assert np.array_equal(src[tris], g.triangles), "UV triangles do not follow the mesh triangles"
    return uv, src, tris


def raster_uv(uv: np.ndarray, tris: np.ndarray, size: int):
    """Per texel: triangle (-1 outside the chart) and barycentric weights. Row 0 is v = 1."""
    tri_id = np.full((size, size), -1, np.int32)
    bary = np.zeros((size, size, 3), np.float32)
    P = np.stack([uv[:, 0] * size, (1.0 - uv[:, 1]) * size], 1)
    for t, (a, b, c) in enumerate(tris):
        pa, pb, pc = P[a], P[b], P[c]
        x0, x1 = int(max(0, np.floor(min(pa[0], pb[0], pc[0])))), int(min(size - 1, np.ceil(max(pa[0], pb[0], pc[0]))))
        y0, y1 = int(max(0, np.floor(min(pa[1], pb[1], pc[1])))), int(min(size - 1, np.ceil(max(pa[1], pb[1], pc[1]))))
        if x1 < x0 or y1 < y0:
            continue
        den = (pb[1] - pc[1]) * (pa[0] - pc[0]) + (pc[0] - pb[0]) * (pa[1] - pc[1])
        if abs(den) < 1e-12:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        w0 = ((pb[1] - pc[1]) * (xs - pc[0]) + (pc[0] - pb[0]) * (ys - pc[1])) / den
        w1 = ((pc[1] - pa[1]) * (xs - pc[0]) + (pa[0] - pc[0]) * (ys - pc[1])) / den
        w2 = 1 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        sub_id, sub_b = tri_id[y0:y1 + 1, x0:x1 + 1], bary[y0:y1 + 1, x0:x1 + 1]
        sub_id[inside] = t
        sub_b[inside] = np.stack([w0, w1, w2], -1)[inside]
    return tri_id, bary


def depth_map(px: np.ndarray, z: np.ndarray, tris: np.ndarray, w: int, h: int, scale: float) -> np.ndarray:
    """Nearest surface per pixel (metres along the camera's axis), at `scale` of the frame."""
    W, H = int(round(w * scale)), int(round(h * scale))
    depth = np.full((H, W), np.inf, np.float32)
    order = np.argsort(-z[tris].mean(1))                                  # far to near: the last one painted is the nearest
    pts = np.round(px[tris[order]] * scale * 16).astype(np.int32)
    zt = z[tris[order]].min(1)
    for k in range(len(order)):
        cv2.fillConvexPoly(depth, pts[k], float(zt[k]), lineType=cv2.LINE_8, shift=4)
    return depth


def sample(frame: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinear colours of a frame at a long list of points (OpenCV's remap wants maps under 32 767 wide)."""
    n, wide = len(x), 4096
    pad = (-n) % wide
    mx = np.concatenate([x, np.zeros(pad)]).astype(np.float32).reshape(-1, wide)
    my = np.concatenate([y, np.zeros(pad)]).astype(np.float32).reshape(-1, wide)
    return cv2.remap(frame, mx, my, cv2.INTER_LINEAR).reshape(-1, 3)[:n].astype(np.float32)


class FitSource:
    """The head of every fitted frame, in the camera, from GNM Prediction's fit.npz."""

    def __init__(self, g, path):
        d = np.load(path)
        self.g, self.d = g, d
        self.frames = len(d["studio.expression"])
        self.ident = np.zeros(g.identity_dim); self.ident[:] = d["studio.identity"][:g.identity_dim]
        self.rot, self.tr = d["studio.rotations"].reshape(self.frames, 4, 3), d["studio.translation"].reshape(self.frames, 3)
        self.Rc = rodrigues(d["parameters.camera.rotation.value"].reshape(3)) if "parameters.camera.rotation.value" in d else np.eye(3)
        self.tc = -self.Rc @ d["parameters.camera.position.value"].reshape(3) if "parameters.camera.position.value" in d else np.zeros(3)
        self.size = tuple(int(x) for x in d["studio.size"])
        self.stride = int(d["studio.stride"]) if "studio.stride" in d else 1   # fit frame k is frame k * stride of the clip

    def clip_frames(self, n_clip, clip_fps):
        return [k * self.stride for k in range(self.frames) if k * self.stride < n_clip]

    def posed(self, k):
        d = self.d
        X = self.g.forward(self.ident, d["studio.expression"][k].astype(np.float64), self.rot[k], self.tr[k]) @ self.Rc.T + self.tc
        return X, d["studio.K"][k].astype(np.float64)


class AvatarSource:
    """The same, from a clip avatar's own tracking (refined against the clip when the avatar has that)."""

    def __init__(self, g, folder):
        import exporter
        self.exporter = exporter
        self.track = exporter.load_track(g, Path(folder))
        self.frames = self.track["frames"]
        self.size = (self.track["width"], self.track["height"])
        clips = sorted(Path(folder).glob("clip.*"))
        self.clip = str(clips[0]) if clips else None

    def clip_frames(self, n_clip, clip_fps):                             # the clip's frame on screen at each take frame's time
        fps = self.track["fps"]
        return [min(n_clip - 1, int(round(k / fps * (clip_fps or fps)))) for k in range(self.frames)]

    def posed(self, k):
        t = self.track
        X = self.exporter.frame_vertices(t, k).astype(np.float64) @ t["Rm"][k].T + t["T"][k]
        K = np.array([[t["fx"][k], 0, t["cx"][k]], [0, t["fy"][k], t["cy"][k]], [0, 0, 1.0]])
        return X, K


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("fit"); ap.add_argument("clip"); ap.add_argument("out")
    ap.add_argument("--size", type=int, default=0, help="side of the map; 0: 2048 for a clip up to Full HD, 4096 above")
    ap.add_argument("--views", type=int, default=48)
    ap.add_argument("--sharp", type=float, default=4.0, help="how strongly the most frontal views win")
    ap.add_argument("--pixels", default=None, help="the same clip at full resolution, when the fit was made on a reduced copy")
    a = ap.parse_args()
    if a.pixels:
        count = lambda f: int(cv2.VideoCapture(str(f)).get(cv2.CAP_PROP_FRAME_COUNT))
        if count(a.pixels) == count(a.clip) > 0:
            print(f"pixels da pele tirados de {Path(a.pixels).name}, o mesmo clipe em resolução cheia", flush=True)
            a.clip = a.pixels
        else:
            print(f"pixels da pele: {Path(a.pixels).name} não tem os mesmos quadros de {Path(a.clip).name}, que foi o usado", flush=True)
    g = GNMHead(ROOT / "models" / "gnm_head_web.bin")
    if Path(a.fit).is_dir():
        source = AvatarSource(g, a.fit)
        if a.clip in ("-", ""):
            if not source.clip:
                print("este avatar não guardou o clipe: sem a imagem não há textura a tirar dele", flush=True)
                return 2
            a.clip = source.clip
    else:
        source = FitSource(g, a.fit)
    F = source.frames
    w0, h0 = source.size
    if a.size <= 0:
        # The map need not be finer than the picture it is taken from. A face fills at most a Full HD frame, and
        # half of a 2048 map is the face: a 4096 map of such a clip holds the same detail in four times the texels,
        # and every view costs four times as long.
        cap = cv2.VideoCapture(str(a.clip))
        longest = max(cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); cap.release()
        a.size = 4096 if longest > 2200 else 2048
        print(f"mapa de {a.size} px: o clipe tem {int(longest)} px no lado maior", flush=True)
    uv, src, tris = uv_layout(g)
    print("rasterizando o mapa UV ...", flush=True)
    # Skin, eyes, teeth and tongue each fill the whole UV square (one texture per part): this one is the skin's.
    skin = tris[g.component_id[src[tris[:, 0]]] == 0]
    tri_id, bary = raster_uv(uv, skin, a.size)
    inside = tri_id >= 0
    corner = skin[tri_id[inside]].astype(np.int32)                        # [n, 3] render vertices of each texel
    b = bary[inside].astype(np.float32)
    del tri_id, bary
    n_tex = len(corner)
    acc = np.zeros((n_tex, 3), np.float32); wsum = np.zeros(n_tex, np.float32)
    # Two bands. The broad colour of a texel is the weighted mean of the views (smooth, no seams). Its fine
    # detail (pores, stubble, hairs) is taken from ONE view, the best one for that texel: averaging detail
    # from frames that never register to the pixel is what makes a baked texture look out of focus.
    iy, ix = np.nonzero(inside)
    detail = np.zeros((n_tex, 3), np.float32); best_w = np.zeros(n_tex, np.float32)
    sigma = a.size / 512.0                                                # where "broad" ends and "detail" begins, in texels

    def broad(values, valid):
        img = np.zeros((a.size, a.size, 3), np.float32); m = np.zeros((a.size, a.size), np.float32)
        img[iy[valid], ix[valid]] = values[valid]; m[iy[valid], ix[valid]] = 1
        k = int(sigma * 3) * 2 + 1
        low = cv2.GaussianBlur(img, (k, k), sigma) / np.maximum(cv2.GaussianBlur(m, (k, k), sigma), 1e-3)[..., None]
        return low[iy, ix]
    cap = cv2.VideoCapture(a.clip)
    n_clip = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    at = source.clip_frames(n_clip, cap.get(cv2.CAP_PROP_FPS))            # the clip's frame of each tracked frame
    pick = sorted(set(int(round(x)) for x in np.linspace(0, len(at) - 1, min(a.views, len(at)))))
    want = {}
    for k in pick:
        want.setdefault(at[k], k)
    shot, done = -1, 0
    while want and shot < max(want):
        okay, frame = cap.read()
        shot += 1
        if not okay:
            break
        if shot in want:
            k = want[shot]
            done += 1
            H, W = frame.shape[:2]
            s = H / h0
            posed, K = source.posed(k)
            z = posed[:, 2]
            px = np.stack([K[0, 0] * posed[:, 0] / z + K[0, 2], K[1, 1] * posed[:, 1] / z + K[1, 2]], 1) * s
            nrm = vertex_normals(posed, g.triangles)
            depth = depth_map(px, z, g.triangles, W, H, 0.5)
            x0, x1 = int(np.clip(px[:, 0].min(), 0, W - 2)), int(np.clip(px[:, 0].max(), 1, W - 1))
            y0, y1 = int(np.clip(px[:, 1].min(), 0, H - 2)), int(np.clip(px[:, 1].max(), 1, H - 1))
            # a frame blurred by the turn of the head counts for less: focus measure over the head's pixels
            focus = float(cv2.Laplacian(cv2.cvtColor(frame[y0:y1 + 1, x0:x1 + 1], cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())
            pv, nv = posed[src].astype(np.float32), nrm[src].astype(np.float32)
            col = np.zeros((n_tex, 3), np.float32); wgt = np.zeros(n_tex, np.float32)
            for c0 in range(0, n_tex, 1_500_000):                         # in pieces: a 4096 map has 14 million texels
                cs = slice(c0, c0 + 1_500_000)
                cb = b[cs][:, :, None]
                P = (pv[corner[cs]] * cb).sum(1)                          # texel points on the posed head
                N = (nv[corner[cs]] * cb).sum(1)
                N /= np.linalg.norm(N, axis=1, keepdims=True).clip(1e-9)
                cos = -(N * P).sum(1) / np.linalg.norm(P, axis=1)
                tx = (K[0, 0] * P[:, 0] / P[:, 2] + K[0, 2]) * s
                ty = (K[1, 1] * P[:, 1] / P[:, 2] + K[1, 2]) * s
                in_frame = (tx > 2) & (ty > 2) & (tx < W - 3) & (ty < H - 3)
                dx = np.clip((tx * 0.5).astype(int), 0, depth.shape[1] - 1); dy = np.clip((ty * 0.5).astype(int), 0, depth.shape[0] - 1)
                seen = in_frame & (P[:, 2] < depth[dy, dx] + 0.006)
                wgt[cs] = np.where(seen, np.clip((cos - 0.25) / 0.75, 0, 1) ** a.sharp, 0.0) * focus
                col[cs] = sample(frame, tx, ty)
            valid = wgt > 0
            if valid.any():
                fine = col - broad(col, valid)
                better = wgt > best_w
                detail[better] = fine[better]; best_w[better] = wgt[better]
                del fine
            acc += col * wgt[:, None]; wsum += wgt
            print(f"vista {done} de {len(want)} (quadro {k})", flush=True)
    tex = np.zeros((a.size, a.size, 3), np.uint8)
    got = wsum > 1e-4 * max(wsum.max(), 1e-9)
    vals = np.zeros_like(acc); vals[got] = acc[got] / wsum[got, None]
    vals[got] = (broad(vals, got) + detail)[got]
    tex[inside] = np.clip(vals, 0, 255).astype(np.uint8)
    hole = np.ones((a.size, a.size), np.uint8); hole[inside] = (~got).astype(np.uint8)
    # texels on the rim of what was seen caught the silhouette (background, shadow): they are filled in as well
    rim = cv2.dilate(hole, np.ones((7, 7), np.uint8))
    chart = np.zeros((a.size, a.size), np.uint8); chart[inside] = 1
    hole = np.where(chart > 0, rim, hole).astype(np.uint8)

    # what no frame saw (under the chin, behind the ears, the back of the head, chart gutters): grown from its surroundings
    small = cv2.resize(tex, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    small_hole = cv2.resize(hole, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_NEAREST)
    small_hole = cv2.dilate(small_hole, np.ones((3, 3), np.uint8))
    filled = cv2.inpaint(small, small_hole, 6, cv2.INPAINT_TELEA)
    # Far from anything seen, growing colours outwards only draws streaks: there the map goes to the plain colour
    # of the skin that was seen, so that it reads as "not filmed" and not as a smeared face.
    if (small_hole == 0).any():
        plain = np.median(small[small_hole == 0].reshape(-1, 3), axis=0)
        far = cv2.distanceTransform(small_hole, cv2.DIST_L2, 3)
        reach = a.size / 4 * 0.03
        t = np.clip((far - reach) / (2 * reach), 0, 1)[..., None]
        filled = (filled * (1 - t) + plain * t).astype(np.uint8)
    filled = cv2.resize(filled, (a.size, a.size), interpolation=cv2.INTER_CUBIC)
    tex[hole > 0] = filled[hole > 0]
    cv2.imwrite(a.out, tex)
    cv2.imwrite(str(Path(a.out).with_name(Path(a.out).stem + "_visto.png")), ((1 - hole) * 255).astype(np.uint8))
    print(f"textura {a.size}x{a.size}: {100 * got.mean():.1f}% dos texels da malha vistos por alguma camera; salvo em {a.out}")
    print("resultado " + json.dumps(dict(size=a.size, seen_pct=round(100 * float(got.mean()), 1), views=done, clip=Path(a.clip).name)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
