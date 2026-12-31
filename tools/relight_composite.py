"""Puts a clean skin texture on a tracked shot, lit by the shot itself.

    python tools/relight_composite.py textured.glb plate.mp4 out.mp4 [--frames 0,27,53 --sheet sheet.jpg]

textured.glb: the Studio's Blender export with a skin texture (exporter.texture_glb). Three passes over the clip:

  1 Lock to the plate (tools/platelock.py). A tracked mesh trembles a pixel or two against the image from
    frame to frame, and skin painted on it trembles with it. A track already refined by the Studio
    (tools/refine_track.py) comes locked; this pass then finds almost nothing to do.
  2 Where the blood is, on the skin and not on the frame: found in every frame (pixels much redder than the skin
    around them), gathered in the texture's UV and smoothed over time. A mask decided again in every frame
    flickers at its edges; this one is fixed to the skin and only changes slowly.
  3 For every frame:
      A = the textured head through the shot's camera (clean skin, with whatever soft light the scan had)
      L = light of the shot = blur(plate) / blur(A), per colour, over clean skin only, so wounds do not tint it
      result = A * L over the plate, where there is blood (or on the whole face), feathered edge.
    Broad shading, light direction and colour of the scene are kept; the fine detail is the clean texture's.
"""
from __future__ import annotations

import argparse
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
import platelock  # noqa: E402
from platelock import gauss_time, sample  # noqa: E402
from geometry import vertex_normals  # noqa: E402
from gnmw import GNMHead, read_container  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def load_glb(path):
    raw = open(path, "rb").read()
    jl = struct.unpack_from("<I", raw, 12)[0]
    G = json.loads(raw[20:20 + jl]); b0 = 20 + jl + 8

    def acc(i):
        a = G["accessors"][i]; v = G["bufferViews"][a["bufferView"]]
        n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        return np.frombuffer(raw, {5126: np.float32, 5125: np.uint32}[a["componentType"]], a["count"] * n, b0 + v.get("byteOffset", 0)).reshape(a["count"], n)
    prims = G["meshes"][0]["primitives"]; p0 = prims[0]
    an = G["animations"][0]
    iv = G["bufferViews"][G["images"][0]["bufferView"]]
    cam = G["cameras"][0]["perspective"]
    return dict(base=acc(p0["attributes"]["POSITION"]).astype(np.float64), uv=acc(p0["attributes"]["TEXCOORD_0"]),
                targets=np.stack([acc(t["POSITION"]) for t in p0["targets"]]).astype(np.float64),
                tr=acc(an["samplers"][0]["output"]), quat=acc(an["samplers"][1]["output"]),
                weights=acc(an["samplers"][2]["output"]).reshape(len(acc(an["samplers"][0]["output"])), -1),
                skin_tris=acc(prims[0]["indices"]).reshape(-1, 3).astype(int),
                all_tris=np.concatenate([acc(p["indices"]).reshape(-1, 3) for p in prims]).astype(int),
                texture=cv2.imdecode(np.frombuffer(raw, np.uint8, iv["byteLength"], b0 + iv["byteOffset"]), cv2.IMREAD_COLOR),
                f=1 / np.tan(cam["yfov"] / 2), aspect=cam["aspectRatio"], fps=G["scenes"][0].get("extras", {}).get("fps", 24.0))


def quat_matrix(q):
    x, y, z, w = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rasterize(px, depth, tris, W, H):
    """Triangle seen at each pixel (-1 none) and its barycentric weights. Front faces painted far to near
    (larger depth is nearer); the weights are then worked out for all pixels at once."""
    a, b, c = px[tris[:, 0]], px[tris[:, 1]], px[tris[:, 2]]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    front = np.nonzero(area < -1e-9)[0]
    front = front[np.argsort(depth[tris[front]].mean(1))]
    ids = np.full((H, W), -1, np.float32)
    pts = np.round(px[tris[front]] * 16).astype(np.int32)
    for k, t in enumerate(front):
        cv2.fillConvexPoly(ids, pts[k], float(t), lineType=cv2.LINE_8, shift=4)
    tri_id = ids.astype(np.int32)
    bary = np.zeros((H, W, 3), np.float32)
    ys, xs = np.nonzero(tri_id >= 0)
    t = tri_id[ys, xs]
    X, Y = xs + 0.5, ys + 0.5
    w0 = ((b[t, 0] - X) * (c[t, 1] - Y) - (b[t, 1] - Y) * (c[t, 0] - X)) / area[t]
    w1 = ((c[t, 0] - X) * (a[t, 1] - Y) - (c[t, 1] - Y) * (a[t, 0] - X)) / area[t]
    w = np.clip(np.stack([w0, w1, 1 - w0 - w1], 1), 0, 1)
    bary[ys, xs] = w / w.sum(1, keepdims=True).clip(1e-9)
    return tri_id, bary


def lookup(tex, u, v):
    n, wide = len(u), 4096
    pad = (-n) % wide
    mx = np.concatenate([u * tex.shape[1] - 0.5, np.zeros(pad)]).astype(np.float32).reshape(-1, wide)
    my = np.concatenate([v * tex.shape[0] - 0.5, np.zeros(pad)]).astype(np.float32).reshape(-1, wide)
    return cv2.remap(tex, mx, my, cv2.INTER_CUBIC).reshape(-1, 3)[:n].astype(np.float32)


def blur(img, sigma):
    k = int(sigma * 3) * 2 + 1
    return cv2.GaussianBlur(img, (k, k), sigma)


def band(img, lo, hi):
    return blur(img, lo) - blur(img, hi)


def blur_wide(img, sigma):
    """A wide blur costs the same at a quarter of the size and looks the same."""
    if sigma < 6:
        return blur(img, sigma)
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    return cv2.resize(blur(small, sigma / 4), (w, h), interpolation=cv2.INTER_LINEAR)


def project(M, f, W, H):
    """The head of frame f in the camera (X) and on the image (px)."""
    vtx = M["base"] + np.tensordot(M["weights"][f], M["targets"], axes=1)
    X = vtx @ quat_matrix(M["quat"][f]).T + M["tr"][f]
    px = np.stack([((M["f"] / M["aspect"]) * X[:, 0] / -X[:, 2] + 1) / 2 * W, (1 - M["f"] * X[:, 1] / -X[:, 2]) / 2 * H], 1)
    return X, px


def lock_to_plate(M, plate_at, n, W, H, skin_v, fps, log=print, tick=lambda: None):
    """Screen positions of the mesh's vertices for every frame, without the tracker's tremble (pass 1 above)."""
    PX = np.zeros((n, len(M["base"]), 2), np.float32); VIS = np.zeros(PX.shape[:2], bool)
    for f in range(n):
        X, px = project(M, f, W, H)
        nrm = vertex_normals(X, M["all_tris"])
        cos = (nrm * -X).sum(1) / (np.linalg.norm(nrm, axis=1) * np.linalg.norm(X, axis=1)).clip(1e-9)
        PX[f] = px
        VIS[f] = skin_v & (cos > 0.35) & (px[:, 0] > 2) & (px[:, 0] < W - 3) & (px[:, 1] > 2) & (px[:, 1] < H - 3)
    Q, moved = platelock.lock(PX, VIS, plate_at, fps, log=log, tick=tick)
    if moved:
        log(f"malha presa à imagem: tremia {moved:.1f} px por quadro contra o movimento real da pele")
    return Q


def detect_blood(P, skin, sigma):
    """Pixels of skin much redder than the skin around them (float 0/1)."""
    red = P[..., 2] / (P[..., 1] + 4.0)
    local = blur_wide(red * skin, sigma * 2) / np.maximum(blur_wide(skin, sigma * 2), 1e-3)
    clean = skin * (red < local * 1.10 + 0.02)
    local = blur_wide(red * clean, sigma * 2) / np.maximum(blur_wide(clean, sigma * 2), 1e-3)   # again, against clean skin only
    return skin * (red >= local * 1.07 + 0.012)


def blood_on_skin(M, plate_at, n, W, H, Q, fps, sigma_frac=0.035, log=print, tick=lambda: None):
    """[n, S, S] in UV: how much each point of the skin is blood at each frame (pass 2 above)."""
    S = 512 if n <= 400 else 256
    flag = np.zeros((n, S, S), np.uint8); seen = np.zeros((n, S, S), np.uint8)
    n_skin = len(M["skin_tris"])
    for f in range(n):
        plate = plate_at(f)
        h, w = H // 2, W // 2
        P = cv2.resize(plate, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
        X, _ = project(M, f, W, H)
        tri_id, bary = rasterize(Q[f].astype(np.float64) * [w / W, h / H], X[:, 2], M["all_tris"], w, h)
        hit = (tri_id >= 0) & (tri_id < n_skin)
        if hit.any():
            t, b = tri_id[hit], bary[hit]
            uvp = (M["uv"][M["all_tris"][t]] * b[:, :, None]).sum(1)
            tx = np.clip((uvp[:, 0] * S).astype(int), 0, S - 1); ty = np.clip((uvp[:, 1] * S).astype(int), 0, S - 1)
            sigma = sigma_frac * max(8.0, np.sqrt(hit.sum()))
            bl = detect_blood(P, hit.astype(np.float32), sigma)[hit] > 0.5
            seen[f, ty, tx] = 1
            flag[f, ty[bl], tx[bl]] = 1
        tick()
    # over time: the share of the frames around this one, among those that saw the point, that called it blood
    st = 0.35 * fps
    num = gauss_time(flag, st); den = gauss_time(seen, st)
    frac = np.where(den > 0.05, num / np.maximum(den, 1e-3), 0.0)
    m = np.clip((frac - 0.15) / 0.30, 0, 1); m = m * m * (3 - 2 * m)
    # a hand passing in front hides the blood: where most of the blood expected around a point is not found in
    # this frame, the point is covered and the plate stays. Judged over a neighbourhood, so it does not flicker.
    su = S * 0.03
    gate = np.zeros((n, S, S), np.float32)
    for f in range(n):
        found = blur(flag[f].astype(np.float32), su); expect = blur(m[f] * seen[f], su)
        gate[f] = np.clip(found / np.maximum(expect, 1e-3) / 0.5, 0, 1)
    gate = gauss_time(gate, 0.04 * fps)
    out = m * gate
    for f in range(n):
        out[f] = blur(out[f], 0.8)
    log(f"sangue mapeado na pele: {100 * float((m.max(0) > 0.5).sum()) / max(1, int(seen.max(0).sum())):.0f}% da pele vista")
    return out


def face_weight(g):
    """1 on the skin of the face that can be replaced, 0 elsewhere. Scalp and neck are out; so are the lips:
    no tracked mesh follows them to the pixel as the mouth moves, and skin painted over a lip that is a few
    pixels off shows as a second lip that shifts from frame to frame. Around them the plate stays."""
    skin = g.component_id == 0
    named = skin & (g.region_id < len(g.region_names))
    w = named.astype(np.float32)
    names = list(g.region_names)
    lips = skin & np.isin(g.region_id, [names.index(k) for k in ("upper_lip", "lower_lip") if k in names])
    if lips.any():
        tris = g.triangles[np.all(skin[g.triangles], axis=1)]
        # the line where the lips meet: lip vertices that touch the lining of the mouth
        touch = np.zeros(len(skin), bool)
        mixed = tris[lips[tris].any(1) & (~named)[tris].any(1)]
        touch[mixed.ravel()] = True
        line = np.nonzero(touch & lips)[0]
        if len(line):
            T = g.template
            d = np.full(len(skin), np.inf)
            for i in range(0, len(line), 64):
                d = np.minimum(d, np.linalg.norm(T[:, None] - T[line[i:i + 64]][None], axis=2).min(1))
            unit = float(np.ptp(T[skin, 1]))                             # the head's height, whatever the units
            t = np.clip((d / unit - 0.030) / 0.022, 0, 1)                # out within ~1 cm of the lip line, back in by ~1.7 cm
            w *= t * t * (3 - 2 * t)
    return w


def pore_map(size=2048, seed=7):
    """Two fields of noise fixed to the skin (in UV), one per band of fine detail: the scan clip never has the
    pores of a close-up, so their amount is measured on the plate and this supplies the pattern."""
    rng = np.random.default_rng(seed)
    out = np.zeros((size, size, 3), np.float32)
    for c, (lo, hi) in enumerate(((0.8, 2.0), (2.0, 5.0))):
        n = band(rng.normal(0, 1, (size, size)).astype(np.float32), lo, hi)
        out[..., c] = n / n.std()
    return out


def frame_result(M, g_face, plate, f, px, blood_uv, sigma_frac=0.035, debug=False, only_blood=True, grain=0.7, detail=1.0):
    """px: where the vertices are on the image (locked to the plate); blood_uv: the blood on the skin at this frame."""
    H, W = plate.shape[:2]
    X, _ = project(M, f, W, H)
    tri_id, bary = rasterize(px.astype(np.float64), X[:, 2], M["all_tris"], W, H)
    n_skin = len(M["skin_tris"])
    hit_full = (tri_id >= 0) & (tri_id < n_skin)                         # skin in front (the skin primitive comes first)
    if not hit_full.any():
        return (plate, plate, plate[..., 0]) if debug else plate
    size = max(8.0, np.sqrt(hit_full.sum()))                             # about the width of the head in pixels
    sigma = sigma_frac * size
    # everything below happens around the head only
    ys, xs = np.nonzero(hit_full); pad = int(sigma * 6) + 16
    y0, y1, x0, x1 = max(0, ys.min() - pad), min(H, ys.max() + pad + 1), max(0, xs.min() - pad), min(W, xs.max() + pad + 1)
    hit = hit_full[y0:y1, x0:x1]; h, w = hit.shape
    t, b = tri_id[y0:y1, x0:x1][hit], bary[y0:y1, x0:x1][hit]
    corners = M["all_tris"][t]
    uvp = (M["uv"][corners] * b[:, :, None]).sum(1)
    face_w = (g_face[corners] * b).sum(1)                                # 1 on the face, 0 on scalp and neck
    A = np.zeros((h, w, 3), np.float32); A[hit] = lookup(M["texture"], uvp[:, 0], uvp[:, 1])
    pores = np.zeros((h, w, 3), np.float32)
    k_tex = M["pores"].shape[0] / max(M["texture"].shape[0], 1) * 2.0     # the pattern at about one texel of noise per pixel of plate
    pores[hit] = lookup(M["pores"], (uvp[:, 0] * k_tex) % 1.0, (uvp[:, 1] * k_tex) % 1.0)
    blood = np.zeros((h, w), np.float32)
    blood[hit] = sample(blood_uv, uvp * blood_uv.shape[0] - 0.5)[:, 0]
    # towards the contour the mesh and the real profile never agree to the pixel: there the plate stays
    nrm = vertex_normals(X, M["all_tris"])
    Np = (nrm[corners] * b[:, :, None]).sum(1); Pp = (X[corners] * b[:, :, None]).sum(1)
    cos = np.abs((Np * -Pp).sum(1)) / (np.linalg.norm(Np, axis=1) * np.linalg.norm(Pp, axis=1)).clip(1e-9)
    edge = np.clip((cos - 0.22) / 0.30, 0, 1); edge = edge * edge * (3 - 2 * edge)
    mask = np.zeros((h, w), np.float32); mask[hit] = face_w * edge
    P = plate[y0:y1, x0:x1].astype(np.float32)
    skin = hit.astype(np.float32)
    # the light is read on clean skin only: blood, and a margin around it, are left out
    near = np.clip(cv2.dilate(blood, np.ones((5, 5), np.uint8)) * 1.5, 0, 1)
    clean = cv2.erode(skin * (1 - near), np.ones((3, 3), np.uint8))
    num = blur_wide(P * clean[..., None], sigma); den = blur_wide(A * clean[..., None], sigma)
    L = num / np.maximum(den, 1e-2)
    have = np.clip((blur_wide(clean, sigma) - 0.02) / 0.06, 0, 1)        # where no clean skin is near, leave the plate
    out = A * L
    alpha = cv2.erode(mask, np.ones((5, 5), np.uint8))
    alpha = blur(alpha, max(1.5, 0.006 * size)) * have
    if only_blood:
        # Only what has to change is changed: the clean skin of the plate stays the plate's, with all its
        # definition; the textured skin goes in where there is blood, a little beyond its edge.
        grow = max(3, int(round(0.008 * size))) * 2 + 1
        patch = cv2.dilate(blood, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow)))
        alpha = alpha * np.clip(blur(patch, max(1.2, 0.004 * size)) * 1.6, 0, 1)
        lum = lambda im: im @ np.array([0.114, 0.587, 0.299], np.float32)
        Pl, Ol = lum(P), lum(out)
        inner = cv2.erode(clean, np.ones((9, 9), np.uint8))              # away from blood and contour, whose edges are not skin detail
        wide = sigma * 1.5

        def local_rms(im):                                               # how much detail the skin has around each pixel
            return np.sqrt(blur_wide(im * im * inner, wide) / np.maximum(blur_wide(inner, wide), 1e-3))
        gain = np.zeros((h, w), np.float32)
        for c, (lo, hi) in enumerate(((0.8, 2.0), (2.0, 5.0))):          # pores and stubble: as much as the plate's clean skin nearby has
            want, got = local_rms(band(Pl, lo, hi)), local_rms(band(Ol, lo, hi))
            gain += pores[..., c] * np.sqrt(np.maximum(want * want - got * got, 0.0))
        out = out * (1.0 + detail * gain / np.maximum(Ol, 6.0))[..., None]
        hp = P - blur(P, 0.8)                                            # and the camera's grain, new on every frame
        std = np.sqrt((hp * hp * inner[..., None]).sum((0, 1)) / max(float(inner.sum()), 1.0))
        rng = np.random.default_rng(1000 + f)
        out = out + rng.normal(0, 1, (h, w, 1)).astype(np.float32) * grain * std
    comp = plate.copy()
    comp[y0:y1, x0:x1] = np.clip(P * (1 - alpha[..., None]) + out * alpha[..., None], 0, 255).astype(np.uint8)
    if debug:
        full = lambda im: cv2.copyMakeBorder(im, y0, H - y1, x0, W - x1, cv2.BORDER_CONSTANT)
        return comp, full(np.clip(A, 0, 255).astype(np.uint8)), full((alpha * 255).astype(np.uint8))
    return comp


class Writer:
    """MP4 of the result. With ffmpeg on the PATH: H.264 at a quality that keeps film grain and pores.
    Without it: what this OpenCV can write (H.264 if it has it, MPEG-4 otherwise), which is softer."""

    def __init__(self, out, fps, width, height):
        self.proc, self.cv = None, None
        ff = shutil.which("ffmpeg")
        if ff:
            try:
                self.proc = subprocess.Popen(
                    [ff, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", f"{fps:.6f}",
                     "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "10", "-tune", "grain", "-pix_fmt", "yuv420p", str(out)],
                    stdin=subprocess.PIPE)
                return
            except OSError:
                self.proc = None
        for codec in ("avc1", "mp4v"):
            self.cv = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*codec), fps, (width, height))
            if self.cv.isOpened():
                break

    def write(self, frame):
        if self.proc is not None:
            self.proc.stdin.write(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).tobytes())
        else:
            self.cv.write(frame)

    def release(self):
        if self.proc is not None:
            self.proc.stdin.close(); self.proc.wait()
        else:
            self.cv.release()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("glb"); ap.add_argument("plate"); ap.add_argument("out")
    ap.add_argument("--frames", default=None); ap.add_argument("--sheet", default=None)
    ap.add_argument("--whole-face", action="store_true", help="replace the skin of the whole face, not only where there is blood")
    ap.add_argument("--png", default=None, help="folder for the result as a lossless PNG sequence, next to the video")
    ap.add_argument("--no-lock", action="store_true", help="leave the mesh as tracked (do not take its fast motion from the plate)")
    ap.add_argument("--dump", default=None, help="save the locked positions and the blood map (npz), to inspect")
    a = ap.parse_args()
    M = load_glb(a.glb)
    M["pores"] = pore_map()
    g = GNMHead(ROOT / "models" / "gnm_head_web.bin")
    _, uvs = read_container(ROOT / "models" / "gnm_head_uvs.bin")
    src = uvs["uv_source"].astype(int)
    g_face = face_weight(g)[src]
    cap = cv2.VideoCapture(a.plate)
    plate_fps = cap.get(cv2.CAP_PROP_FPS) or M["fps"]
    n_plate = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = len(M["tr"])
    # frame f of the mesh is at time f / fps: the plate's frame at that time (the two can have different rates)
    at = [min(n_plate - 1, int(round(f / M["fps"] * plate_fps))) for f in range(n)]
    state = dict(cap=cap, pos=-1, frame=None)

    def plate_at(f):                                                     # frames are asked for in order, three times over
        if at[f] < state["pos"]:
            state["cap"].release(); state.update(cap=cv2.VideoCapture(a.plate), pos=-1, frame=None)
        while state["pos"] < at[f]:
            ok, got = state["cap"].read()
            state["pos"] += 1
            if ok:
                state["frame"] = got
        return state["frame"]

    done = [0]

    def tick():
        done[0] += 1
        print(f"passo {done[0]} de {3 * n}", flush=True)

    skin_v = (g.component_id == 0)[src]
    note = lambda text: print(text, flush=True)
    if a.no_lock:
        Q = np.stack([project(M, f, W, H)[1] for f in range(n)]).astype(np.float32); done[0] += n
    else:
        Q = lock_to_plate(M, plate_at, n, W, H, skin_v, M["fps"], note, tick)
    blood_uv = blood_on_skin(M, plate_at, n, W, H, Q, M["fps"], log=note, tick=tick)
    if a.dump:
        np.savez_compressed(a.dump, Q=Q, blood=(blood_uv * 255).astype(np.uint8))
    if a.frames:
        tiles = []
        for f in (int(x) for x in a.frames.split(",")):
            comp, A, alpha = frame_result(M, g_face, plate_at(f), f, Q[f], blood_uv[f], debug=True, only_blood=not a.whole_face)
            tiles.append(np.concatenate([plate_at(f), comp], 1))
            print("quadro", f, flush=True)
        cv2.imwrite(a.sheet or a.out, np.concatenate(tiles, 0))
        return 0
    writer = None
    if a.png:
        Path(a.png).mkdir(parents=True, exist_ok=True)
    for f in range(n):
        plate = plate_at(f)
        if plate is None:
            break
        comp = frame_result(M, g_face, plate, f, Q[f], blood_uv[f], only_blood=not a.whole_face)
        if writer is None:
            writer = Writer(a.out, M["fps"], comp.shape[1], comp.shape[0])
        writer.write(comp)
        if a.png:                                                    # video codecs smooth pores away; this keeps every pixel
            cv2.imwrite(str(Path(a.png) / f"quadro_{f + 1:04d}.png"), comp, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        tick()
    if writer is not None:
        writer.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
