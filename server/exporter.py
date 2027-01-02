"""Exports of a clip avatar's tracking: the fitted head as a video, and as an animated mesh for Blender.

Both are made from what the avatar already holds, so nothing is predicted again:
  * avatar.gsa   rest_vertices: the head at the base frame (identity + that frame's expression), bind pose
  * takes/clipe.json   per frame, the expression against the base frame and the camera of the fit
A vertex of frame f is  rest + sum_k e[f, k] * expression_basis[active[k]],  and the camera puts it at
X = Rm p + T (x right, y down, z ahead),  pixel = (fx X_x / X_z + cx,  fy X_y / X_z + cy).
"""
from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

from geometry import vertex_normals
from gnmw import GNMHead

ROOT = Path(__file__).resolve().parent.parent
GREY = (128, 128, 128)                      # 50 % grey
BLUE = np.array([0.36, 0.57, 0.92])         # the mannequin blue of Google's GNM pictures


def _section(path: Path, name: str) -> np.ndarray:
    """One section of a GNMW container without reading the rest of the file."""
    with open(path, "rb") as f:
        _, _, hlen = struct.unpack("<III", f.read(12))
        header = json.loads(f.read(hlen).decode("utf-8"))
        s = next(x for x in header["sections"] if x["name"] == name)
        f.seek(12 + hlen + s["offset"])
        return np.frombuffer(f.read(s["byteLength"]), dtype=s["dtype"]).reshape(s["shape"])


def _meta(path: Path) -> dict:
    with open(path, "rb") as f:
        _, _, hlen = struct.unpack("<III", f.read(12))
        return json.loads(f.read(hlen).decode("utf-8"))["meta"]


def _eye_rotations(avatar: Path, clip: dict, frames: int):
    """[F, 2, 3, 3]: each eyeball's rotation against the head, as GNM Prediction fitted it; None when unknown.
    Avatars made before the take kept it are looked up in the fit they came from (gnm_prediction/...)."""
    from scipy.spatial.transform import Rotation
    if clip.get("eyes") and len(clip["eyes"]) == frames:
        return Rotation.from_rotvec(np.asarray(clip["eyes"], float).reshape(-1, 3)).as_matrix().reshape(frames, 2, 3, 3)
    try:
        src = json.loads((avatar / "meta.json").read_text(encoding="utf-8"))["fit"]["gnm"]["summary"]["input"]
    except Exception:
        return None
    src = Path(src)
    for cand in (ROOT / "gnm_prediction" / "out" / src.stem / "fit.npz", src.parent / "out" / "fit.npz"):
        try:
            if cand.is_file():
                with np.load(cand) as z:
                    R = z["studio.eye_R"].astype(np.float64)
                if abs(len(R) - frames) <= 2:
                    return np.concatenate([R, np.repeat(R[-1:], max(0, frames - len(R)), 0)])[:frames]
        except Exception:
            pass
    return None


def load_refine(avatar: Path, frames: int, vertices: int):
    """The refinement of this avatar's tracking against its clip (tools/refine_track.py), or None.
    Rm, T: the pose of each frame; offset [F, V, 3]: what to add to each vertex, head space; stats."""
    p = avatar / "refine.npz"
    if not p.is_file():
        return None
    try:
        z = np.load(p)
        if z["offset"].shape != (frames, vertices, 3):
            return None                                                  # made for another take of this avatar
        return dict(Rm=z["Rm"].astype(np.float64), T=z["T"].astype(np.float64), offset=z["offset"], px=z["px"],
                    stats=json.loads(str(z["stats"])))
    except Exception:
        return None


def load_track(g: GNMHead, avatar: Path, refined: bool = True) -> dict:
    """The tracking of a clip avatar. refined: with the refinement against the clip on top, when there is one."""
    track = _load_track(g, avatar)
    ref = load_refine(avatar, track["frames"], len(track["rest"])) if refined else None
    if ref:
        track.update(Rm=ref["Rm"], T=ref["T"], offset=ref["offset"], refine=ref["stats"])
    return track


def _load_track(g: GNMHead, avatar: Path) -> dict:
    take_path = avatar / "takes" / "clipe.json"
    if not take_path.is_file():
        raise ValueError("este avatar não veio de um clipe: não há tracking para exportar")
    take = json.loads(take_path.read_text(encoding="utf-8"))
    clip = take.get("clip")
    if not clip or not clip.get("cameras") or len(clip["cameras"][0]) < 29:
        raise ValueError("este avatar é de uma versão antiga do Studio e não tem o tracking do GNM Prediction. Crie-o de novo a partir do clipe.")
    active = np.asarray(take["active"], int)
    E = np.array([fr["e"] for fr in take["frames"]], np.float32)                       # [F, K]
    basis = (g.expression_basis_q[active].astype(np.float32) * g.expression_scales[active].astype(np.float32)[:, None])   # [K, 3V]
    cams = np.asarray(clip["cameras"], np.float64)
    eyes = _eye_rotations(avatar, clip, len(E))
    meta = _meta(avatar / "avatar.gsa")
    joints = g.bind_joints(np.asarray(meta.get("identity", []), float)) if meta.get("identity") else g.template_joints
    eye_sets = [(np.nonzero(g.skinning_weights[g.joint_names.index(n)] > 0.5)[0], joints[g.joint_names.index(n)]) for n in ("left_eye", "right_eye")]
    return dict(eyes=eyes, eye_sets=eye_sets, rest=_section(avatar / "avatar.gsa", "rest_vertices").astype(np.float32), E=E, basis=basis, fps=float(take["fps"]),
                width=int(clip["width"]), height=int(clip["height"]), Rm=cams[:, 13:22].reshape(-1, 3, 3), T=cams[:, 22:25],
                fx=cams[:, 25], fy=cams[:, 26], cx=cams[:, 27], cy=cams[:, 28], frames=len(E), name=take.get("name", avatar.name))


def frame_vertices(track: dict, f: int) -> np.ndarray:
    """The head of frame f in bind pose, eyeballs turned to the fitted gaze."""
    v = track["rest"] + (track["E"][f] @ track["basis"]).reshape(-1, 3)
    if track["eyes"] is not None:
        for k, (idx, centre) in enumerate(track["eye_sets"]):
            v[idx] = ((v[idx] - centre) @ track["eyes"][f, k].T + centre).astype(np.float32)
    if track.get("offset") is not None:                                  # the refinement against the clip
        v = v + track["offset"][f].astype(np.float32)
    return v


# Colours by material: the head is the mannequin blue, the eyes are eyes.
def material_colours(g: GNMHead) -> np.ndarray:
    """[materials, 3] linear-ish RGB in 0..1, indexed by g.material_id."""
    table = np.tile(BLUE, (len(g.material_names), 1))
    for name, rgb in (("scleras", (0.93, 0.93, 0.92)), ("irises", (0.16, 0.24, 0.42)), ("pupils", (0.02, 0.02, 0.03))):
        if name in g.material_names:
            table[g.material_names.index(name)] = rgb
    return table


def triangle_material(g: GNMHead) -> np.ndarray:
    """Material of each triangle: the one most of its corners have (the iris wins over the sclera at their seam)."""
    m = g.material_id[g.triangles]
    return np.where(m[:, 1] == m[:, 2], m[:, 1], m[:, 0]).astype(int)


# ---- tracking video ---------------------------------------------------------------------------------
def face_triangles(g: GNMHead) -> np.ndarray:
    """Indices of the triangles of the face alone: skin with a named region, so no scalp, nape, neck or ears' back,
    no eyeballs, teeth or tongue, and no lining of the mouth. The same mask the page draws over the clip."""
    keep = (g.component_id == 0) & (g.region_id != 255)
    return np.nonzero(keep[g.triangles].all(1))[0]


def render_frame(g: GNMHead, track: dict, f: int, supersample: int = 2, part: str = "head", plate=None, colour=None):
    """The fitted mesh of frame f in blue, seen by the camera of the fit. part: "head" (the whole head, with the
    eyes) or "face" (face_triangles: the mask of the face, open at the eyes and the mouth). plate: the clip's
    frame to draw it over, at any size with the fit's proportions; without one, 50 % grey at the fit's size.
    colour: (r, g, b) in 0..1 for the skin instead of the tracking blue (one colour per person of a shot).
    Returns a PIL image."""
    from PIL import Image, ImageDraw
    w, h, ss = track["width"], track["height"], supersample
    kx = ky = 1.0
    if plate is not None:
        kx, ky = plate.size[0] / w, plate.size[1] / h                                 # fitted pixels -> the clip's
        w, h = plate.size
        ss = 1 if max(w, h) > 3000 else ss
    verts = frame_vertices(track, f).astype(np.float64)
    X = verts @ track["Rm"][f].T + track["T"][f]
    z = np.maximum(X[:, 2], 1e-6)
    px = np.stack([(track["fx"][f] * X[:, 0] / z + track["cx"][f]) * kx, (track["fy"][f] * X[:, 1] / z + track["cy"][f]) * ky], 1) * ss
    n = vertex_normals(verts, g.triangles) @ track["Rm"][f].T                        # normals in the camera's axes
    which = face_triangles(g) if part == "face" else np.arange(len(g.triangles))
    tris = g.triangles[which]
    a, b, c = px[tris[:, 0]], px[tris[:, 1]], px[tris[:, 2]]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    lo, hi = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
    front = (area < 0) & (hi[:, 0] >= 0) & (hi[:, 1] >= 0) & (lo[:, 0] < w * ss) & (lo[:, 1] < h * ss) & (X[tris, 2].min(1) > 1e-3)
    idx = np.nonzero(front)[0]
    idx = idx[np.argsort(-X[tris[idx], 2].mean(1))]                                   # far to near
    # One shade per triangle, from the average of its three smooth normals: at this triangle size it reads
    # as smooth shading. Key light from above the camera, a little fill from the lens.
    tn = n[tris[idx]].mean(1)
    tn /= np.linalg.norm(tn, axis=1, keepdims=True).clip(1e-9)
    key = np.array([0.25, -0.55, -0.80]); key /= np.linalg.norm(key)
    lit = 0.20 + 0.62 * np.clip(tn @ key, 0, 1) + 0.18 * np.clip(-tn[:, 2], 0, 1)
    base = material_colours(g).copy()
    if colour is not None:
        base[0] = colour                                                 # material 0 is the skin
    rgb = np.clip(base[triangle_material(g)[which][idx]] * lit[:, None] * 1.12, 0, 1)
    rgb = (255 * rgb).astype(np.uint8)
    if plate is None:
        im = Image.new("RGB", (w * ss, h * ss), GREY)
        alpha = ()
    else:                                              # a layer of its own, clear in the mesh's blue so its edge stays clean
        im = Image.new("RGBA", (w * ss, h * ss), tuple(int(255 * v) for v in (BLUE if colour is None else colour)) + (0,))
        alpha = (255,)
    draw = ImageDraw.Draw(im)
    P = px[tris[idx]]
    for t in range(len(idx)):
        p = P[t]
        col = (int(rgb[t, 0]), int(rgb[t, 1]), int(rgb[t, 2])) + alpha
        draw.polygon([(p[0, 0], p[0, 1]), (p[1, 0], p[1, 1]), (p[2, 0], p[2, 1])], fill=col, outline=col)
    if ss > 1:
        im = im.resize((w, h), Image.LANCZOS)
    if plate is None:
        return im
    out = plate.convert("RGB")
    out.paste(im, (0, 0), im)
    return out


def clip_plates(track: dict, clip: Path, out_dir: Path) -> list[Path]:
    """The clip's own frame for each tracked frame, at the clip's full size (tools/clip_frames.py, in GNM
    Prediction's environment: the app's own Python has no video decoder)."""
    py = ROOT / ".venv-gnm" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if not py.is_file():
        raise ValueError("ler o clipe precisa do GNM Prediction instalado (Configurações)")
    shift = int((track.get("refine") or {}).get("frame_shift", 0) or 0)
    done = subprocess.run([str(py), str(ROOT / "tools" / "clip_frames.py"), str(clip), str(out_dir), "--frames", str(track["frames"]),
                           "--fps", str(track["fps"]), "--shift", str(shift)], capture_output=True, text=True,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    plates = sorted(out_dir.glob("*.jpg"))
    if done.returncode != 0 or len(plates) != track["frames"]:
        raise ValueError("não consegui ler os quadros do clipe: " + (done.stderr or done.stdout)[-300:])
    return plates


def group_tracking_video(g: GNMHead, tracks: list[dict], colours: list, out: Path, progress=lambda *_: None, part: str = "head",
                         clip: Path | None = None) -> Path:
    """The tracking of every person of a shot in one video, each mesh in its own colour: over the clip, or on
    50 % grey. tracks: one per person, of the same clip (same frames and size). Returns like tracking_video."""
    import shutil
    from PIL import Image
    first = tracks[0]
    frames_dir = out.with_suffix("")
    shutil.rmtree(frames_dir, ignore_errors=True)
    frames_dir.mkdir(parents=True)
    plates = None
    if clip is not None:
        progress("plate", 0, 0)
        plates = clip_plates(first, clip, frames_dir.parent / (frames_dir.name + "_clipe"))
    frames = min(t["frames"] for t in tracks)
    # Far people first, so a nearer head covers a farther one where they overlap.
    order = sorted(range(len(tracks)), key=lambda k: -float(np.median(tracks[k]["T"][:, 2])))
    for f in range(frames):
        progress("render", f, frames)
        picture = Image.open(plates[f]).convert("RGB") if plates else Image.new("RGB", (first["width"], first["height"]), GREY)
        for k in order:
            picture = render_frame(g, tracks[k], f, part=part, plate=picture, colour=colours[k])
        first["out_size"] = picture.size
        picture.save(frames_dir / f"{f:05d}.png", compress_level=1)
    if plates:
        shutil.rmtree(plates[0].parent, ignore_errors=True)
    progress("encode", 0, 0)
    return encode(frames_dir, out, first["fps"])


def tracking_video(g: GNMHead, track: dict, out: Path, progress=lambda *_: None, part: str = "head", clip: Path | None = None) -> Path:
    """Writes out (.mp4) and returns it; when no encoder is at hand, returns the folder of PNG frames instead.
    part: "head" or "face" (render_frame). clip: the avatar's clip, to draw the mesh over it at the clip's size."""
    import shutil
    from PIL import Image
    frames_dir = out.with_suffix("")
    shutil.rmtree(frames_dir, ignore_errors=True)
    frames_dir.mkdir(parents=True)
    plates = None
    if clip is not None:
        progress("plate", 0, 0)
        plates = clip_plates(track, clip, frames_dir.parent / (frames_dir.name + "_clipe"))
    for f in range(track["frames"]):
        progress("render", f, track["frames"])
        plate = Image.open(plates[f]) if plates else None
        if plate is not None:
            track["out_size"] = plate.size
        render_frame(g, track, f, part=part, plate=plate).save(frames_dir / f"{f:05d}.png", compress_level=1)
    if plates:
        shutil.rmtree(plates[0].parent, ignore_errors=True)
    progress("encode", 0, 0)
    return encode(frames_dir, out, track["fps"])


def encode(frames_dir: Path, out: Path, fps: float) -> Path:
    """Numbered pictures -> out (.mp4), with the encoder of GNM Prediction's environment (the Studio's own
    Python has none). Returns out and removes the pictures; without an encoder, returns the folder."""
    import shutil
    py = ROOT / ".venv-gnm" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    py = py if py.is_file() else Path(sys.executable)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = subprocess.run([str(py), str(ROOT / "tools" / "encode_video.py"), str(frames_dir), str(out), str(fps)],
                          capture_output=True, text=True)
    if done.returncode == 0 and out.is_file() and out.stat().st_size > 1000:
        shutil.rmtree(frames_dir, ignore_errors=True)
        return out
    return frames_dir


# ---- Blender (glTF 2.0 binary) ------------------------------------------------------------------------
def _reduce(track: dict, tolerance_m: float = 4e-6, most: int | None = None):
    """The clip's deformation as a few shape keys: D[f] = sum_k w[f, k] * target[k], exact to `tolerance_m`
    rms. D is everything that moves against the base frame in bind pose: the expression and the turning of
    the eyeballs. The keys are the principal directions of what this clip does, not GNM's 383 components
    (which would weigh 80 MB and say no more)."""
    if most is None:                                                    # a refined track also carries, frame by frame, the
        most = 96 if track.get("offset") is None else 192               # small corrections of the tracker's noise: more keys
    D = np.stack([frame_vertices(track, f) - track["rest"] for f in range(track["frames"])]).reshape(track["frames"], -1).astype(np.float32)
    G = (D @ D.T).astype(np.float64)                                    # [F, F]
    lam, U = np.linalg.eigh(G)
    lam, U = np.maximum(lam[::-1], 0), U[:, ::-1]
    left = np.sqrt(np.maximum(lam.sum() - np.cumsum(lam), 0) / (D.shape[0] * D.shape[1] / 3))   # rms per vertex if cut after k
    k = int(max(1, min(most, np.searchsorted(-left, -tolerance_m) + 1, (lam > lam[0] * 1e-12).sum())))
    S = np.sqrt(lam[:k])
    targets = ((U[:, :k] / S).T.astype(np.float32) @ D)                 # [k, 3V], orthonormal rows
    weights = U[:, :k] * S                                              # [F, k]
    return weights, targets.reshape(k, -1, 3), float(left[k - 1])


def write_glb(g: GNMHead, track: dict, path: Path) -> dict:
    """Head mesh + shape keys keyed per frame + head motion keyed per frame + the camera of the fit.

    glTF's camera looks down -Z with +Y up; the fit's looks down +Z with +Y down. With C = diag(1, -1, -1)
    the head's node is C [Rm | T] and the camera stays at the origin, so looking through it in Blender
    shows the head where it is in the clip.
    """
    from scipy.spatial.transform import Rotation
    F, fps = track["frames"], track["fps"]
    weights, targets, rms = _reduce(track)
    K = len(targets)
    # Blender's shape keys run from 0 to 1, so the weights are remapped there: v = rest + sum w t becomes
    # v = rest - sum(span t) + sum w01 (2 span t). The offset, - sum(span t), is a key of its own that stays at 1
    # on every frame ("GNM_base"), and the base of the mesh is the head at rest.
    # (Until the end of 2026 the base itself took up the offset: rest minus every key at once, a crumpled head
    # nobody sees. Blender keeps a file's normals relative to the faces of the base, and on that base they came
    # back wrong wherever it folds: black spikes along the lips and beside the nose. Signed weights, -1..1, were
    # tried too: Blender 5.3 widens the sliders but the animated mesh lands up to 2.8 mm off the tracked one.)
    span = np.maximum(np.abs(weights).max(0), 1e-12)
    w01 = np.concatenate([(weights / span + 1.0) * 0.5, np.ones((F, 1))], 1)
    base = track["rest"]
    targets = np.concatenate([targets * (2.0 * span)[:, None, None], -(targets * span[:, None, None]).sum(0)[None]], 0)
    K = len(targets)
    C = np.diag([1.0, -1.0, -1.0])
    Rg = np.einsum("ij,fjk->fik", C, track["Rm"]); Tg = track["T"] @ C.T
    quat = Rotation.from_matrix(Rg).as_quat()
    for f in range(1, F):                                               # no sign flips between neighbours
        if quat[f] @ quat[f - 1] < 0:
            quat[f] = -quat[f]
    normals = vertex_normals(track["rest"].astype(np.float64), g.triangles).astype(np.float32)
    blob, views, accessors = bytearray(), [], []

    def add(arr, ctype, kind, target=None, minmax=False):
        arr = np.ascontiguousarray(arr)
        while len(blob) % 4:
            blob.append(0)
        view = dict(buffer=0, byteOffset=len(blob), byteLength=arr.nbytes)
        if target:
            view["target"] = target
        views.append(view)
        blob.extend(arr.tobytes())
        acc = dict(bufferView=len(views) - 1, componentType=ctype, count=int(arr.shape[0]), type=kind)
        if minmax:
            flat = arr.reshape(arr.shape[0], -1)
            acc["min"], acc["max"] = [float(x) for x in flat.min(0)], [float(x) for x in flat.max(0)]
        accessors.append(acc)
        return len(accessors) - 1

    FLOAT, UINT = 5126, 5125
    a_pos = add(base.astype(np.float32), FLOAT, "VEC3", 34962, True)
    a_nrm = add(normals, FLOAT, "VEC3", 34962)
    tri_mat, colours = triangle_material(g), material_colours(g)
    used = [m for m in range(len(g.material_names)) if (tri_mat == m).any()]
    # one material per distinct colour: the blue head, and the three parts of the eyes
    groups: dict[tuple, list[int]] = {}
    for m in used:
        groups.setdefault(tuple(np.round(colours[m], 3)), []).append(m)
    prims, mats = [], []
    for rgb, members in groups.items():
        name = "GNM_azul" if np.allclose(rgb, np.round(BLUE, 3)) else "GNM_" + "_".join(g.material_names[m] for m in members)
        lin = [float(c) ** 2.2 for c in rgb]                            # glTF base colour is linear
        mats.append(dict(name=name, doubleSided=True, pbrMetallicRoughness=dict(baseColorFactor=[*lin, 1.0], metallicFactor=0.0,
                                                                              roughnessFactor=0.35 if "pupils" in name or "irises" in name else 0.55)))
        prims.append((add(g.triangles[np.isin(tri_mat, members)].astype(np.uint32).ravel(), UINT, "SCALAR", 34963), len(mats) - 1))
    a_tgt = [add(targets[k].astype(np.float32), FLOAT, "VEC3", 34962, True) for k in range(K)]
    a_time = add((np.arange(F) / fps).astype(np.float32), FLOAT, "SCALAR", None, True)
    a_tr = add(Tg.astype(np.float32), FLOAT, "VEC3")
    a_rot = add(quat.astype(np.float32), FLOAT, "VEC4")
    a_w = add(w01.astype(np.float32).ravel(), FLOAT, "SCALAR")
    fy = float(np.mean(track["fy"])); fx = float(np.mean(track["fx"]))
    w, h = track["width"], track["height"]
    names = [f"clipe_{k + 1:02d}" for k in range(K - 1)] + ["GNM_base"]        # GNM_base stays at 1: see above
    gltf = dict(
        asset=dict(version="2.0", generator="Facial by @bruxosdovfx (GNM Prediction tracking)"),
        scene=0, scenes=[dict(nodes=[0], extras=dict(fps=fps, width=w, height=h, frames=F))],
        nodes=[dict(name="GNM_tracking", children=[1, 2]),
               dict(name="GNM_head", mesh=0, translation=[float(x) for x in Tg[0]], rotation=[float(x) for x in quat[0]]),
               dict(name="GNM_camera", camera=0)],
        cameras=[dict(type="perspective", name="GNM_camera",
                      perspective=dict(yfov=float(2 * np.arctan(h / (2 * fy))), aspectRatio=float(w / h), znear=0.01, zfar=100.0))],
        materials=mats,
        meshes=[dict(name="GNM_head", weights=[float(x) for x in w01[0]], extras=dict(targetNames=names),
                     primitives=[dict(attributes=dict(POSITION=a_pos, NORMAL=a_nrm), indices=ind, material=mat,
                                      targets=[dict(POSITION=t) for t in a_tgt]) for ind, mat in prims])],
        animations=[dict(name="tracking",
                         samplers=[dict(input=a_time, output=a_tr, interpolation="LINEAR"),
                                   dict(input=a_time, output=a_rot, interpolation="LINEAR"),
                                   dict(input=a_time, output=a_w, interpolation="LINEAR")],
                         channels=[dict(sampler=0, target=dict(node=1, path="translation")),
                                   dict(sampler=1, target=dict(node=1, path="rotation")),
                                   dict(sampler=2, target=dict(node=1, path="weights"))])],
        buffers=[dict(byteLength=0)], bufferViews=views, accessors=accessors)
    while len(blob) % 4:
        blob.append(0)
    gltf["buffers"][0]["byteLength"] = len(blob)
    js = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    js += b" " * ((-len(js)) % 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(blob)))
        f.write(struct.pack("<II", len(js), 0x4E4F534A)); f.write(js)
        f.write(struct.pack("<II", len(blob), 0x004E4942)); f.write(bytes(blob))
    return dict(frames=F, fps=fps, shape_keys=K - 1, rms_mm=round(rms * 1000, 4), width=w, height=h, eyes=track["eyes"] is not None,
                focal_px=dict(x=round(fx, 1), y=round(fy, 1)), megabytes=round(path.stat().st_size / 1e6, 1))


BLENDER_SCRIPT = '''# Facial: abre o tracking do GNM Prediction no Blender, no enquadramento do clipe.
# Blender: aba Scripting > Open > este arquivo > Run Script.   Ou:  blender --python "este_arquivo.py"
import bpy

GLB = r"{glb}"
CLIP = r"{clip}"          # o clipe, para ficar de fundo na camera ("" = sem fundo)
FPS = {fps}
WIDTH, HEIGHT = {width}, {height}
ASPECT_X = {aspect_x}     # fy / fx da camera ajustada: com isto a horizontal bate ao pixel

scene = bpy.context.scene
scene.render.fps = max(1, round(FPS))
scene.render.fps_base = scene.render.fps / FPS
scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = WIDTH, HEIGHT, 100
scene.render.pixel_aspect_x, scene.render.pixel_aspect_y = ASPECT_X, 1.0

before = set(bpy.data.objects)
bpy.ops.import_scene.gltf(filepath=GLB)
new = [o for o in bpy.data.objects if o not in before]
head = next((o for o in new if o.type == "MESH"), None)
camera = next((o for o in new if o.type == "CAMERA"), None)

# a animacao inteira na linha do tempo
start, end = None, None
for o in new:
    for owner in (o, getattr(o.data, "shape_keys", None)):
        ad = getattr(owner, "animation_data", None) if owner else None
        if ad and ad.action:
            a, b = ad.action.frame_range
            start = a if start is None else min(start, a)
            end = b if end is None else max(end, b)
if start is not None:
    scene.frame_start, scene.frame_end = int(round(start)), int(round(end))
    scene.frame_set(scene.frame_start)

if camera:
    scene.camera = camera
    if CLIP:
        try:
            clip = bpy.data.movieclips.load(CLIP)
            clip.frame_start = scene.frame_start
            camera.data.show_background_images = True
            bg = camera.data.background_images.new()
            bg.source = "MOVIE_CLIP"
            bg.clip = clip
            bg.alpha = 1.0
            bg.display_depth = "BACK"
            bg.frame_method = "STRETCH"
        except Exception as e:
            print("fundo com o clipe nao aplicado:", e)
    for area in bpy.context.screen.areas:                      # olhar pela camera do ajuste
        if area.type == "VIEW_3D":
            area.spaces.active.region_3d.view_perspective = "CAMERA"

# fundo cinza 50% no render (128 em sRGB)
try:
    scene.view_settings.view_transform = "Standard"
    world = scene.world or bpy.data.worlds.new("GNM_cinza")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.2159, 0.2159, 0.2159, 1.0)
except Exception as e:
    print("fundo cinza nao aplicado:", e)

if head and head.data.shape_keys:
    print("GNM_head:", len(head.data.shape_keys.key_blocks) - 1, "shape keys, quadros", scene.frame_start, "a", scene.frame_end)
'''


BLENDER_MOVIE = '''
# a textura animada: o video no lugar da imagem do material, um quadro do video por quadro da cena
MOVIE = r"{movie}"
try:
    img = bpy.data.images.load(MOVIE)
    img.source = "MOVIE"
    for mat in bpy.data.materials:
        if not mat.name.startswith("GNM_textura_animada") or not mat.node_tree:
            continue
        for node in mat.node_tree.nodes:
            if node.type == "TEX_IMAGE":
                node.image = img
                node.image_user.frame_duration = {frames}
                node.image_user.frame_start = scene.frame_start
                node.image_user.frame_offset = 0
                node.image_user.use_auto_refresh = True
                node.extension = "EXTEND"
    # A textura ja traz a luz do clipe. Por isso entra como emissao: o que se ve e o video, sem a luz da cena
    # por cima (com o Principled e as luzes do Blender o rosto fica iluminado duas vezes, lavado, e os olhos cinza).
    # Para iluminar no Blender, troque para False.
    SEM_LUZ_DA_CENA = True
    if SEM_LUZ_DA_CENA:
        for mat in bpy.data.materials:
            if not mat.name.startswith("GNM_textura_animada") or not mat.node_tree:
                continue
            nt = mat.node_tree
            out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
            tex = next((n for n in nt.nodes if n.type == "TEX_IMAGE"), None)
            if out and tex:
                em = nt.nodes.new("ShaderNodeEmission")
                nt.links.new(tex.outputs["Color"], em.inputs["Color"])
                nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        scene.view_settings.view_transform = "Standard"
    print("textura animada:", MOVIE)
except Exception as e:
    print("textura animada nao aplicada:", e)
'''


def write_movie_script(track: dict, glb: Path, clip: Path | None, movie: Path, frames: int, path: Path) -> Path:
    """write_blender_script, and the animated texture's video wired into the head's material."""
    write_blender_script(track, glb, clip, path)
    with open(path, "a", encoding="utf-8") as f:
        f.write(BLENDER_MOVIE.format(movie=str(movie), frames=int(frames)))
    return path


def write_blender_script(track: dict, glb: Path, clip: Path | None, path: Path) -> Path:
    """A script that opens the .glb in Blender with the clip's frame rate and size, looks through the fitted
    camera, puts the clip behind it and makes the render background 50 % grey."""
    fx, fy = float(np.mean(track["fx"])), float(np.mean(track["fy"]))
    path.write_text(BLENDER_SCRIPT.format(glb=str(glb), clip=str(clip) if clip else "", fps=repr(float(track["fps"])),
                                          width=track["width"], height=track["height"], aspect_x=repr(round(fy / fx, 6))), encoding="utf-8")
    return path


# ---- skin texture on the exported mesh ---------------------------------------------------------------
# The animated texture (the page's "Exportar a textura animada") is one picture twice as wide as high: the skin in
# the left half, in GNM's own UV layout, and in the right half the eyeballs, the two rows of teeth with their gums
# and the tongue, each in a cell of its own. GNM gives those parts UV charts that lie over the face's, so they
# cannot share its square; with one cell each, a single video carries the whole head and a single material wears it.
# The same numbers are in the page (splatRenderer.js, ATLAS).
ATLAS_MU, ATLAS_MV = 0.006, 0.012


def atlas_uv(uv: np.ndarray, comp: np.ndarray) -> np.ndarray:
    """GNM UVs [n, 2] and each vertex's component -> UVs in the animated texture's layout (v up, like GNM's)."""
    out = uv.astype(np.float32).copy()
    skin = comp == 0
    out[skin, 0] = uv[skin, 0] * 0.5
    for c in range(1, 6):
        sel = comp == c
        col, row = (c - 1) % 2, (c - 1) // 2
        out[sel, 0] = 0.5 + col * 0.25 + ATLAS_MU + uv[sel, 0] * (0.25 - 2 * ATLAS_MU)
        out[sel, 1] = row / 3 + ATLAS_MV + uv[sel, 1] * (1 / 3 - 2 * ATLAS_MV)
    return out


def texture_glb(g: GNMHead, src: Path, texture: Path, out: Path, atlas: bool = False) -> dict:
    """Rewrites a .glb made by write_glb with a skin texture in GNM's UV layout (tools/bake_texture.py).

    GNM's UVs have seams, so the mesh is re-indexed to its 18 437 "render vertices" (positions, normals and
    every shape key follow). The skin gets the texture; eyes keep their colours; teeth, gums and tongue,
    which have UV charts of their own that the skin texture does not cover, get plain colours.
    """
    from gnmw import read_container
    _, uvs = read_container(ROOT / "models" / "gnm_head_uvs.bin")
    uv, source, uv_tris = uvs["vertex_uvs"].astype(np.float32), uvs["uv_source"].astype(int), uvs["uv_triangles"].astype(np.uint32)
    raw = src.read_bytes()
    jlen = struct.unpack_from("<I", raw, 12)[0]
    G = json.loads(raw[20:20 + jlen])
    bin0 = 20 + jlen + 8

    def read(i):
        a = G["accessors"][i]; v = G["bufferViews"][a["bufferView"]]
        n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        dt = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[a["componentType"]]
        return np.frombuffer(raw, dt, a["count"] * n, bin0 + v.get("byteOffset", 0)).reshape(a["count"], n)

    mesh = G["meshes"][0]
    prim0 = mesh["primitives"][0]
    base, normals = read(prim0["attributes"]["POSITION"]), read(prim0["attributes"]["NORMAL"])
    if len(base) != len(g.template):
        raise ValueError("este .glb não é uma malha GNM exportada pelo Studio (ou já foi texturizado)")
    targets = [read(t["POSITION"]) for t in prim0.get("targets", [])]
    anim = G["animations"][0]
    times, tr, quat, wts = (read(anim["samplers"][k][key]) for k, key in ((0, "input"), (0, "output"), (1, "output"), (2, "output")))

    blob, views, accessors = bytearray(), [], []

    def add(arr, ctype, kind, target=None, minmax=False):
        arr = np.ascontiguousarray(arr)
        while len(blob) % 4:
            blob.append(0)
        view = dict(buffer=0, byteOffset=len(blob), byteLength=arr.nbytes)
        if target:
            view["target"] = target
        views.append(view); blob.extend(arr.tobytes())
        acc = dict(bufferView=len(views) - 1, componentType=ctype, count=int(arr.shape[0]), type=kind)
        if minmax:
            flat = arr.reshape(arr.shape[0], -1)
            acc["min"], acc["max"] = [float(x) for x in flat.min(0)], [float(x) for x in flat.max(0)]
        accessors.append(acc)
        return len(accessors) - 1

    FLOAT, UINT = 5126, 5125
    a_pos = add(base[source].astype(np.float32), FLOAT, "VEC3", 34962, True)
    a_nrm = add(normals[source].astype(np.float32), FLOAT, "VEC3", 34962)
    if atlas:                                                             # the animated texture's layout: every part in the one picture
        uv = atlas_uv(uv, g.component_id[source])
    a_uv = add(np.stack([uv[:, 0], 1.0 - uv[:, 1]], 1).astype(np.float32), FLOAT, "VEC2", 34962)
    a_tgt = [add(t[source].astype(np.float32), FLOAT, "VEC3", 34962, True) for t in targets]
    # materials: textured skin, the eyes as they were, plain teeth and mouth
    tri_mat, tri_comp = triangle_material(g), g.component_id[g.triangles[:, 0]]
    names = g.material_names
    plain = {"scleras": (0.93, 0.93, 0.92), "irises": (0.16, 0.24, 0.42), "pupils": (0.02, 0.02, 0.03),
             "teeth": (0.86, 0.83, 0.76), "gums": (0.55, 0.27, 0.27), "tongue": (0.60, 0.30, 0.31)}
    mats, prims = [], []
    skin = tri_comp == 0
    if atlas:                                                             # one texture for the whole head; the eyes only shine more
        eyes = (tri_comp == 1) | (tri_comp == 2)
        skin = ~eyes
    mats.append(dict(name="GNM_textura_animada" if atlas else "GNM_pele", doubleSided=True,
                     pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0.0, roughnessFactor=0.6)))
    prims.append((add(uv_tris[skin].ravel(), UINT, "SCALAR", 34963), 0))
    if atlas:
        mats.append(dict(name="GNM_textura_animada_olhos", doubleSided=True,
                         pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0.0, roughnessFactor=0.3)))
        prims.append((add(uv_tris[eyes].ravel(), UINT, "SCALAR", 34963), 1))
        names = []                                                        # nothing left for the plain materials below
    for m, name in enumerate(names):
        sel = (~skin) & (tri_mat == m)
        if not sel.any():
            continue
        rgb = plain.get(name, (0.45, 0.22, 0.22))                        # anything else inside the mouth
        mats.append(dict(name=f"GNM_{name}", doubleSided=True,
                         pbrMetallicRoughness=dict(baseColorFactor=[*(float(c) ** 2.2 for c in rgb), 1.0], metallicFactor=0.0,
                                                   roughnessFactor=0.35 if name in ("irises", "pupils", "scleras", "teeth") else 0.6)))
        prims.append((add(uv_tris[sel].ravel(), UINT, "SCALAR", 34963), len(mats) - 1))
    a_time = add(times.astype(np.float32).ravel(), FLOAT, "SCALAR", None, True)
    a_tr, a_rot, a_w = add(tr.astype(np.float32), FLOAT, "VEC3"), add(quat.astype(np.float32), FLOAT, "VEC4"), add(wts.astype(np.float32).ravel(), FLOAT, "SCALAR")
    img = texture.read_bytes()
    while len(blob) % 4:
        blob.append(0)
    views.append(dict(buffer=0, byteOffset=len(blob), byteLength=len(img))); blob.extend(img)
    mime = "image/png" if texture.suffix.lower() == ".png" else "image/jpeg"
    G["images"] = [dict(bufferView=len(views) - 1, mimeType=mime, name="GNM_textura_animada" if atlas else "GNM_pele")]
    G["samplers"] = [dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)]
    G["textures"] = [dict(source=0, sampler=0)]
    G["materials"] = mats
    mesh["primitives"] = [dict(attributes=dict(POSITION=a_pos, NORMAL=a_nrm, TEXCOORD_0=a_uv), indices=ind, material=mat,
                               targets=[dict(POSITION=t) for t in a_tgt]) for ind, mat in prims]
    anim["samplers"] = [dict(input=a_time, output=a_tr, interpolation="LINEAR"), dict(input=a_time, output=a_rot, interpolation="LINEAR"),
                        dict(input=a_time, output=a_w, interpolation="LINEAR")]
    while len(blob) % 4:
        blob.append(0)
    G["buffers"], G["bufferViews"], G["accessors"] = [dict(byteLength=len(blob))], views, accessors
    js = json.dumps(G, separators=(",", ":")).encode("utf-8")
    js += b" " * ((-len(js)) % 4)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(blob)))
        f.write(struct.pack("<II", len(js), 0x4E4F534A)); f.write(js)
        f.write(struct.pack("<II", len(blob), 0x004E4942)); f.write(bytes(blob))
    return dict(vertices=int(len(source)), shape_keys=len(targets), frames=int(len(times)), megabytes=round(out.stat().st_size / 1e6, 1))
