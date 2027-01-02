"""Fits Google's GNM Head to a photo or a clip with GNM Prediction and saves the result.

    .venv-gnm\\Scripts\\python tools\\gnm_fit.py --input clip.mp4 [--glr vit_large|edge_xxs] [--max-frames 300]
    .venv-gnm\\Scripts\\python tools\\gnm_fit.py --frames pasta_com_quadros --out saida [--steps 0.3] [--no-overlay]

Facial calls the second form: the frames of a clip as numbered pictures, treated as one video.

It runs the released pipeline exactly as google/gnm's own examples do
(gnm/prediction/examples/fit_gnm_to_image.py and fit_gnm_to_video.py):

    GLR  dense landmarks, 729 points with per-point uncertainty
    GMR  one-pass estimate of identity, expression, joint rotations, translation
    Fitter  JAX optimiser: landmark reprojection, priors, anatomical constraints,
            one identity shared by every frame of a clip

and writes into <out>/<input name>/ :

    fit.npz        every array of the fitted parameters and of the observations (see keys.txt)
    summary.json   shapes, frame count, reprojection residual in pixels
    overlay.mp4    (or overlay.jpg) the frames with predicted landmarks and the fitted ones

Needs Python 3.12+ and the google-gnm package with its [predict] extra; the Configurações tab of the Studio installs both.
Checkpoints download on first use from huggingface.co/google (glr-v4, gmr-v4, gnm-v4).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np


def collect(obj, prefix: str, out: dict, depth: int = 0) -> None:
    """Walks dataclasses / dicts / sequences and gathers every array under a dotted name."""
    if obj is None or depth > 6:
        return
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            try:
                collect(getattr(obj, f.name), f"{prefix}.{f.name}" if prefix else f.name, out, depth + 1)
            except Exception:
                pass
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            collect(v, f"{prefix}.{k}", out, depth + 1)
        return
    if isinstance(obj, (str, bytes, bool, int, float)):
        return
    try:
        a = np.asarray(obj)
    except Exception:
        return
    if a.dtype == object or a.size == 0:
        return
    if a.dtype.kind == "f":
        a = a.astype(np.float32)
    out[prefix] = a


def _flat(x, frames: int, tail: int) -> np.ndarray:
    """(P, F, U, *tail) or anything that broadcasts to it -> (F, *tail), float32."""
    a = np.asarray(x, np.float32)
    a = a.reshape((-1,) + a.shape[a.ndim - tail:])
    if a.shape[0] == 1 and frames > 1:
        a = np.repeat(a, frames, 0)
    return a[:frames]


def _kabsch(a: np.ndarray, b: np.ndarray):
    """Rotation R and translation t with  b = a R^T + t  (least squares), and the worst leftover."""
    ca, cb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    t = cb - ca @ R.T
    return R, t, float(np.abs(a @ R.T + t - b).max())


def export_for_studio(fwd, fitted, observations, gnm_np, landmark_model, frames: np.ndarray) -> dict:
    """What Facial needs, computed with GNM Prediction's own forward pass.

    The Studio keeps the avatar in bind pose and asks, per frame, "where does the camera put a point p of
    the bind-pose head?". For the vertices that follow the head joint alone that is one rigid motion,
    X = Rm p + T in the camera's axes, read off here by comparing the posed mesh with the bind-pose one,
    so no convention about joints or cameras has to be repeated on the other side.
    """
    F = len(frames)
    out: dict[str, np.ndarray] = {}
    gout, cam = fwd.gnm_output, fwd.camera
    posed = _flat(gout.vertices, F, 2).astype(np.float64)
    bind = _flat(gout.just_expression_vertices, F, 2).astype(np.float64)
    W2C = _flat(cam.world_to_camera_matrix, F, 2).astype(np.float64)
    K = _flat(cam.intrinsic_matrix, F, 2).astype(np.float64)
    weights = np.asarray(gnm_np.skinning_weights, np.float64)
    if weights.shape[0] != 4:
        weights = weights.T
    names = [str(n) for n in np.asarray(gnm_np.joint_names).tolist()]
    head_v = np.nonzero(weights[names.index("head")] > 0.999)[0]
    Rm, T, left = np.zeros((F, 3, 3)), np.zeros((F, 3)), 0.0
    eyes = np.zeros((F, 2, 3, 3))
    eye_v = [np.nonzero(weights[names.index(n)] > 0.999)[0] for n in ("left_eye", "right_eye")]
    for f in range(F):
        Rh, th, e = _kabsch(bind[f, head_v], posed[f, head_v])
        left = max(left, e)
        Rc, tc = W2C[f, :3, :3], W2C[f, :3, 3]
        Rm[f], T[f] = Rc @ Rh, Rc @ th + tc
        for k, ev in enumerate(eye_v):                                   # eyeball against the head: the gaze
            Re, _, _ = _kabsch(bind[f, ev], posed[f, ev])
            eyes[f, k] = Rh.T @ Re
    out["studio.head_R"], out["studio.head_T"] = Rm.astype(np.float32), T.astype(np.float32)
    out["studio.eye_R"] = eyes.astype(np.float32)
    out["studio.K"] = K.astype(np.float32)
    out["studio.rigid_leftover_m"] = np.float32(left)
    out["studio.size"] = np.array([frames.shape[2], frames.shape[1]], np.int32)
    g = fitted.gnm
    out["studio.identity"] = _flat(g.identity.value, 1, 1)[0]
    out["studio.expression"] = _flat(g.expression.value, F, 1)
    out["studio.rotations"] = _flat(g.rotations.value, F, 2)
    out["studio.translation"] = _flat(g.translation.value, F, 1)
    # a sample of head vertices as GNM Prediction itself projects them: the Studio repeats the
    # projection with its own copy of the model and must land on the same pixels
    pick = head_v[:: max(1, len(head_v) // 1500)]
    Xc = np.einsum("fij,fvj->fvi", W2C[:, :3, :3], posed[:, pick]) + W2C[:, None, :3, 3]
    uv = np.einsum("fij,fvj->fvi", K, Xc)
    out["studio.check_vertices"] = pick.astype(np.int32)
    out["studio.check_px"] = (uv[..., :2] / uv[..., 2:3]).astype(np.float32)
    lm = observations.landmarks
    pts = _flat(lm.points, F, 2)
    out["studio.landmarks"] = pts
    out["studio.landmark_weights"] = _flat(lm.weights, F, 1)
    try:
        idx = np.asarray(landmark_model.decoder.metadata.landmark_indices, np.int32)
        if len(idx) == pts.shape[1]:
            out["studio.landmark_vertices"] = idx
    except Exception:
        pass
    try:
        out["studio.fitted_2d"] = _flat(fwd.landmarks_2d, F, 2)
    except Exception:
        pass
    return out


def _clip_fps(path):
    """Frames per second of a clip, or None for a picture."""
    try:
        import cv2
        fps = cv2.VideoCapture(str(path)).get(cv2.CAP_PROP_FPS)
        return float(fps) if fps and fps > 0 and Path(path).suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp") else None
    except Exception:
        return None


def _fitter_device() -> str:
    """Where the optimiser (JAX) runs. On Windows JAX has no GPU build, so this is the CPU."""
    try:
        import jax
        return f"jax {jax.default_backend()}"
    except Exception:
        return "jax"


PERSON_COLOURS = ["#4f8ff7", "#f79a3a", "#3ecf7a", "#a070f0", "#f06aa8", "#e0c93a", "#f0564a", "#3ac8d8", "#9ad03a",
                  "#c08a5a", "#7a8cf0", "#e07ad0"]


def _iou(a, b) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    w = min(ax0 + aw, bx0 + bw) - max(ax0, bx0)
    h = min(ay0 + ah, by0 + bh) - max(ay0, by0)
    inter = max(0.0, w) * max(0.0, h)
    return inter / max(aw * ah + bw * bh - inter, 1e-9)


def group_people(per_sample: dict, max_faces: int) -> list[dict]:
    """Joins the faces found in a few frames of the clip into people. per_sample: {frame: [(box xywh, confidence)]},
    the boxes tight around each face. A face continues the person whose last box it overlaps most (or whose centre it
    is nearest, within a face's size); otherwise it starts a new person. Someone seen in too few of the frames is
    dropped (a false face, or a passer-by). Returns the people from left to right: [{boxes: {frame: xywh}, ...}]."""
    people: list[dict] = []
    for frame in sorted(per_sample):
        taken = set()
        for box, conf in sorted(per_sample[frame], key=lambda f: -f[1]):
            cx, cy, size = box[0] + box[2] / 2, box[1] + box[3] / 2, max(box[2], box[3])
            best, best_score = None, 0.0
            for k, person in enumerate(people):
                if k in taken:
                    continue
                last = person["last"]
                score = _iou(box, last)
                if score <= 0:
                    d = ((cx - last[0] - last[2] / 2) ** 2 + (cy - last[1] - last[3] / 2) ** 2) ** 0.5
                    ratio = size / max(last[2], last[3], 1e-6)
                    score = 0.05 * max(0.0, 1 - d / size) if d < size and 0.5 < ratio < 2.0 else 0.0
                if score > best_score:
                    best, best_score = k, score
            if best is None:
                people.append(dict(boxes={}, conf=[], last=box))
                best = len(people) - 1
            taken.add(best)
            people[best]["boxes"][int(frame)] = [float(v) for v in box]
            people[best]["conf"].append(float(conf))
            people[best]["last"] = box
    need = 1 if len(per_sample) < 3 else max(2, int(round(0.4 * len(per_sample))))
    people = [q for q in people if len(q["boxes"]) >= need]
    people.sort(key=lambda q: -len(q["boxes"]) * float(np.median([b[2] * b[3] for b in q["boxes"].values()])))
    people = people[:max_faces]
    people.sort(key=lambda q: float(np.median([b[0] + b[2] / 2 for b in q["boxes"].values()])))
    return people


def find_faces(frames: np.ndarray, landmark_model, detector_module, out_dir: Path, args) -> int:
    """--faces: every face of the clip. Google's sliding-window detector gives the windows where a face is (all of
    them, not only the best); GLR then puts its landmarks on each, and the box around those landmarks is the face.
    Done on a few frames spread over the clip and joined into people (group_people). Writes faces.json and a
    picture of each person."""
    import PIL.Image
    sizes = dict(roi_size_ratios=tuple(float(x) for x in args.face_sizes.split(","))) if args.face_sizes else {}
    finder = detector_module.SlidingWindowDetector(model=landmark_model, top_k=None, **sizes)
    F, H, W = frames.shape[:3]
    picks = sorted({int(round(v)) for v in np.linspace(0, F - 1, min(F, 8))})
    per_sample: dict[int, list] = {}
    for n, f in enumerate(picks):
        print(f"Procurando rostos: quadro {n + 1}/{len(picks)}", flush=True)
        found = []
        for window in finder.predict_from_image(frames[f]):
            pred = landmark_model.predict_from_image(frames[f], roi=landmark_model.roi_from_box(window), refinement_steps=1)
            pts = np.asarray(pred.image_coordinates[0], np.float32).reshape(-1, 2)
            pts = pts[np.isfinite(pts).all(1)]
            if len(pts) < 20:
                continue
            x0, y0 = pts.min(0)
            x1, y1 = pts.max(0)
            if min(x1 - x0, y1 - y0) < 16 or x1 < 0 or y1 < 0 or x0 > W or y0 > H:
                continue
            sig = pred.normalized_sigmas
            conf = float(window.confidence) if sig is None else 1.0 / (1.0 + max(float(np.mean(np.asarray(sig)[0])), 0.0))
            found.append(([float(x0), float(y0), float(x1 - x0), float(y1 - y0)], conf))
        kept = []                                          # two windows on the same face: keep the surer one
        for box, conf in sorted(found, key=lambda t: -t[1]):
            if all(_iou(box, other) < 0.35 for other, _ in kept):
                kept.append((box, conf))
        best = max((c for _, c in kept), default=0.0)
        per_sample[f] = [(b, c) for b, c in kept if c >= 0.6 * best]
    people = group_people(per_sample, args.max_faces)
    out = []
    for k, person in enumerate(people):
        f0 = min(person["boxes"])
        x, y, w, h = person["boxes"][f0]
        side = 1.9 * max(w, h)
        cx, cy = x + w / 2, y + h / 2 - 0.08 * side
        crop = [int(max(0, cx - side / 2)), int(max(0, cy - side / 2)), int(min(W, cx + side / 2)), int(min(H, cy + side / 2))]
        name = f"face_{k + 1}.jpg"
        im = PIL.Image.fromarray(frames[f0][crop[1]:crop[3], crop[0]:crop[2]])
        im.thumbnail((360, 360))
        im.save(out_dir / name, quality=90)
        out.append(dict(id=k + 1, label=f"P{k + 1}", colour=PERSON_COLOURS[k % len(PERSON_COLOURS)], picture=name,
                        seen=len(person["boxes"]), confidence=round(float(np.median(person["conf"])), 3),
                        boxes={str(f): b for f, b in sorted(person["boxes"].items())}))
    (out_dir / "faces.json").write_text(json.dumps(dict(frames=int(F), width=int(W), height=int(H), samples=picks, people=out), indent=1))
    print(f"{len(out)} rosto(s) encontrados", flush=True)
    return 0


def person_boxes(path: str, person: int, frames: int, width: int, height: int, box_class):
    """For every frame, where the chosen person of a faces.json is expected: the box of the nearest frame in which
    they were seen, a little larger than the face. The tracker starts from it, and comes back to it if it loses
    the face, so it follows this person and not whoever is most evident."""
    data = json.loads(Path(path).read_text())
    who = next((q for q in data["people"] if q["id"] == person), None)
    if who is None:
        raise SystemExit(f"Pessoa {person} nao esta em {path}")
    kx, ky = width / data["width"], height / data["height"]
    seen = sorted((int(f), b) for f, b in who["boxes"].items())
    out = []
    for f in range(frames):
        src_f = f * (data["frames"] - 1) / max(frames - 1, 1)
        x, y, w, h = min(seen, key=lambda t: abs(t[0] - src_f))[1]
        side = 1.5 * max(w * kx, h * ky)
        cx, cy = (x + w / 2) * kx, (y + h / 2) * ky
        out.append((box_class(top_left=np.array([cx - side / 2, cy - side / 2], np.float32),
                              size=np.array([side, side], np.float32), confidence=1.0),))
    return tuple(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--input", default=None, help="photo (.jpg .png .webp) or clip (.mp4 .mov .avi .mkv)")
    ap.add_argument("--frames", default=None, help="folder of pictures that are the frames of one clip, in name order")
    ap.add_argument("--steps", type=float, default=1.0,
                    help="multiplies the optimiser's step count (1 = Google's preset, 2000 per stage)")
    ap.add_argument("--no-overlay", action="store_true")
    ap.add_argument("--max-side", type=int, default=0,
                    help="shrink the input so its longer side is at most this (a 4K clip does not fit in memory otherwise)")
    ap.add_argument("--target-frames", type=int, default=0,
                    help="for a clip: fit every n-th frame so that about this many are used (0 = all of them)")
    ap.add_argument("--refine", type=int, default=1,
                    help="times GLR looks again at each frame with the crop re-centred on what it found "
                         "(1 = Google's video example; 2 or 3 can help a hard pose, each costs one more pass)")
    ap.add_argument("--face-sizes", default=None,
                    help="window sizes the face search tries, as fractions of the frame's short side, e.g. "
                         "0.25,0.4,0.6,0.85 for a small face in a wide shot (default: Google's 0.75,1.0,1.25)")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "gnm_prediction" / "out"))
    ap.add_argument("--glr", default="vit_large", choices=["vit_large", "edge_xxs"],
                    help="landmark model: vit_large is the accurate one (1.6 GB), edge_xxs the light one (33 MB)")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--scale", type=float, default=1.0, help="resize factor applied to the input before fitting")
    ap.add_argument("--accelerator", default="auto", choices=["auto", "cpu", "gpu"],
                    help="LiteRT backend for GLR and GMR; auto = GPU when it starts, else CPU")
    ap.add_argument("--faces", action="store_true",
                    help="only find the faces of the clip: writes faces.json and a picture of each person, fits nothing")
    ap.add_argument("--max-faces", type=int, default=9, help="with --faces: at most this many people")
    ap.add_argument("--person-file", default=None, help="a faces.json written by --faces")
    ap.add_argument("--person", type=int, default=0,
                    help="with --person-file: follow and fit this person (1 = P1) instead of the most evident face")
    args = ap.parse_args()

    stride = 1
    if (args.input is None) == (args.frames is None):
        print("Use --input OU --frames.")
        return 2
    src = Path(args.input or args.frames)
    if not src.exists():
        print(f"Nao encontrado: {src}")
        return 2
    out_dir = Path(args.out) / src.stem if args.input else Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    from gnm.prediction import gnm_loader
    from gnm.prediction.fitter import collection as collection_module
    from gnm.prediction.fitter import first_order_fitter, forward
    from gnm.prediction.fitter import parameters as parameters_module
    from gnm.prediction.fitter import sample_data_loader
    from gnm.prediction.fitter.losses import face_losses
    from gnm.prediction.fitter.processors import box as box_processor
    from gnm.prediction.fitter.processors import gmr as gmr_processor
    from gnm.prediction.fitter.processors import intrinsics, landmark_weights
    from gnm.prediction.fitter.processors import landmarks as landmarks_processor
    from gnm.prediction.fitter.processors import pipeline as pipeline_module
    from gnm.prediction.fitter.processors import pnp_initializer
    from gnm.prediction.fitter.scenarios import collection_builder, presets, scenario
    from gnm.prediction.models import catalog
    from gnm.prediction.predictors import gmr, landmarks
    from gnm.prediction.predictors.detectors import iterative_detector, sliding_window_detector
    from gnm.prediction.predictors.trackers import landmark_tracker
    from gnm.shape import gnm_jax, gnm_numpy

    if args.frames:
        import PIL.Image, PIL.ImageOps
        from gnm.prediction.fitter.processors import image_io
        names = sorted(p for p in src.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp"))
        if args.max_frames:
            names = names[:args.max_frames]
        if not names:
            print(f"Nenhuma imagem em {src}")
            return 2
        loaded = [np.asarray(PIL.ImageOps.exif_transpose(PIL.Image.open(p)).convert("RGB"), np.uint8) for p in names]
        is_video = len(loaded) > 1
        frames = np.stack(loaded)
        the_scenario = scenario.Scenario.SINGLE_PERSON_VIDEO if is_video else scenario.Scenario.SINGLE_PERSON_IMAGE
        image_processor = image_io.ImageProcessor.from_images(loaded)
    else:
        if args.max_side:
            import cv2
            cap = cv2.VideoCapture(str(src))
            side = max(cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            if not side:
                first = cv2.imread(str(src))
                side = max(first.shape[:2]) if first is not None else 0
            if side > args.max_side:
                args.scale = (args.scale or 1.0) * args.max_side / side
        sample = sample_data_loader.load_sample(str(src), scale=args.scale, max_frames=args.max_frames)
        the_scenario, image_processor = sample.scenario, sample.image_processor
        is_video = the_scenario == scenario.Scenario.SINGLE_PERSON_VIDEO
        if not is_video and the_scenario != scenario.Scenario.SINGLE_PERSON_IMAGE:
            print(f"Entrada nao suportada: {the_scenario.value}")
            return 2
        images = np.asarray(sample.images)
        frames = images if images.ndim == 4 else images[None]
        if is_video and args.target_frames and len(frames) > args.target_frames:
            from gnm.prediction.fitter.processors import image_io
            stride = -(-len(frames) // args.target_frames)
            frames = frames[::stride]
            image_processor = image_io.ImageProcessor.from_images(list(frames))
            print(f"usando 1 quadro a cada {stride}", flush=True)
    print(f"{len(frames)} quadro(s), {frames.shape[2]} x {frames.shape[1]} px", flush=True)

    V4, HEAD = gnm_numpy.GNMMajorVersion.V4, gnm_numpy.GNMVariant.HEAD
    print("Carregando GLR, GMR e o GNM Head v4 (baixa os pesos na primeira vez) ...", flush=True)

    def load(accelerator):
        lm = landmarks.LandmarkModel.from_remote(
            version=V4, variant=HEAD, preset=catalog.LandmarkModelPreset(args.glr), accelerator=accelerator)
        gm = gmr.GMRModel.from_remote(
            version=V4, variant=HEAD, preset=catalog.GMRModelPreset.VIT_LARGE,
            signature="inference_with_camera_to_image", accelerator=accelerator)
        return lm, gm

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import gnm_gpu
    accelerator = args.accelerator
    WAY_OUT = "No Studio, a aba Configurações permite rastrear em CPU (muito mais lento)."

    def no_gpu(why):                                                     # the GPU was asked for: no quiet fall to the CPU
        print(f"GPU indisponível para o GNM Prediction: {why} {WAY_OUT}", flush=True)
        sys.exit(3)

    gmr_seconds = None
    if accelerator == "cpu":
        landmark_model, gmr_model = load("cpu")
    else:
        strict = accelerator == "gpu"
        ready = gnm_gpu.enable()
        if not ready and strict:
            no_gpu("não consegui carregar o compilador de shaders (dxcompiler.dll) de que a GPU precisa.")
        try:
            if not ready:
                raise RuntimeError("dxcompiler.dll")
            landmark_model, gmr_model = load("gpu")
            accelerator = "gpu"
            gmr_seconds = gnm_gpu.speed(gmr_model)
            if gmr_seconds is not None and gmr_seconds > gnm_gpu.SLOW:   # loaded "on the GPU", runs at CPU speed
                if strict:
                    no_gpu(f"as redes carregaram, mas rodam na velocidade de CPU ({gmr_seconds:.1f} s por imagem).")
                print(f"As redes pediram GPU mas rodam em CPU ({gmr_seconds:.1f} s por imagem); sigo assim, MUITO mais lento.", flush=True)
                accelerator = "cpu"
        except SystemExit:
            raise
        except Exception as e:
            if strict:
                no_gpu(f"as redes não iniciaram na GPU ({e!r}).")
            print(f"GPU nao iniciou ({e!r}); sigo em CPU, que e MUITO mais lento.", flush=True)
            accelerator = "cpu"
            landmark_model, gmr_model = load("cpu")
    print(f"Redes em {accelerator.upper()}" + (f" ({gmr_seconds * 1000:.0f} ms por imagem no GMR)" if gmr_seconds else ""), flush=True)
    gnm_np = gnm_loader.load_gnm_from_remote(gnm_numpy.GNM, version=V4, variant=HEAD)
    gnm_jnp = gnm_jax.GNM.from_gnm(gnm_np)
    t_load = time.time() - t0

    if args.faces:
        return find_faces(frames, landmark_model, sliding_window_detector, out_dir, args)
    follow = None
    if args.person_file and args.person and is_video:
        from gnm.prediction.predictors.detectors import detector as detector_base
        follow = person_boxes(args.person_file, args.person, len(frames), frames.shape[2], frames.shape[1], detector_base.BoundingBox)
        print(f"Seguindo a pessoa P{args.person}", flush=True)

    builder = collection_builder.CollectionBuilder.from_scenario(
        the_scenario, gnm_np=gnm_np, image_processor=image_processor)
    if is_video:
        sizes = dict(roi_size_ratios=tuple(float(x) for x in args.face_sizes.split(","))) if args.face_sizes else {}
        detector = sliding_window_detector.SlidingWindowDetector(model=landmark_model, **sizes)
        tracker_class = landmark_tracker.LandmarkTracker
        if follow is not None:
            # The tracker asks for a detection only when it has no face in hand, and then takes the surest box of the
            # frame. Handing it this person's box for every frame makes "the surest" always be this person.
            class PersonTracker(landmark_tracker.LandmarkTracker):
                def track_in_video(self, video, boxes_per_frame=None):
                    return super().track_in_video(video, boxes_per_frame=follow if boxes_per_frame is None else boxes_per_frame)
            tracker_class = PersonTracker
        tracker = tracker_class(model=landmark_model, detector=detector, verbose=True,
                                **({"refinement_steps": args.refine} if args.refine > 2 else {}))
        boxes = box_processor.DetectorTrackerBoxProcessor(tracker=tracker)
        stages, refine = presets.video_preset(), max(0, args.refine)
    else:
        detector = iterative_detector.IterativeDetector(model=landmark_model)
        boxes = box_processor.IndependentImageBoxProcessor(detector=detector)
        stages, refine = presets.single_image_preset(), 0
    if args.steps != 1.0:
        from gnm.prediction.fitter import sampling as sampling_module
        scaled = []
        for st in stages:
            n = max(60, int(round(st.num_steps * args.steps)))
            kw = dict(num_steps=n, learning_rate=presets.warmup_cosine_schedule(n))
            if isinstance(st.sampler, sampling_module.ChunkSampler):
                kw["sampler"] = dataclasses.replace(st.sampler, steps_per_chunk=n)
            scaled.append(dataclasses.replace(st, **kw))
        stages = tuple(scaled)
    print("Etapas do ajuste: " + ", ".join(f"{st.name} {st.num_steps} passos" for st in stages), flush=True)
    fitter = first_order_fitter.FirstOrderFitter(
        stages=stages,
        forward_fn=lambda parameters, collection: forward.landmark_fitting_forward(
            gnm_jnp=gnm_jnp, parameters=parameters, collection=collection),
        losses=face_losses.build_face_loss(gnm_np=gnm_np),
        verbose=True,
    )
    pipeline = pipeline_module.ProcessorPipeline(processors=(
        builder.processors[0],
        boxes,
        landmarks_processor.DenseLandmarksProcessor(model=landmark_model, refinement_steps=refine),
        *builder.processors[1:],
        landmark_weights.OutOfFrameWeightsProcessor(),
        intrinsics.IntrinsicsFromImageSizeProcessor(),
        gmr_processor.GMRProcessor(model=gmr_model, gnm_np=gnm_np),
        pnp_initializer.GNMPnPInitializer(gnm_np=gnm_np),
        fitter,
    ))
    t1 = time.time()
    observations, fitted = pipeline.process(collection_module.Collection(), parameters_module.FittingParameters())
    t_fit = time.time() - t1

    # ---- save everything first; the overlay comes after and may not hide a good fit ----------
    arrays: dict[str, np.ndarray] = {}
    collect(fitted, "parameters", arrays)
    collect(getattr(observations, "landmarks", None), "landmarks", arrays)
    collect(getattr(observations, "boxes", None), "boxes", arrays)
    summary = dict(input=str(src), frames=int(len(frames)), width=int(frames.shape[2]), height=int(frames.shape[1]),
                   glr=args.glr, accelerator=accelerator, gmr_ms=(round(gmr_seconds * 1000, 1) if gmr_seconds else None),
                   fitter=_fitter_device(), seconds_load=round(t_load, 1), seconds_fit=round(t_fit, 1), gnm="v4 head",
                   stride=int(stride), fps=_clip_fps(src) if args.input else None, person=int(args.person) or None)
    fitted_2d = observed = weights = None
    try:
        fwd = forward.landmark_fitting_forward(gnm_jnp=gnm_jnp, parameters=fitted, collection=observations)
        fitted_2d = np.asarray(fwd.landmarks_2d, np.float32)
        arrays["fit.landmarks_2d"] = fitted_2d
        gout = fwd.gnm_output
        arrays["fit.vertices_first_frame"] = np.asarray(gout.vertices, np.float32).reshape(
            -1, *np.asarray(gout.vertices).shape[-2:])[0]
        if gout.neutral_vertices is not None:
            nv = np.asarray(gout.neutral_vertices, np.float32)
            arrays["fit.neutral_vertices"] = nv.reshape(-1, *nv.shape[-2:])[0]
        observed = np.asarray(observations.landmarks.points, np.float32)
        weights = np.asarray(observations.landmarks.weights, np.float32)
        err = np.linalg.norm(fitted_2d - observed, axis=-1)[weights > 0]
        summary["residual_px"] = dict(median=float(np.median(err)), p90=float(np.percentile(err, 90)))
        arrays.update(export_for_studio(fwd, fitted, observations, gnm_np, landmark_model, frames))
        arrays["studio.stride"] = np.int32(stride)                       # fit frame k is frame k * stride of the clip
        summary["rigid_leftover_mm"] = float(arrays["studio.rigid_leftover_m"]) * 1000.0
    except Exception as e:                                           # keep the parameters even if this fails
        import traceback
        summary["forward_error"] = repr(e)
        traceback.print_exc()
    np.savez_compressed(out_dir / "fit.npz", **arrays)
    (out_dir / "keys.txt").write_text("\n".join(f"{k}\t{v.shape}\t{v.dtype}" for k, v in sorted(arrays.items())))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))

    try:
        import cv2
        if fitted_2d is not None and not args.no_overlay:
            F = len(frames)
            fit2 = fitted_2d.reshape(-1, fitted_2d.shape[-2], 2)[:F]
            obs2 = observed.reshape(-1, observed.shape[-2], 2)[:F]
            w2 = weights.reshape(-1, weights.shape[-1])[:F]
            conn = arrays.get("landmarks.connectivity")
            writer = None
            for i, frame in enumerate(frames):
                img = cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_RGB2BGR)
                r = max(1, round(img.shape[0] / 500))
                j = min(i, len(fit2) - 1)
                if conn is not None:
                    for a, b in np.asarray(conn).reshape(-1, 2):
                        pa, pb = fit2[j, a], fit2[j, b]
                        if np.isfinite(pa).all() and np.isfinite(pb).all():
                            cv2.line(img, tuple(np.round(pa).astype(int)), tuple(np.round(pb).astype(int)),
                                     (255, 180, 60), 1, cv2.LINE_AA)
                for (x, y), w in zip(obs2[j], w2[j]):
                    if w > 0 and np.isfinite(x) and np.isfinite(y):
                        cv2.circle(img, (round(float(x)), round(float(y))), r, (60, 230, 255), -1, cv2.LINE_AA)
                if is_video:
                    if writer is None:
                        writer = cv2.VideoWriter(str(out_dir / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25.0,
                                                 (img.shape[1], img.shape[0]))
                    writer.write(img)
                else:
                    cv2.imwrite(str(out_dir / "overlay.jpg"), img)
            if writer is not None:
                writer.release()
    except Exception as e:
        print(f"(overlay nao gerado: {e!r})")
    print(f"\nSalvo em {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
