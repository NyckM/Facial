"""GNM Prediction (Google) as the tracker of Facial.

The Studio's own Python cannot import it (it needs Python 3.12+, JAX and LiteRT), so the fit runs in the
separate environment the Studio installs (installer.py, the Configurações tab), through tools/gnm_fit.py:

    GLR   729 dense landmarks on GNM vertices, with a confidence each, found without any face detector
    GMR   one-pass guess of identity, expression, joint rotations and position
    Fitter  JAX optimiser over the whole clip: one identity, a perspective camera, temporal smoothness

Its head model (GNM Head v4) is the model the Studio already uses (same 17 821 vertices, same 253 identity
and 383 expression components, same four joints), so identity and expression are taken as they are. The
pose arrives as "where the camera puts the bind-pose head" (see export_for_studio in tools/gnm_fit.py)
and becomes the fit's perspective camera (lens.py).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

from gnmw import GNMHead
from lens import Lens, weak_perspective

ROOT = Path(__file__).resolve().parent.parent
PYTHON = ROOT / ".venv-gnm" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
SCRIPT = ROOT / "tools" / "gnm_fit.py"
BAR = re.compile(r"^(.*?):\s+\d+%\|.*?\|\s*(\d+)/(\d+)")

# What the page shows while the tracker works: (tqdm label starts with, step key).
STAGES = (("Tracking", "track"), ("Stage 0", "calibrate"), ("Stage 1", "temporal"), ("Stage", "calibrate"))


def available() -> bool:
    return PYTHON.is_file() and SCRIPT.is_file()


def why_not() -> str:
    if not PYTHON.is_file():
        return "o GNM Prediction ainda não está instalado: instale na aba Configurações do Studio"
    return "tools/gnm_fit.py não foi encontrado"


def fit_slots() -> int:
    """How many trackings may run at the same time on this machine. The optimiser (Fitter) is the long part and
    runs on the processor, so the number follows the processor: one tracking for every 6 logical cores, at most 4.
    Several people of one shot are tracked side by side this way (see run)."""
    return max(1, min(4, (os.cpu_count() or 4) // 6))


_SLOTS = None
_SLOTS_LOCK = threading.Lock()


def run(frames_dir: Path, out_dir: Path, steps: float = 0.35, glr: str = "vit_large",
        progress=lambda *_: None, log=lambda *_: None, person: tuple | None = None) -> dict:
    """Runs GNM Prediction on a folder of frames. Returns the arrays of fit.npz plus `summary`.
    person = (faces.json, n): follow and fit person n of that file (see faces) instead of the most evident face.
    Calls made at the same time wait their turn for one of fit_slots() places."""
    global _SLOTS
    with _SLOTS_LOCK:
        if _SLOTS is None:
            _SLOTS = threading.BoundedSemaphore(fit_slots())
    if not _SLOTS.acquire(blocking=False):
        progress("load", 0, 0)                            # waiting for a place: another tracking is running
        _SLOTS.acquire()
    try:
        return _run(frames_dir, out_dir, steps, glr, progress, log, person)
    finally:
        _SLOTS.release()


FACE_SIZES = "0.2,0.35,0.55,0.8,1.1"           # windows of the face search, as fractions of the frame's short side:
                                               # small enough for several people in a wide shot


def faces(frames_dir: Path, out_dir: Path, glr: str = "vit_large", log=lambda *_: None) -> dict:
    """Every face of a clip (tools/gnm_fit.py --faces): {frames, width, height, samples, people: [{id, label, colour,
    picture, seen, boxes}]}, the pictures beside faces.json in out_dir. Nothing is fitted."""
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, GNM_CACHE_DIR=str(ROOT / "models" / "gnm_cache"), TF_CPP_MIN_LOG_LEVEL="2",
               PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    import settings
    cmd = [str(PYTHON), str(SCRIPT), "--frames", str(frames_dir), "--out", str(out_dir), "--faces", "--face-sizes", FACE_SIZES,
           "--glr", glr, "--accelerator", settings.gnm_device()]
    done = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    found = out_dir / "faces.json"
    if done.returncode != 0 or not found.is_file():
        tail = "\n".join((done.stdout or "").strip().splitlines()[-6:])
        log(tail)
        raise RuntimeError("a procura de rostos do GNM Prediction falhou: " + (tail[-400:] or f"código {done.returncode}"))
    data = json.loads(found.read_text(encoding="utf-8"))
    data["path"] = str(found)
    return data


def _run(frames_dir: Path, out_dir: Path, steps: float, glr: str, progress, log, person) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, GNM_CACHE_DIR=str(ROOT / "models" / "gnm_cache"), TF_CPP_MIN_LOG_LEVEL="2",
               PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    import settings
    cmd = [str(PYTHON), str(SCRIPT), "--frames", str(frames_dir), "--out", str(out_dir), "--steps", str(steps),
           "--glr", glr, "--no-overlay", "--accelerator", settings.gnm_device()]
    if person:
        cmd += ["--person-file", str(person[0]), "--person", str(int(person[1]))]
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    tail: list[str] = []

    def pump():
        buf = b""
        while True:
            chunk = proc.stdout.read(256)
            if not chunk:
                break
            buf += chunk
            *lines, buf = re.split(rb"[\r\n]", buf)
            for raw in lines:
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                m = BAR.match(line)
                if m:
                    label = m.group(1)
                    step = next((key for start, key in STAGES if label.startswith(start)), None)
                    if step:
                        progress(step, int(m.group(2)), int(m.group(3)))
                    continue
                if line.startswith(("INFO:", "WARNING: [", "I0000", "E0000", "W0000")) or "litert" in line:
                    continue
                tail.append(line)
                del tail[:-40]
                if line.startswith(("Redes em", "GPU", "Etapas", "Carregando", "As redes pediram")):
                    log(line)
                    if line.startswith("Carregando"):
                        progress("load", 0, 0)

    t = threading.Thread(target=pump, daemon=True)
    t.start()
    code = proc.wait()
    t.join(timeout=5)
    fit = out_dir / "fit.npz"
    if code != 0 or not fit.is_file():
        gpu = next((line for line in reversed(tail) if line.startswith("GPU indisponível")), None)
        raise RuntimeError(gpu or "o GNM Prediction falhou: " + " | ".join(tail[-6:]))
    data = dict(np.load(fit))
    summary = json.loads((out_dir / "summary.json").read_text())
    if "studio.head_R" not in data:
        raise RuntimeError("o GNM Prediction ajustou, mas não exportou a pose: " + str(summary.get("forward_error")))
    data["summary"] = summary
    return data


def head_centre(g: GNMHead, identity: np.ndarray) -> np.ndarray:
    """Middle of the face of this identity, in bind pose: where the stand-in orthographic camera agrees."""
    face = (g.component_id == 0) & (g.region_id < len(g.region_names))
    return g.bind_vertices(identity)[face].mean(0)


def to_fits(g: GNMHead, data: dict, height: int) -> tuple[dict, dict]:
    """Per-frame Studio fits from GNM Prediction's arrays, and a report of how well the two models agree."""
    identity = np.zeros(g.identity_dim); expression = data["studio.expression"].astype(np.float64)
    ident = data["studio.identity"].astype(np.float64)
    identity[:len(ident)] = ident[:g.identity_dim]
    F = len(expression)
    centre = head_centre(g, identity)
    K, Rm, T = data["studio.K"].astype(np.float64), data["studio.head_R"].astype(np.float64), data["studio.head_T"].astype(np.float64)
    eyes = data.get("studio.eye_R")
    fits, errs = {}, []
    check_v, check_px = data["studio.check_vertices"], data["studio.check_px"].astype(np.float64)
    resid = None
    if "studio.fitted_2d" in data:
        w = data["studio.landmark_weights"] > 0
        d = np.linalg.norm(data["studio.fitted_2d"] - data["studio.landmarks"], axis=-1)
        resid = [float(np.median(d[f][w[f]])) if w[f].any() else float("nan") for f in range(F)]
    for f in range(F):
        ex = np.zeros(g.expression_dim); ex[:expression.shape[1]] = expression[f, :g.expression_dim]
        fit = dict(identity=identity, expression=ex,
                   **weak_perspective(Rm[f], T[f], K[f, 0, 0], K[f, 1, 1], K[f, 0, 2], K[f, 1, 2], centre, height))
        mm_px = fit["cam_scale"] / height * 1000.0
        r = resid[f] * mm_px if resid is not None and np.isfinite(resid[f]) else 0.0
        fit["residual_mm"] = dict(median=r, p90=r, max=r)
        if eyes is not None:
            fit["eye_R"] = eyes[f].astype(np.float64)
        fits[f] = fit
        if f % max(1, F // 12) == 0:                                    # the two copies of the model must agree
            px, _ = Lens(fit, height).pixels(g.bind_vertices(identity, ex)[check_v])
            errs.append(np.linalg.norm(px - check_px[f], axis=1))
    e = np.concatenate(errs)
    report = dict(frames=F, same_pixels_as_gnm_px=dict(median=round(float(np.median(e)), 3), worst=round(float(e.max()), 3)),
                  rigid_leftover_mm=round(float(data["studio.rigid_leftover_m"]) * 1000.0, 4),
                  focal_px=round(float(K[0, 0, 0]), 1), summary=data.get("summary"))
    if resid is not None:
        report["landmark_residual_px"] = dict(median=round(float(np.nanmedian(resid)), 2), worst=round(float(np.nanmax(resid)), 2))
    return fits, report


def mouth_marks(g: GNMHead, data: dict) -> dict | None:
    """Per frame, the opening of the mouth as GLR saw it: its landmarks on the inner edge of each lip.

    {frame: dict(ring=[n,2] pixels around the opening, upper=[x,y] and lower=[x,y] at the middle,
                 span=(x0, x1) of the central incisors)}
    """
    import photo
    lv = data.get("studio.landmark_vertices")
    if lv is None:
        return None
    where = {int(v): k for k, v in enumerate(lv)}
    up, lo = photo.lip_rings(g)
    rows = []
    for ring in (up, lo):
        sel = np.array([v for v in ring if int(v) in where])
        if len(sel) < 5:
            return None
        sel = sel[np.argsort(g.template[sel, 0])]
        rows.append((np.array([where[int(v)] for v in sel]), g.template[sel, 0]))
    (ku, xu), (kl, xl) = rows
    pts = data["studio.landmarks"].astype(np.float64)
    marks = {}
    for f in range(len(pts)):
        U, L = pts[f, ku], pts[f, kl]
        mid_u, mid_l = U[np.argmin(np.abs(xu))], L[np.argmin(np.abs(xl))]
        cen = U[np.abs(xu) < 0.0075]
        marks[f] = dict(ring=np.concatenate([U, L[::-1]]), upper=mid_u, lower=mid_l,
                        span=(float(cen[:, 0].min()), float(cen[:, 0].max())) if len(cen) >= 2 else (float(mid_u[0]) - 6, float(mid_u[0]) + 6))
    return marks


# ---- fits already made (tools/gnm_fit.py) ---------------------------------------------------------------
OUT = ROOT / "gnm_prediction" / "out"
PIXEL_KEYS = ("studio.check_px", "studio.landmarks", "studio.fitted_2d")


def ready_info(name: str) -> dict:
    """Summary of the fit in gnm_prediction/out/<name>; ValueError says why it cannot be used."""
    d = OUT / name
    if "/" in name or "\\" in name or name.startswith(".") or not (d / "fit.npz").is_file() or not (d / "summary.json").is_file():
        raise ValueError(f"não há um ajuste do GNM Prediction em gnm_prediction/out/{name}")
    summary = json.loads((d / "summary.json").read_text())
    with np.load(d / "fit.npz") as z:
        if "studio.head_R" not in z.files:
            raise ValueError(f"{name}: esse ajuste foi feito antes de o gnm_fit exportar a pose para o Studio; rastreie o vídeo de novo")
    info = dict(name=name, frames=int(summary.get("frames", 0)), width=int(summary.get("width", 0)), height=int(summary.get("height", 0)),
                input=str(summary.get("input", "")), residual_px=summary.get("residual_px"), made=(d / "fit.npz").stat().st_mtime)
    if info["input"] and not Path(info["input"]).is_absolute():          # a fit made on a path inside the project
        info["input"] = str(ROOT / info["input"].replace("\\", "/"))
    info["input_found"] = Path(info["input"]).is_file()
    info["video"] = Path(info["input"]).suffix.lower() in (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")
    return info


def ready_fits() -> list[dict]:
    out = []
    if OUT.is_dir():
        for d in sorted(OUT.iterdir(), key=lambda p: -p.stat().st_mtime):
            if d.is_dir():
                try:
                    out.append(ready_info(d.name))
                except Exception as e:
                    if (d / "fit.npz").is_file():
                        out.append(dict(name=d.name, error=str(e)))
    return out


def dump_frames(video: str, out_dir: Path, count: int) -> tuple[list[Path], float]:
    """Every frame of `video` (the first `count`), longest side 1280, as the fit saw them. The Studio's own
    Python has no video decoder; GNM Prediction's environment does."""
    if not Path(video).is_file():
        raise RuntimeError(f"o vídeo desse ajuste não está mais em {video}")
    done = subprocess.run([str(PYTHON), str(ROOT / "tools" / "dump_frames.py"), str(video), str(out_dir), "--native", "--max", str(count)],
                          cwd=str(ROOT), capture_output=True, text=True)
    paths = sorted(out_dir.glob("*.jpg"))
    if done.returncode != 0 or not paths:
        raise RuntimeError("não consegui ler os quadros do vídeo: " + (done.stderr or done.stdout)[-400:])
    return paths, float((out_dir / "fps.txt").read_text())


def load_ready(name: str, width: int, height: int, frames: int) -> dict:
    """Arrays of a ready fit, with everything measured in pixels brought to frames of width x height."""
    d = OUT / name
    data = dict(np.load(d / "fit.npz"))
    data["summary"] = json.loads((d / "summary.json").read_text())
    F = len(data["studio.expression"])
    if abs(F - frames) > 2:
        raise RuntimeError(f"o ajuste tem {F} quadros e o vídeo deu {frames}: não são do mesmo clipe")
    if frames < F:                                                       # the decoder gave a frame or two fewer
        for key, v in list(data.items()):
            if key.startswith("studio.") and getattr(v, "ndim", 0) >= 1 and len(v) == F and key not in ("studio.identity",):
                data[key] = v[:frames]
    w0, h0 = (int(x) for x in data["studio.size"])
    if abs(width / height - w0 / h0) > 0.01:
        raise RuntimeError(f"o ajuste foi feito em {w0}x{h0} e os quadros são {width}x{height}: proporções diferentes")
    k = height / h0
    K = data["studio.K"].astype(np.float64).copy()
    K[:, :2, :] *= k
    data["studio.K"] = K
    for key in PIXEL_KEYS:
        if key in data:
            data[key] = data[key].astype(np.float64) * k
    return data
