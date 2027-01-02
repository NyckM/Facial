"""Facial (by @bruxosdovfx) backend: avatar import, GNM registration, binding, takes.

Run from the project root:

    python -m uvicorn app:app --app-dir server --port 8765

The heavy lifting per frame (GNM forward, palette, splat rendering, face
tracking) happens in the browser; this process only does the one-off work per
avatar and serves files.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np
from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from bind import bind_splat, raw_package, write_package
from gnmw import GNMHead
from splat_io import read_ply

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
AVATARS = ROOT / "avatars"
WEB = ROOT / "web"
AVATARS.mkdir(exist_ok=True)

REQUIRED_MODELS = ["gnm_head_web.bin", "gnm_semantics.json"]

app = FastAPI(title="Facial")


@app.on_event("startup")
def _open_browser():
    """Opens the Studio's page once the server is up, when the launcher asked for it (MESH_OPEN=1): the page is never
    opened before there is something to answer it."""
    if os.environ.get("MESH_OPEN") == "1":
        import threading
        import webbrowser
        threading.Timer(0.8, lambda: webbrowser.open("http://127.0.0.1:8765")).start()
_cache: dict = {}


def gnm() -> GNMHead:
    if "gnm" not in _cache:
        path = MODELS / "gnm_head_web.bin"
        if not path.exists():
            raise HTTPException(503, "models/gnm_head_web.bin is missing - run setup first")
        _cache["gnm"] = GNMHead(path)
    return _cache["gnm"]


def slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:40] or "avatar"


def avatar_dir(avatar_id: str) -> Path:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", avatar_id):
        raise HTTPException(400, "bad avatar id")
    d = AVATARS / avatar_id
    if not d.is_dir():
        raise HTTPException(404, "no such avatar")
    return d


def read_meta(d: Path) -> dict:
    return json.loads((d / "meta.json").read_text(encoding="utf-8"))


def write_meta(d: Path, meta: dict) -> None:
    (d / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def new_avatar(name: str) -> tuple[str, Path]:
    base = slug(name)
    avatar_id, n = base, 2
    while (AVATARS / avatar_id).exists():
        avatar_id = f"{base}-{n}"; n += 1
    d = AVATARS / avatar_id
    (d / "takes").mkdir(parents=True)
    return avatar_id, d


def build_raw(d: Path, name: str, avatar_id: str) -> dict:
    ply = read_ply(d / "source.ply")
    meta_pkg, sections = raw_package(ply, gnm().V)
    write_package(d / "avatar.gsa", meta_pkg, sections)
    meta = dict(id=avatar_id, name=name, registered=False, created=time.time(),
                numGaussians=meta_pkg["numGaussians"], shDegree=int(ply["sh_degree"]))
    write_meta(d, meta)
    return meta


@app.get("/api/status")
def status():
    present = {m: (MODELS / m).exists() for m in REQUIRED_MODELS}
    import matting
    import gnmfit
    return dict(ok=all(present.values()), models=present, matting=matting.available(MODELS), gnmPrediction=gnmfit.available(),
                avatars=len(list(AVATARS.glob("*/meta.json"))), projects=str(AVATARS), exports=str(ROOT / "exports"))


@app.get("/api/avatars")
def list_avatars():
    out = []
    for m in sorted(AVATARS.glob("*/meta.json")):
        if m.parent.name.startswith("_"):
            continue
        try:
            out.append(json.loads(m.read_text(encoding="utf-8")))
        except Exception:
            continue
    return sorted(out, key=lambda a: a.get("created", 0))


def project_summary(d: Path) -> dict:
    """One project (an avatar's folder) as the Projects screen shows it: what it was made from and which of the five
    steps are done. Only file names and small JSON are read."""
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    pid = meta.get("id", d.name)
    take = d / "takes" / "clipe.json"
    frames, tracked = 0, False
    if take.is_file():
        try:
            clip = json.loads(take.read_text(encoding="utf-8")).get("clip") or {}
            cams = clip.get("cameras") or []
            frames, tracked = len(cams), bool(cams) and len(cams[0]) >= 29      # a GNM Prediction tracking of the clip
        except Exception:
            pass
    clips = sorted(d.glob("clip.*"))
    kind = meta.get("kind") or ("ply" if not meta.get("registered") else "photo")
    texture = None
    try:
        import skin
        texture = skin.texture_info(d)
    except Exception:
        texture = None
    exports = [f.name for f in sorted(EXPORTS.glob(f"{pid}_*"))] if EXPORTS.is_dir() else []
    files = [f for f in d.iterdir() if f.is_file()]
    return dict(id=pid, name=meta.get("name", pid), kind=kind, registered=bool(meta.get("registered")),
                created=meta.get("created", 0), modified=max([f.stat().st_mtime for f in files] or [0]),
                frames=frames, tracked=tracked or (kind == "photo" and bool(meta.get("registered"))),
                gnmClip=tracked, clip=bool(clips), refined=(d / "refine.npz").is_file(),
                texture=texture, exports=exports, group=meta.get("group"))


@app.get("/api/projects")
def list_projects():
    out = []
    for m in AVATARS.glob("*/meta.json"):
        if m.parent.name.startswith("_"):
            continue
        try:
            out.append(project_summary(m.parent))
        except Exception:
            continue
    return sorted(out, key=lambda a: -a.get("modified", 0))


@app.get("/api/projects/{avatar_id}")
def one_project(avatar_id: str):
    return project_summary(avatar_dir(avatar_id))


@app.post("/api/avatars")
async def import_avatar(file: UploadFile = File(...), name: str = Form("")):
    label = name.strip() or Path(file.filename or "avatar").stem
    avatar_id, d = new_avatar(label)
    try:
        with open(d / "source.ply", "wb") as f:
            shutil.copyfileobj(file.file, f, length=1 << 22)
        return build_raw(d, label, avatar_id)
    except ValueError as e:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(400, str(e))


@app.post("/api/avatars/demo")
def make_demo():
    """A synthetic head so there is something to drive before the first real .ply."""
    from demo_avatar import build_demo_ply
    avatar_id, d = new_avatar("demo-head")
    g = gnm()
    truth = build_demo_ply(g, MODELS, d / "source.ply")
    ply = read_ply(d / "source.ply")
    fit = dict(scale=truth["scale"], rotation=truth["rotation"], translation=truth["translation"],
               identity=truth["identity"], expression=truth["expression"])
    meta_pkg, sections = bind_splat(g, ply, fit)
    write_package(d / "avatar.gsa", meta_pkg, sections)
    meta = dict(id=avatar_id, name="Demo head (synthetic)", registered=True, created=time.time(), demo=True,
                numGaussians=meta_pkg["numGaussians"], stats=meta_pkg["stats"])
    write_meta(d, meta)
    return meta


@app.post("/api/avatars/photo")
async def photo_avatar(file: UploadFile = File(...), name: str = Form(""), framing: str = Form("head"), steps: float = Form(0.35)):
    """Portrait avatar from one photo. The head is fitted by Google's GNM Prediction, which finds the face itself."""
    import io
    from PIL import Image
    from starlette.concurrency import run_in_threadpool
    import gnmfit
    import photo
    from splat_io import write_ply
    if not gnmfit.available():
        raise HTTPException(503, "o rosto é ajustado pelo GNM Prediction: " + gnmfit.why_not())
    try:
        img = Image.open(io.BytesIO(await file.read()))
        img.load()
    except Exception as e:
        raise HTTPException(400, f"não consegui ler a imagem: {e}")
    rgba = np.asarray(img.convert("RGBA"))
    limit = 1500
    if max(rgba.shape[:2]) > limit:
        f = limit / max(rgba.shape[:2])
        rgba = np.asarray(img.convert("RGBA").resize((round(img.width * f), round(img.height * f)), Image.LANCZOS))
    rgb, alpha = rgba[..., :3], rgba[..., 3]
    h, w = rgb.shape[:2]
    g = gnm()
    t0 = time.time()
    def track():
        import shutil
        work = ROOT / "gnm_prediction" / "jobs" / f"photo{int(time.time() * 1000)}"
        (work / "frames").mkdir(parents=True)
        Image.fromarray(rgb).save(work / "frames" / "000000.png", compress_level=1)
        data = gnmfit.run(work / "frames", work / "out", steps=float(steps))
        shutil.rmtree(work / "frames", ignore_errors=True)
        return gnmfit.to_fits(g, data, h)
    try:
        fits, gnm_report = await run_in_threadpool(track)
    except RuntimeError as e:
        raise HTTPException(500, str(e))
    fit = fits[0]
    fit["points"] = 729
    fit["peak"] = dict(identity=float(np.abs(fit["identity"]).max()), expression=float(np.abs(fit["expression"]).max()))
    import matting
    if (alpha < 250).mean() > 0.02:
        matte, matte_kind = alpha.astype(np.float64) / 255.0, "alpha"        # the image came already cut out
    elif matting.available(MODELS):
        matte, matte_kind = matting.network_matte(np.ascontiguousarray(rgb), MODELS), "network"
    else:
        matte, matte_kind = photo.person_matte(rgb, None), "colour"         # only right on a plain backdrop
    ply = photo.build_photo_ply(g, fit, rgb, matte, framing="bust" if framing == "bust" else "head")
    label = name.strip() or Path(file.filename or "retrato").stem
    avatar_id, d = new_avatar(label)
    write_ply(d / "source.ply", ply["xyz"], ply["f_dc"], ply["opacity"], ply["scale"], ply["rot"])
    Image.fromarray(rgba).save(d / "photo.png")
    canon = dict(scale=1.0, rotation=np.eye(3), translation=np.zeros(3), identity=fit["identity"], expression=fit["expression"])
    meta_pkg, sections = bind_splat(g, ply, canon)
    write_package(d / "avatar.gsa", meta_pkg, sections)
    report = dict(residual_mm=fit["residual_mm"], points=fit["points"], peak=fit["peak"], coverage=ply["coverage"],
                  matte=matte_kind, framing=framing, seconds=round(time.time() - t0, 2), stats=meta_pkg["stats"],
                  tracker="gnm", gnm=gnm_report)
    meta = dict(id=avatar_id, name=label, registered=True, created=time.time(), kind="photo",
                numGaussians=meta_pkg["numGaussians"], fit=_jsonable(report))
    write_meta(d, meta)
    return JSONResponse(_jsonable(meta))


# Long jobs report here; the page polls GET /api/jobs/{id} while its request is still open.
JOBS: dict[str, dict] = {}


def job_progress(job: str, steps: list):
    """Returns progress(step, done, total) that keeps JOBS[job] up to date, or a no-op without a job id."""
    if not job:
        return lambda *_: None
    index = {key: k for k, (key, _, _) in enumerate(steps)}
    before = np.concatenate([[0.0], np.cumsum([wt for _, _, wt in steps])])
    for old in [k for k, v in JOBS.items() if time.time() - v["updated"] > 3600]:
        JOBS.pop(old, None)
    JOBS[job] = dict(state="running", step=0, steps=len(steps), label="Recebendo os quadros", done=0, total=0, fraction=0.0,
                     started=time.time(), updated=time.time(), timings={})

    def progress(step, done=0, total=0):
        k = index[step]
        j = JOBS[job]
        if j["label"] != steps[k][1]:
            j["timings"][step] = time.time()
        part = done / total if total else 0.0
        j.update(step=k + 1, label=steps[k][1], done=int(done), total=int(total), updated=time.time(),
                 fraction=float((before[k] + part * steps[k][2]) / before[-1]))
    return progress


@app.get("/api/gnm/fits")
def gnm_fits():
    """Fits already in gnm_prediction/out that an avatar can be built from without predicting again."""
    import gnmfit
    return gnmfit.ready_fits()


@app.get("/api/jobs/{job}")
def job_status(job: str):
    if job not in JOBS:
        raise HTTPException(404, "no such job")
    j = JOBS[job]
    return dict(j, elapsed=round(time.time() - j["started"], 1), idle=round(time.time() - j["updated"], 1))


FACES = ROOT / "gnm_prediction" / "faces"                 # face searches of shots with several people, by token


def person_region(people: dict, person: int, height: int, width: int) -> np.ndarray:
    """Where one person of a shot with several is, as a mask of the frame: the columns nearer to their face than to
    anyone else's (halfway to each neighbour), and no farther than 3 face-widths from it. Cuts the other people
    out of the matte the avatar is built from."""
    kx = width / people["width"]
    def centre_and_size(q):
        boxes = np.array(list(q["boxes"].values()), np.float64)
        return float(np.median(boxes[:, 0] + boxes[:, 2] / 2)) * kx, float(np.median(boxes[:, 2])) * kx
    me = next(q for q in people["people"] if q["id"] == person)
    cx, size = centre_and_size(me)
    lo, hi = cx - 3.0 * size, cx + 3.0 * size
    for q in people["people"]:
        if q["id"] == person:
            continue
        ox, _ = centre_and_size(q)
        if ox < cx:
            lo = max(lo, (ox + cx) / 2)
        else:
            hi = min(hi, (ox + cx) / 2)
    mask = np.zeros((height, width), bool)
    mask[:, max(0, int(round(lo))):min(width, int(round(hi)))] = True
    return mask


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48] or "plano"


@app.post("/api/faces")
async def find_faces(frames: list[UploadFile] = File(...)):
    """Finds every face of a clip, for a shot with several people. The browser sends the frames it decoded; they are
    kept (at the size projects are built at) under a token, so each person can then be tracked from the same
    pixels with /api/avatars/from-clip (faces=token, person=n) without sending them again.
    Returns {token, fitSlots, frames, width, height, people: [{id, label, colour, picture (url), seen}]}."""
    import io
    import shutil
    from PIL import Image
    from starlette.concurrency import run_in_threadpool
    import gnmfit
    import settings
    if not gnmfit.available():
        raise HTTPException(503, "o clipe é rastreado pelo GNM Prediction: " + gnmfit.why_not())
    raw = [await f.read() for f in frames]
    token = f"f{int(time.time() * 1000):x}"

    def work():
        FACES.mkdir(parents=True, exist_ok=True)
        for old in FACES.iterdir():                                     # searches of other days: the app's own scratch
            if old.is_dir() and time.time() - old.stat().st_mtime > 86400:
                shutil.rmtree(old, ignore_errors=True)
        d, limit = FACES / token, settings.avatar_size()
        (d / "frames").mkdir(parents=True)
        for k, data in enumerate(raw):
            im = Image.open(io.BytesIO(data)).convert("RGB")
            if max(im.size) > limit:
                s = limit / max(im.size)
                im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
            im.save(d / "frames" / f"{k:06d}.jpg", quality=95, subsampling=0)
        return gnmfit.faces(d / "frames", d / "out")
    try:
        found = await run_in_threadpool(work)
    except RuntimeError as e:
        raise HTTPException(500, str(e))
    people = [dict(id=q["id"], label=q["label"], colour=q["colour"], seen=q["seen"], picture=f"/api/faces/{token}/{q['picture']}")
              for q in found["people"]]
    return dict(token=token, fitSlots=gnmfit.fit_slots(), frames=found["frames"], width=found["width"], height=found["height"], people=people)


@app.get("/api/faces/{token}/{name}")
def face_picture(token: str, name: str):
    f = FACES / re.sub(r"[^A-Za-z0-9_-]", "", token)[:64] / "out" / re.sub(r"[^A-Za-z0-9_.-]", "", name)
    if not f.is_file() or f.suffix != ".jpg":
        raise HTTPException(404, "rosto não encontrado")
    return FileResponse(f)


@app.post("/api/avatars/clip")
async def clip_avatar(frames: list[UploadFile] | None = File(None), fps: float = Form(24.0),
                      name: str = Form(""), job: str = Form(""), video: UploadFile | None = File(None),
                      steps: float = Form(0.35), ready: str = Form(""), faces: str = Form(""), person: int = Form(0),
                      group: str = Form("")):
    """Avatar from a clip of one person going through expressions: the calmest frame becomes the avatar,
    the others its expression-indexed appearance bank. The browser sends the frames it decoded.

    The head is fitted by Google's GNM Prediction, which finds the face itself in every frame.
    `steps` scales the optimiser's step count against Google's preset (1 = 2000 per stage).

    `ready` = name of a folder in gnm_prediction/out (a fit already made, see /api/gnm/fits)
    builds the avatar from that fit without running the prediction again: the server reads the frames
    from the video the fit was made on, and nothing has to be uploaded.

    The work takes minutes. It runs on a worker thread so that the server keeps answering, and with
    a `job` id of the page's choosing its progress can be read at /api/jobs/{job} meanwhile. The clip
    itself (`video`), when sent, is kept with the avatar so the page can show the mesh over it.

    A shot with several people: `faces` = the token of a face search (POST /api/faces), whose frames are used
    instead of uploaded ones, and `person` = who to follow (1 = P1). The project made is one character of the
    group `group` (the shot's name): the same clip, one project folder per character."""
    import io
    from PIL import Image
    from starlette.concurrency import run_in_threadpool
    import clipavatar
    import matting
    import photo
    from splat_io import write_ply
    import gnmfit
    frames = frames or []
    face_dir, people = None, None
    if faces:
        face_dir = FACES / re.sub(r"[^A-Za-z0-9_-]", "", faces)[:64]
        try:
            people = json.loads((face_dir / "out" / "faces.json").read_text(encoding="utf-8"))
        except OSError:
            raise HTTPException(400, "a procura de rostos deste clipe não está mais guardada: procure os rostos de novo")
        who = next((q for q in people["people"] if q["id"] == int(person)), None)
        if who is None:
            raise HTTPException(400, f"a pessoa P{person} não está entre os rostos encontrados")
        frames = sorted((face_dir / "frames").glob("*.jpg"))
    if ready:
        try:
            ready_info = gnmfit.ready_info(ready)
        except ValueError as e:
            raise HTTPException(400, str(e))
        frames = []
    elif not frames:
        raise HTTPException(400, "nenhum quadro foi enviado")
    elif not gnmfit.available():
        raise HTTPException(503, "o clipe é rastreado pelo GNM Prediction: " + gnmfit.why_not())
    use_gnm = True
    job = re.sub(r"[^A-Za-z0-9_-]", "", job)[:64]
    import refine
    progress = job_progress(job, clipavatar.GNM_STEPS + clipavatar.BUILD_STEPS + [refine.STEP])
    raw = [f.read_bytes() for f in frames] if face_dir else [await f.read() for f in frames]
    clip_bytes = await video.read() if video is not None else None
    clip_ext = Path(video.filename or "").suffix.lower() if video is not None else ""
    if clip_ext not in (".mp4", ".webm", ".mov", ".m4v", ".mkv"):
        clip_ext = ".mp4"

    def build():
        nonlocal raw, fps, clip_bytes, clip_ext
        work = ROOT / "gnm_prediction" / "jobs" / (job or f"job{int(time.time())}")
        if ready:                                                        # frames straight from the video the fit was made on
            import shutil
            progress("load")
            shutil.rmtree(work, ignore_errors=True)
            paths, fps = gnmfit.dump_frames(ready_info["input"], work / "source", ready_info["frames"])
            raw = [p.read_bytes() for p in paths]
            src = Path(ready_info["input"])
            if src.stat().st_size < 400e6:
                clip_bytes, clip_ext = src.read_bytes(), (src.suffix.lower() if src.suffix.lower() in (".mp4", ".webm", ".mov", ".m4v", ".mkv") else ".mp4")
            shutil.rmtree(work / "source", ignore_errors=True)
        import settings
        imgs, limit = [], settings.avatar_size()                # the longest side the project is built at (Configurações)
        for k, data in enumerate(raw):
            if job:
                JOBS[job].update(done=k, total=len(raw), updated=time.time())
            im = Image.open(io.BytesIO(data)).convert("RGB")
            if max(im.size) > limit:
                s = limit / max(im.size)
                im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
            imgs.append(np.asarray(im))
        if len({i.shape for i in imgs}) != 1:
            raise HTTPException(400, "the frames differ in size")
        g = gnm()
        t0 = time.time()
        notes: list[str] = []

        def matte_fn(rgb):
            if matting.available(MODELS):
                matte, kind = matting.network_matte(np.ascontiguousarray(rgb), MODELS), "network"
            else:
                matte, kind = photo.person_matte(rgb, None), "colour"
            if people:                                                   # several people in the frame: only this one
                matte = matte * person_region(people, int(person), rgb.shape[0], rgb.shape[1]).astype(matte.dtype)
            return matte, kind

        try:
            if use_gnm:
                import shutil
                if ready:
                    data = gnmfit.load_ready(ready, imgs[0].shape[1], imgs[0].shape[0], len(imgs))
                    notes.append(f"ajuste pronto do GNM Prediction: gnm_prediction/out/{ready} (a predição não foi refeita)")
                else:
                    shutil.rmtree(work, ignore_errors=True)
                    (work / "frames").mkdir(parents=True)
                    for k, im in enumerate(imgs):                           # the very pixels the avatar is built from
                        Image.fromarray(im).save(work / "frames" / f"{k:06d}.png", compress_level=1)
                    progress("load")
                    data = gnmfit.run(work / "frames", work / "out", steps=float(steps), progress=progress, log=notes.append,
                                      person=(face_dir / "out" / "faces.json", int(person)) if people else None)
                fits, gnm_report = gnmfit.to_fits(g, data, imgs[0].shape[0])
                track = dict(fits=fits, report=gnm_report, mouth=gnmfit.mouth_marks(g, data))
                prep = clipavatar.prepare_gnm(g, imgs, track, matte_fn, notes.append, progress)
                shutil.rmtree(work / "frames", ignore_errors=True)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except RuntimeError as e:
            raise HTTPException(500, str(e))
        base_fit, ply = prep["fits"][prep["base"]], prep["ply"]
        label = name.strip() or ready or "clipe"
        if people:
            label = f"{(group.strip() or label)} {who['label']}"
        progress("bind")
        canon = dict(scale=1.0, rotation=np.eye(3), translation=np.zeros(3), identity=base_fit["identity"], expression=base_fit["expression"])
        meta_pkg, sections = bind_splat(g, ply, canon)
        extra, bank_meta = clipavatar.make_bank(g, sections, prep, imgs, notes.append, progress)
        sections.update(extra)
        meta_pkg["bank"] = bank_meta
        progress("check")
        try:
            meta_pkg["teeth"] = clipavatar.calibrate_teeth(g, prep, imgs, notes.append)
        except Exception as e:                                           # a head seen from an odd angle: the model's teeth stay
            meta_pkg["teeth"] = dict(frames=0)
            notes.append(f"dentes: não deu para calibrar neste clipe ({e!r}), ficam os do modelo")
        try:
            report = clipavatar.fit_report(g, prep, imgs[0].shape[0], imgs[0].shape[1], progress=progress)
        except Exception as e:
            report = {}
            notes.append(f"conferência do encaixe da boca não feita ({e!r})")
        meta_pkg["fitReport"] = report
        for zone, r in report.items():
            notes.append(f"encaixe {zone}: pele sobre a abertura {r['skin_over_opening_mm2']['mean']} mm² em média (pior {r['skin_over_opening_mm2']['worst']}), "
                         f"borda de cima {r['upper_edge_mm']['median']:+.2f} mm, de baixo {r['lower_edge_mm']['median']:+.2f} mm")
        progress("write")
        # Nothing is left on disk unless everything above worked.
        avatar_id, d = new_avatar(label)
        write_ply(d / "source.ply", ply["xyz"], ply["f_dc"], ply["opacity"], ply["scale"], ply["rot"])
        Image.fromarray(imgs[prep["base"]]).save(d / "photo.png")
        try:
            clipavatar.tracking_sheet(g, prep, imgs, d / "tracking.jpg")    # eight frames with the fitted head over them
        except Exception as e:
            notes.append(f"(folha de conferência do tracking não gerada: {e!r})")
        write_package(d / "avatar.gsa", meta_pkg, sections)
        take = clipavatar.make_take(prep, len(imgs), float(fps), label, size=(imgs[0].shape[1], imgs[0].shape[0]))
        if clip_bytes:
            (d / f"clip{clip_ext}").write_bytes(clip_bytes)
            take["clip"]["video"] = True
        (d / "takes").mkdir(exist_ok=True)
        (d / "takes" / "clipe.json").write_text(json.dumps(take, separators=(",", ":")), encoding="utf-8")
        summary = dict(frames=len(imgs), tracked=len(prep["ok"]), base=prep["base"], residual_mm=prep["residual_mm"], outline=prep["outline"],
                       coverage=ply["coverage"], matte=prep["matte_kind"], bank=bank_meta, notes=notes,
                       tracker=prep.get("tracker"), gnm=prep.get("gnm"),
                       seconds=round(time.time() - t0, 2), stats=meta_pkg["stats"])
        meta = dict(id=avatar_id, name=label, registered=True, created=time.time(), kind="clip",
                    numGaussians=meta_pkg["numGaussians"], fit=_jsonable(summary), take="clipe")
        if people:                                                       # one character of a shot with several people
            meta["group"] = dict(id=_slug(group.strip() or name.strip() or "plano"), name=group.strip() or name.strip() or "plano",
                                 person=int(person), label=who["label"], colour=who["colour"], people=len(people["people"]))
        write_meta(d, meta)
        # Last step, on the finished avatar: the tracking is locked to the clip's own motion (refine.py). It adds
        # to what GNM fitted and can be undone; if it cannot run, the avatar is as GNM tracked it.
        if use_gnm and clip_bytes and refine.available():
            try:
                meta["fit"]["refine"] = refine.refine(d, progress, notes.append)
            except Exception as e:
                notes.append(f"(refino do tracking pela imagem não feito: {e})")
            meta["fit"]["notes"] = list(notes)
            write_meta(d, meta)
        return meta

    try:
        meta = await run_in_threadpool(build)
    except Exception as e:
        if job:
            JOBS[job].update(state="error", message=str(getattr(e, "detail", e)) or type(e).__name__, updated=time.time())
        if isinstance(e, HTTPException):
            raise
        import traceback
        traceback.print_exc()
        raise HTTPException(500, f"{type(e).__name__}: {e}")
    if job:
        JOBS[job].update(state="done", fraction=1.0, updated=time.time())
    return JSONResponse(_jsonable(meta))


@app.get("/api/avatars/{avatar_id}/clip")
def avatar_clip(avatar_id: str):
    """The clip an avatar was made from, when it was kept."""
    for p in sorted(avatar_dir(avatar_id).glob("clip.*")):
        return FileResponse(p)
    raise HTTPException(404, "this avatar has no clip stored")


# The skin's texture with expressions, made in the page from another video of the same person (Textura > "Textura
# com expressões de outro vídeo"): the key frames baked in GNM's UV layout, what each of them did to the face, and
# the same per vertex. Kept with the project so that it is there when the project is opened again; the page writes
# the parts and, last, meta.json, which is what says the set is whole.
EXPR_TEX = "textura_expressoes"
_EXPR_PART = re.compile(r"(meta\.json|bank\.bin\.gz|desc\.bin|layer_\d{3}\.bin\.gz)")


@app.put("/api/avatars/{avatar_id}/exprtex/{name}")
async def put_expression_texture(avatar_id: str, name: str, request: Request):
    if not _EXPR_PART.fullmatch(name):
        raise HTTPException(400, "nome de arquivo inesperado")
    d = avatar_dir(avatar_id) / EXPR_TEX
    d.mkdir(exist_ok=True)
    data = await request.body()
    if len(data) > 64 * 1024 * 1024:
        raise HTTPException(413, "arquivo grande demais")
    if name != "meta.json" and (d / "meta.json").is_file():              # a new set is being written over an old one:
        try:                                                              # the old one stops counting until the new meta arrives
            old = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            if old.get("stamp") != request.headers.get("x-stamp"):
                (d / "meta.json").write_text(json.dumps(dict(old, active=False)), encoding="utf-8")
        except Exception:
            pass
    tmp = d / (name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(d / name)
    return dict(saved=name, bytes=len(data))


@app.get("/api/avatars/{avatar_id}/exprtex/{name}")
def get_expression_texture(avatar_id: str, name: str):
    if not _EXPR_PART.fullmatch(name):
        raise HTTPException(400, "nome de arquivo inesperado")
    p = avatar_dir(avatar_id) / EXPR_TEX / name
    if not p.is_file():
        raise HTTPException(404, "este projeto não tem textura com expressões guardada")
    return FileResponse(p, media_type="application/json" if name.endswith(".json") else "application/octet-stream", headers={"Cache-Control": "no-store"})


EXPORTS = ROOT / "exports"
EXPORT_STEPS = [("render", "Desenhando a malha azul, quadro a quadro", 92), ("encode", "Gerando o vídeo", 8)]
EXPORT_STEPS_CLIP = [("plate", "Lendo os quadros do clipe", 12), ("render", "Desenhando a malha azul sobre o clipe, quadro a quadro", 80),
                     ("encode", "Gerando o vídeo", 8)]


@app.post("/api/avatars/{avatar_id}/export/tracking")
async def export_tracking(avatar_id: str, job: str = Form(""), part: str = Form("head"), background: str = Form("grey")):
    """The fitted mesh of every frame of the avatar's clip, in blue, through the camera of the fit. part: "head"
    (whole, with the eyes) or "face" (the mask of the face alone). background: "grey" (50 % grey, at the size of
    the fit) or "clip" (over the clip itself, at the clip's size). exports/<avatar>_tracking[_rosto][_clipe].mp4,
    or a folder of PNG frames when no video encoder is installed."""
    from starlette.concurrency import run_in_threadpool
    import exporter
    d = avatar_dir(avatar_id)
    job = re.sub(r"[^A-Za-z0-9_-]", "", job)[:64]
    part = "face" if part == "face" else "head"
    over = background == "clip"
    clip = next(iter(sorted(d.glob("clip.*"))), None) if over else None
    if over and clip is None:
        raise HTTPException(400, "este avatar não guardou o clipe de origem: sem ele não há sobre o que desenhar a malha")
    progress = job_progress(job, EXPORT_STEPS_CLIP if over else EXPORT_STEPS)
    name = f"{avatar_id}_tracking{'_rosto' if part == 'face' else ''}{'_clipe' if over else ''}.mp4"

    def work():
        g = gnm()
        track = exporter.load_track(g, d)
        out = exporter.tracking_video(g, track, EXPORTS / name, progress, part=part, clip=clip)
        return track, out
    try:
        track, out = await run_in_threadpool(work)
    except ValueError as e:
        if job:
            JOBS[job].update(state="error", message=str(e), updated=time.time())
        raise HTTPException(400, str(e))
    if job:
        JOBS[job].update(state="done", fraction=1.0, updated=time.time())
    size = track.get("out_size") or (track["width"], track["height"])
    return dict(path=str(out), video=out.is_file(), url=f"/api/exports/{out.name}" if out.is_file() else None, file=name,
                frames=track["frames"], fps=track["fps"], width=size[0], height=size[1], part=part, background="clip" if over else "grey")


def group_members(group_id: str) -> list[tuple[Path, dict]]:
    """The projects that are characters of one shot, in the order P1, P2…"""
    found = []
    for d in sorted(AVATARS.iterdir()) if AVATARS.is_dir() else []:
        try:
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (meta.get("group") or {}).get("id") == group_id:
            found.append((d, meta))
    return sorted(found, key=lambda t: t[1]["group"].get("person", 0))


@app.post("/api/groups/{group_id}/export/tracking")
async def export_group_tracking(group_id: str, job: str = Form(""), part: str = Form("head"), background: str = Form("clip")):
    """The tracking of every character of a shot in one video, each mesh in its colour, over the clip or on
    50 % grey: exports/<shot>_tracking_todos[_rosto][_clipe].mp4."""
    from starlette.concurrency import run_in_threadpool
    import exporter
    members = group_members(re.sub(r"[^a-z0-9-]", "", group_id))
    if len(members) < 1:
        raise HTTPException(404, "este plano não tem personagens")
    job = re.sub(r"[^A-Za-z0-9_-]", "", job)[:64]
    part = "face" if part == "face" else "head"
    over = background == "clip"
    clip = next(iter(sorted(members[0][0].glob("clip.*"))), None) if over else None
    if over and clip is None:
        raise HTTPException(400, "este avatar não guardou o clipe de origem: sem ele não há sobre o que desenhar a malha")
    progress = job_progress(job, EXPORT_STEPS_CLIP if over else EXPORT_STEPS)
    name = f"{group_id}_tracking_todos{'_rosto' if part == 'face' else ''}{'_clipe' if over else ''}.mp4"

    def work():
        g = gnm()
        tracks = [exporter.load_track(g, d) for d, _ in members]
        colours = [tuple(int(m["group"]["colour"][i:i + 2], 16) / 255 for i in (1, 3, 5)) for _, m in members]
        out = exporter.group_tracking_video(g, tracks, colours, EXPORTS / name, progress, part=part, clip=clip)
        return tracks[0], out
    try:
        track, out = await run_in_threadpool(work)
    except ValueError as e:
        if job:
            JOBS[job].update(state="error", message=str(e), updated=time.time())
        raise HTTPException(400, str(e))
    if job:
        JOBS[job].update(state="done", fraction=1.0, updated=time.time())
    size = track.get("out_size") or (track["width"], track["height"])
    return dict(path=str(out), video=out.is_file(), url=f"/api/exports/{out.name}" if out.is_file() else None, file=name,
                frames=track["frames"], fps=track["fps"], width=size[0], height=size[1], part=part, people=len(members),
                background="clip" if over else "grey")


@app.post("/api/avatars/{avatar_id}/export/animated-texture-glb")
async def export_animated_texture_glb(avatar_id: str, poster: UploadFile = File(...), movie: str = Form(""), frames: int = Form(0)):
    """The tracked head made to wear the animated texture: exports/<avatar>_gnm_textura_animada.glb, every part of
    the head on the one material and in the texture's own layout (exporter.atlas_uv), with a first frame of the
    texture inside it (poster), and a script that opens it in Blender with the video in place of that picture."""
    from starlette.concurrency import run_in_threadpool
    import exporter
    d = avatar_dir(avatar_id)
    EXPORTS.mkdir(exist_ok=True)
    still = EXPORTS / f"{avatar_id}_textura_animada.jpg"
    still.write_bytes(await poster.read())
    video = EXPORTS / Path(movie).name if movie else None

    def work():
        g = gnm()
        track = exporter.load_track(g, d)
        plain = EXPORTS / f"{avatar_id}_gnm.glb"
        exporter.write_glb(g, track, plain)
        glb = EXPORTS / f"{avatar_id}_gnm_textura_animada.glb"
        info = exporter.texture_glb(g, plain, still, glb, atlas=True)
        clip = next(iter(sorted(d.glob("clip.*"))), None)
        script = EXPORTS / f"{avatar_id}_blender_textura_animada.py"
        if video is not None and video.is_file():
            exporter.write_movie_script(track, glb, clip, video, frames or info["frames"], script)
        else:
            exporter.write_blender_script(track, glb, clip, script)
        return dict(glb=str(glb), script=str(script), frames=info["frames"], megabytes=info["megabytes"], movie=str(video) if video else "")
    try:
        return await run_in_threadpool(work)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/avatars/{avatar_id}/export/blender")
async def export_blender(avatar_id: str):
    """The tracked head as an animated mesh, exports/<avatar>_gnm.glb (glTF 2.0): shape keys and the head's
    motion keyed on every frame, and the camera of the fit. Blender: File > Import > glTF 2.0."""
    from starlette.concurrency import run_in_threadpool
    import exporter
    d = avatar_dir(avatar_id)

    def work():
        g = gnm()
        track = exporter.load_track(g, d)
        glb = EXPORTS / f"{avatar_id}_gnm.glb"
        info = exporter.write_glb(g, track, glb)
        clip = next(iter(sorted(d.glob("clip.*"))), None)
        script = exporter.write_blender_script(track, glb, clip, EXPORTS / f"{avatar_id}_blender.py")
        return dict(info, script=str(script), background=clip is not None)
    try:
        info = await run_in_threadpool(work)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return dict(info, path=str(EXPORTS / f"{avatar_id}_gnm.glb"), url=f"/api/exports/{avatar_id}_gnm.glb")


@app.post("/api/avatars/{avatar_id}/refine")
async def refine_tracking(avatar_id: str, job: str = Form("")):
    """Refines the avatar's GNM tracking against its own clip (refine.py): the mesh keeps the tracker's slow
    motion and takes its fast motion from the image, so it stops trembling over the clip. Everything made from
    the track afterwards (tracking video, Blender export, clean skin, the mesh over the clip) uses it."""
    from starlette.concurrency import run_in_threadpool
    import refine
    d = avatar_dir(avatar_id)
    job = re.sub(r"[^A-Za-z0-9_-]", "", job)[:64]
    progress = job_progress(job, refine.STEPS)
    notes: list[str] = []
    try:
        stats = await run_in_threadpool(refine.refine, d, progress, notes.append)
    except (ValueError, RuntimeError) as e:
        if job:
            JOBS[job].update(state="error", message=str(e), updated=time.time())
        raise HTTPException(400 if isinstance(e, ValueError) else 500, str(e))
    if job:
        JOBS[job].update(state="done", fraction=1.0, updated=time.time())
    meta = read_meta(d)
    if isinstance(meta.get("fit"), dict):
        meta["fit"]["refine"] = stats
        write_meta(d, meta)
    return dict(stats, notes=notes)


@app.delete("/api/avatars/{avatar_id}/refine")
def unrefine_tracking(avatar_id: str):
    """Back to the tracking exactly as GNM Prediction fitted it."""
    import refine
    d = avatar_dir(avatar_id)
    refine.remove(d)
    meta = read_meta(d)
    if isinstance(meta.get("fit"), dict) and meta["fit"].pop("refine", None) is not None:
        write_meta(d, meta)
    return dict(ok=True)


@app.get("/api/avatars/{avatar_id}/refine/px")
def refine_pixels(avatar_id: str):
    """For the mesh over the clip: per frame and vertex, what the refinement adds on the frame beyond the refined
    pose. Little-endian int16 [frames, vertices, 2], in 1/64 px of the fitted frame."""
    import refine
    data = refine.pixels(avatar_dir(avatar_id))
    if data is None:
        raise HTTPException(404, "este avatar não tem refino de tracking")
    return Response(content=data, media_type="application/octet-stream", headers={"Cache-Control": "no-store"})


def _job_call(job: str, steps: list):
    """(job id, progress, finish) for a route that runs minutes of work on a worker thread."""
    job = re.sub(r"[^A-Za-z0-9_-]", "", job)[:64]
    progress = job_progress(job, steps)

    def finish(error: Exception | None = None):
        if not job:
            return
        if error is None:
            JOBS[job].update(state="done", fraction=1.0, updated=time.time())
        else:
            JOBS[job].update(state="error", message=str(error), updated=time.time())
    return progress, finish


@app.get("/api/avatars/{avatar_id}/texture/info")
def texture_info(avatar_id: str):
    """This avatar's texture (the map of the face): where it came from (None when it has none), and what the avatar
    allows: `tracked` (it has a GNM tracking of a clip: textured mesh), `clip` (the clip is kept: texture from it, composite)."""
    import skin
    d = avatar_dir(avatar_id)
    take = d / "takes" / "clipe.json"
    tracked = False
    if take.is_file():
        try:
            cams = (json.loads(take.read_text(encoding="utf-8")).get("clip") or {}).get("cameras") or [[]]
            tracked = len(cams[0]) >= 29                                 # a GNM Prediction tracking, with the clip's camera
        except Exception:
            tracked = False
    has_clip = bool(list(d.glob("clip.*")))
    return dict(texture=skin.texture_info(d), tracked=tracked, clip=has_clip)


@app.get("/api/avatars/{avatar_id}/texture")
def texture_file(avatar_id: str, preview: int = 0):
    """The map of the face: the PNG as baked, or (preview=1) a lighter copy for the page."""
    import skin
    d = avatar_dir(avatar_id)
    if not (d / skin.TEXTURE).is_file():
        raise HTTPException(404, "este avatar ainda não tem textura")
    if preview:
        return FileResponse(skin.preview(d), media_type="image/jpeg", headers={"Cache-Control": "no-store"})
    return FileResponse(d / skin.TEXTURE, media_type="image/png", headers={"Cache-Control": "no-store"})


@app.post("/api/avatars/{avatar_id}/texture")
async def make_texture(avatar_id: str, source: str = Form("clip"), ready: str = Form(""),
                       file: UploadFile | None = File(None), job: str = Form("")):
    """Makes the avatar's texture, in GNM's UV layout (skin.py).
    source = "clip": from the avatar's own clip, with its own tracking.
    source = "video": from another video of the same person; `ready` names a fit already in gnm_prediction/out
             (the video it was made on is used), or `file` is the video, which GNM Prediction fits first.
    source = "image": `file` is a picture already in GNM's UV layout."""
    from starlette.concurrency import run_in_threadpool
    import gnmfit
    import skin
    d = avatar_dir(avatar_id)
    notes: list[str] = []
    if source == "image":
        if file is None or not file.filename:
            raise HTTPException(400, "nenhuma imagem foi enviada")
        try:
            info = skin.use_image(d, await file.read(), Path(file.filename).name)
        except ValueError as e:
            raise HTTPException(400, str(e))
        return dict(info, notes=notes)
    video = None
    steps = [skin.BAKE_STEP]
    if source == "video":
        steps = skin.FIT_STEPS + steps
        if ready:
            try:
                info = gnmfit.ready_info(ready)
            except ValueError as e:
                raise HTTPException(400, str(e))
            if not info.get("input_found"):
                raise HTTPException(400, f"o vídeo desse ajuste não está mais em {info.get('input')}; escolha o arquivo do vídeo")
            video = Path(info["input"])
        elif file is not None and file.filename:
            name = re.sub(r"[^A-Za-z0-9._ -]", "_", Path(file.filename).name)
            video = ROOT / "clipes" / name
            video.parent.mkdir(exist_ok=True)
            with open(video, "wb") as f:
                while chunk := await file.read(1 << 20):
                    f.write(chunk)
        else:
            raise HTTPException(400, "escolha um vídeo já ajustado ou envie o arquivo do vídeo")
    elif source != "clip":
        raise HTTPException(400, "origem da textura desconhecida")
    progress, finish = _job_call(job, steps)
    try:
        info = await run_in_threadpool(skin.bake, gnm(), d, video, progress, notes.append)
    except (ValueError, RuntimeError) as e:
        finish(e)
        raise HTTPException(400 if isinstance(e, ValueError) else 500, str(e))
    finish()
    return dict(info, notes=notes)


@app.post("/api/avatars/{avatar_id}/texture/export")
def export_texture(avatar_id: str):
    """Copies the map of the face to exports/ and makes the UV guide (GNM's skin chart as a wire, to lay over it)."""
    import skin
    d = avatar_dir(avatar_id)
    if not (d / skin.TEXTURE).is_file():
        raise HTTPException(400, "este avatar ainda não tem textura: crie uma no menu Textura")
    out, guide = skin.export_map(d, avatar_id), skin.uv_guide(gnm())
    return dict(path=str(out), file=out.name, guide=str(guide), guide_file=guide.name, info=skin.texture_info(d))


@app.post("/api/avatars/{avatar_id}/texture/glb")
async def export_textured_mesh(avatar_id: str):
    """The avatar's animated mesh with its texture, for Blender (.glb + script)."""
    from starlette.concurrency import run_in_threadpool
    import skin
    try:
        made = await run_in_threadpool(skin.textured_glb, gnm(), avatar_dir(avatar_id), avatar_id)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return dict(made, file=Path(made["glb"]).name)


@app.post("/api/avatars/{avatar_id}/texture/composite")
async def composite_texture(avatar_id: str, whole: int = Form(0), job: str = Form("")):
    """The texture over the avatar's own clip, lit by the clip itself: only where the clip has blood (whole=0)
    or the skin of the whole face (whole=1). An MP4 and the same frames as PNG, in exports/."""
    from starlette.concurrency import run_in_threadpool
    import skin
    d = avatar_dir(avatar_id)
    if not (d / skin.TEXTURE).is_file():
        raise HTTPException(400, "este avatar ainda não tem textura: crie uma no menu Textura")
    notes: list[str] = []
    progress, finish = _job_call(job, skin.COMPOSITE_STEPS)
    try:
        made = await run_in_threadpool(skin.composite, gnm(), d, avatar_id, bool(whole), progress, notes.append)
    except (ValueError, RuntimeError) as e:
        finish(e)
        raise HTTPException(400 if isinstance(e, ValueError) else 500, str(e))
    finish()
    return dict(made, file=Path(made["video"]).name, notes=notes)


@app.get("/api/settings")
def get_settings():
    """The Configurações tab: what was chosen, and what the machine has."""
    import gnmfit
    import settings
    import installer
    return dict(settings.load(), gnmPrediction=gnmfit.available(), why=None if gnmfit.available() else gnmfit.why_not(),
                install=installer.status())


@app.put("/api/settings")
def put_settings(patch: dict):
    import settings
    try:
        return settings.save(patch)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/models/fetch")
async def fetch_models():
    """Downloads the Studio's own model files that are missing (tools/fetch_models.py), so nothing has to be run by hand."""
    import subprocess
    import sys
    from starlette.concurrency import run_in_threadpool

    def work():
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "fetch_models.py")], cwd=str(ROOT), capture_output=True, text=True,
                           encoding="utf-8", errors="replace", creationflags=flags)
        return r.returncode, (r.stdout + r.stderr).strip().splitlines()[-8:]
    code, tail = await run_in_threadpool(work)
    present = {m: (MODELS / m).exists() for m in REQUIRED_MODELS}
    return dict(ok=all(present.values()), models=present, log=tail, code=code)


@app.get("/api/gnm/install")
def gnm_install_status():
    """Whether GNM Prediction (the Studio's tracker) is installed, piece by piece."""
    import installer
    return installer.status()


@app.post("/api/gnm/install")
async def gnm_install(job: str = Form("")):
    """Installs or repairs GNM Prediction from inside the Studio (installer.py): a Python for it, Google's code,
    its packages, the networks' weights, and a timed run on the chosen device. Minutes, and about 2 GB to download
    the first time. Progress and the tools' own lines are at /api/jobs/{job} (`log`)."""
    from starlette.concurrency import run_in_threadpool
    import installer
    progress, finish = _job_call(job, installer.STEPS)
    job = re.sub(r"[^A-Za-z0-9_-]", "", job)[:64]
    lines: list[str] = []

    def log(line):
        lines.append(str(line)[:300]); del lines[:-200]
        if job:
            JOBS[job]["log"] = lines[-12:]
    try:
        made = await run_in_threadpool(installer.install, progress, log)
    except RuntimeError as e:
        finish(e)
        raise HTTPException(500, str(e))                                 # the tools' own lines stay in the job's log
    finish()
    return dict(made, log=lines[-12:])


@app.post("/api/gnm/test")
async def test_gnm_device(device: str = Form("gpu")):
    """Loads GNM Prediction's networks on the GPU or the CPU and times them (tools/gnm_device_test.py): tens of
    milliseconds per image on a GPU, seconds on a CPU. Says whether the GPU is really the one working."""
    from starlette.concurrency import run_in_threadpool
    import gnmfit
    import skin
    if device not in ("gpu", "cpu"):
        raise HTTPException(400, "dispositivo desconhecido")
    if not gnmfit.available():
        raise HTTPException(503, gnmfit.why_not())
    got: dict = {}

    def on_line(line):
        if line.startswith("resultado "):
            got.update(json.loads(line[10:]))
            return True
        return False
    try:
        await run_in_threadpool(skin._run, [gnmfit.PYTHON, ROOT / "tools" / "gnm_device_test.py", device], on_line, "o teste das redes")
    except RuntimeError as e:
        raise HTTPException(500, str(e))
    if got.get("error"):
        import installer
        got["error"] = installer.network_error(str(got["error"]), device).rstrip(".")
    return got or dict(device=device, ok=False, error="o teste terminou sem resultado")


@app.post("/api/exports/frames")
async def export_frames(frames: list[UploadFile] = File(...), job: str = Form(...)):
    """Frames the page rendered for "Vídeo do que está na tela", a batch at a time (see /api/exports/encode)."""
    job = re.sub(r"[^A-Za-z0-9_-]", "", job)[:64] or "video"
    d = EXPORTS / f"_frames_{job}"
    d.mkdir(parents=True, exist_ok=True)
    for f in frames:
        name = Path(f.filename or "").name
        if re.fullmatch(r"\d{1,8}\.(jpg|png)", name):
            (d / name).write_bytes(await f.read())
    return dict(frames=len(list(d.iterdir())))


@app.post("/api/exports/encode")
async def export_encode(job: str = Form(...), fps: float = Form(...), name: str = Form("video")):
    """Turns the frames sent to /api/exports/frames into exports/<name>.mp4: one picture per frame of the
    timeline, so the video lasts exactly frames / fps however slowly the page rendered them."""
    from starlette.concurrency import run_in_threadpool
    import exporter
    job = re.sub(r"[^A-Za-z0-9_-]", "", job)[:64] or "video"
    name = re.sub(r"[^A-Za-z0-9_-]", "_", name)[:80] or "video"
    d = EXPORTS / f"_frames_{job}"
    if not d.is_dir() or not any(d.iterdir()):
        raise HTTPException(400, "nenhum quadro foi recebido para este vídeo")
    count = len(list(d.iterdir()))
    out = await run_in_threadpool(exporter.encode, d, EXPORTS / f"{name}.mp4", float(fps))
    return dict(path=str(out), video=out.is_file(), url=f"/api/exports/{out.name}" if out.is_file() else None, file=out.name,
                frames=count, fps=float(fps), seconds=round(count / float(fps), 2))


@app.get("/api/exports/{name}")
def export_file(name: str):
    p = EXPORTS / name
    if "/" in name or "\\" in name or name.startswith(".") or not p.is_file():
        raise HTTPException(404, "no such export")
    return FileResponse(p, filename=name)


@app.post("/api/driver/gnm")
async def driver_gnm(video: UploadFile = File(...), duration: float = Form(0.0), job: str = Form("")):
    """A take from another video, to drive the avatar: the video is tracked by GNM Prediction (driver.py).
    Minutes on the GPU for a new video; a video already fitted (same file name) is read back at once.
    `duration`: the video's length in seconds as the page sees it, to time the fitted frames."""
    from starlette.concurrency import run_in_threadpool
    import driver
    name = re.sub(r"[^A-Za-z0-9._ -]", "_", Path(video.filename or "video.mp4").name)
    source = ROOT / "clipes" / name
    source.parent.mkdir(exist_ok=True)
    with open(source, "wb") as f:
        while chunk := await video.read(1 << 20):
            f.write(chunk)
    job = re.sub(r"[^A-Za-z0-9_-]", "", job)[:64]
    progress = job_progress(job, driver.STEPS)
    notes: list[str] = []
    try:
        take = await run_in_threadpool(driver.track_video, gnm(), source, float(duration), progress, notes.append)
    except (ValueError, RuntimeError) as e:
        if job:
            JOBS[job].update(state="error", message=str(e), updated=time.time())
        raise HTTPException(400 if isinstance(e, ValueError) else 500, str(e))
    if job:
        JOBS[job].update(state="done", fraction=1.0, updated=time.time())
    take["report"]["notes"] = notes
    return JSONResponse(_jsonable(take))


@app.get("/api/avatars/{avatar_id}/package")
def package(avatar_id: str):
    d = avatar_dir(avatar_id)
    return FileResponse(d / "avatar.gsa", media_type="application/octet-stream", headers={"Cache-Control": "no-store"})


@app.post("/api/avatars/{avatar_id}/reset")
def reset(avatar_id: str):
    """Back to the unregistered preview, to redo the registration from another view."""
    d = avatar_dir(avatar_id)
    meta = read_meta(d)
    return build_raw(d, meta.get("name", avatar_id), avatar_id)


@app.get("/api/script")
def expression_script():
    """The 10 s expression script (20 expressions in 11 slots) as a take."""
    import script
    from sampler import Samplers
    sp = MODELS / "gnm_samplers_web.bin"
    if not sp.exists():
        raise HTTPException(503, "Falta models/gnm_samplers_web.bin: os modelos do Studio não foram baixados por completo.")
    return script.build_take(gnm(), Samplers(sp), script.load_controls(MODELS))


@app.get("/api/tela")
def tela_status():
    """Tela (MiniMax-H3 without ComfyUI): installed or not, and the prompt pictures are asked with."""
    import settings
    import tela
    saved = settings.load()
    return dict(tela.status(), prompt=saved.get("tela_prompt") or tela.PROMPT, videoPrompt=saved.get("tela_video_prompt") or tela.VIDEO_PROMPT,
                args=saved.get("tela_args") or "")


@app.post("/api/tela/install")
async def tela_install(job: str = Form("")):
    """Installs Tela with its own installer, has it download MiniMax-H3, and fetches the Face Motion LoRA."""
    from starlette.concurrency import run_in_threadpool
    import tela
    job = re.sub(r"[^A-Za-z0-9_-]", "", job)[:64]
    progress = job_progress(job, tela.STEPS)
    tail: list[str] = []
    try:
        state = await run_in_threadpool(lambda: tela.install(progress, lambda line: (tail.append(line), tail.__delitem__(slice(0, -8)))))
    except RuntimeError as e:
        message = f"{e}" + (" — " + " | ".join(tail[-4:]) if tail else "")
        if job:
            JOBS[job].update(state="error", message=message, updated=time.time())
        raise HTTPException(500, message[:900])
    if job:
        JOBS[job].update(state="done", fraction=1.0, updated=time.time())
    return state


async def _tela_person(work: Path, ref: UploadFile | None, avatar: str) -> Path:
    """The picture of the person for H3: the one sent (a frame of the clip, or a photo), else the project's base frame."""
    if ref is not None:
        suffix = Path(ref.filename or "").suffix.lower()
        person = work / f"ref{suffix if suffix in ('.png', '.jpg', '.jpeg', '.webp') else '.png'}"
        person.write_bytes(await ref.read())
        return person
    photo = avatar_dir(avatar) / "photo.png" if avatar else None
    if photo is None or not photo.is_file():
        raise HTTPException(400, "falta a imagem da pessoa: abra o clipe do projeto ao lado do avatar")
    (work / "ref.png").write_bytes(photo.read_bytes())
    return work / "ref.png"


async def _tela_run(kind: str, guide_bytes: bytes, ref: UploadFile | None, avatar: str, width: int, height: int, frames: int, seed: int,
                    prompt: str, args: str) -> dict:
    from starlette.concurrency import run_in_threadpool
    import settings
    import tela
    video = kind == "video"
    ext = ".mp4" if video else ".png"
    stamp = f"{int(time.time() * 1000):x}"
    work = tela.HOME / "work" / stamp
    work.mkdir(parents=True, exist_ok=True)
    name = f"{re.sub(r'[^A-Za-z0-9_-]', '', avatar)[:60] or 'facial'}_h3_{stamp}{ext}"
    t0 = time.time()
    try:
        (work / f"guide{ext}").write_bytes(guide_bytes)
        person = await _tela_person(work, ref, avatar)
        await run_in_threadpool(lambda: tela.render(person, work / f"guide{ext}", work / f"out{ext}", int(width), int(height), int(seed),
                                                    prompt, args, frames=int(frames) if video else 1))
        (EXPORTS / name).write_bytes((work / f"out{ext}").read_bytes())
        default = tela.VIDEO_PROMPT if video else tela.PROMPT
        settings.save({"tela_video_prompt" if video else "tela_prompt": prompt.strip() if prompt.strip() != default else "", "tela_args": args.strip()})
    except RuntimeError as e:
        raise HTTPException(500, str(e))
    finally:
        shutil.rmtree(work, ignore_errors=True)               # the pictures of this one request
    return dict(url=f"/api/exports/{name}", file=name, path=str(EXPORTS / name), seconds=round(time.time() - t0, 1), video=video)


@app.post("/api/tela/render")
async def tela_render(guide: UploadFile = File(...), ref: UploadFile | None = File(None), avatar: str = Form(""),
                      width: int = Form(768), height: int = Form(1024), seed: int = Form(0), prompt: str = Form(""),
                      args: str = Form("")):
    """One picture from H3: the person of `ref` (a frame of the clip or a photo; without it, the project's base frame) in
    the pose and expression of the blue GNM head in `guide`. Saved in exports/ as <project>_h3_<n>.png."""
    return await _tela_run("image", await guide.read(), ref, avatar, width, height, 1, seed, prompt, args)


@app.post("/api/tela/video")
async def tela_video(guide: str = Form(...), ref: UploadFile | None = File(None), avatar: str = Form(""),
                     width: int = Form(640), height: int = Form(640), frames: int = Form(...), seed: int = Form(0),
                     prompt: str = Form(""), args: str = Form("")):
    """A new take of the actor from H3: the person of `ref` performing what the blue GNM head does in the guide video
    (`guide`: a file of exports/, recorded by the page from the edited take). Saved in exports/ as <project>_h3_<n>.mp4."""
    source = EXPORTS / Path(guide).name
    if source.suffix.lower() != ".mp4" or not source.is_file():
        raise HTTPException(400, "o vídeo-guia não foi encontrado")
    return await _tela_run("video", source.read_bytes(), ref, avatar, width, height, max(2, frames), seed, prompt, args)


# ---- a character: the animation of a take on any sculpt (server/retarget.py) -------------------------
CHARACTERS = ROOT / "personagens"


def character_dir(char_id: str) -> Path:
    d = CHARACTERS / re.sub(r"[^A-Za-z0-9_-]", "", char_id)[:80]
    if not char_id or not (d / "mesh.npz").is_file():
        raise HTTPException(404, "personagem não encontrado")
    return d


def _mesh_bytes(V: np.ndarray, F: np.ndarray) -> bytes:
    return np.array([len(V), len(F)], np.uint32).tobytes() + V.astype(np.float32).tobytes() + F.astype(np.uint32).tobytes()


@app.get("/api/characters")
def characters():
    out = []
    for d in sorted(CHARACTERS.glob("*/meta.json")):
        meta = json.loads(d.read_text(encoding="utf-8"))
        marks = d.parent / "landmarks.json"
        out.append(dict(meta, landmarks=len(json.loads(marks.read_text())) if marks.is_file() else 0, fitted=(d.parent / "fit.npz").is_file()))
    return out


@app.post("/api/characters")
async def character_new(file: UploadFile = File(...)):
    """Keeps a sculpt (.obj, .glb or binary .stl) as a character: its triangles, for the picker and the fit."""
    from starlette.concurrency import run_in_threadpool
    import retarget
    name = Path(file.filename or "personagem").name
    base = _slug(Path(name).stem) or "personagem"
    char_id, k = base, 2
    while (CHARACTERS / char_id).exists():
        char_id, k = f"{base}-{k}", k + 1
    d = CHARACTERS / char_id
    d.mkdir(parents=True)
    src = d / f"original{Path(name).suffix.lower()}"
    src.write_bytes(await file.read())
    try:
        V, F = await run_in_threadpool(retarget.read_mesh, src)
    except Exception as e:
        shutil.rmtree(d, ignore_errors=True)                  # nothing of a file that could not be read is kept
        raise HTTPException(400, str(e) if isinstance(e, ValueError) else f"não consegui ler a malha de {name}")
    np.savez(d / "mesh.npz", V=V, F=F)
    meta = dict(id=char_id, name=Path(name).stem, file=name, vertices=int(len(V)), triangles=int(len(F)))
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


@app.get("/api/characters/gnm/mesh")
def character_gnm_mesh():
    g = gnm()
    return Response(_mesh_bytes(g.template, g.triangles[(g.component_id[g.triangles] == 0).all(1)]), media_type="application/octet-stream")


@app.get("/api/characters/gnm/landmarks")
def character_gnm_landmarks():
    import retarget
    g = gnm()
    return dict(groups=[dict(name=name, ids=ids) for name, ids in retarget.GROUPS],
                positions={str(v): g.template[v].round(5).tolist() for v in retarget.LANDMARKS})


@app.get("/api/characters/{char_id}/mesh")
def character_mesh(char_id: str):
    m = np.load(character_dir(char_id) / "mesh.npz")
    return Response(_mesh_bytes(m["V"], m["F"]), media_type="application/octet-stream")


@app.get("/api/characters/{char_id}/landmarks")
def character_landmarks(char_id: str):
    f = character_dir(char_id) / "landmarks.json"
    return json.loads(f.read_text()) if f.is_file() else {}


@app.put("/api/characters/{char_id}/landmarks")
def character_landmarks_put(char_id: str, marks: dict = Body(...)):
    import retarget
    clean = {str(int(k)): [float(x) for x in v][:3] for k, v in marks.items() if int(k) in retarget.LANDMARKS and len(v) == 3}
    (character_dir(char_id) / "landmarks.json").write_text(json.dumps(clean), encoding="utf-8")
    return dict(landmarks=len(clean))


@app.post("/api/characters/{char_id}/fit")
async def character_fit(char_id: str):
    """Fits the GNM head to the sculpt by the picked points and ties the sculpt to the skin mask."""
    from starlette.concurrency import run_in_threadpool
    import retarget
    d = character_dir(char_id)
    marks = json.loads((d / "landmarks.json").read_text()) if (d / "landmarks.json").is_file() else {}
    m = np.load(d / "mesh.npz")
    g = gnm()

    def work():
        fitted = retarget.fit(g, m["V"], m["F"], {int(k): np.array(v) for k, v in marks.items()})
        binding = retarget.bind(fitted, m["V"])
        return fitted, binding
    try:
        fitted, binding = await run_in_threadpool(work)
    except ValueError as e:
        raise HTTPException(400, str(e))
    mask = fitted["mask"]
    np.savez(d / "fit.npz", X=fitted["X"], size=fitted["size"], **{f"b_{k}": v for k, v in binding.items()})
    return dict(fitted["stats"], moving=int(len(binding["vertex"])), vertices=int(len(m["V"])),
                wire=dict(points=fitted["X"][mask["verts"]].astype(np.float32).round(5).reshape(-1).tolist(), edges=mask["edges"].reshape(-1).tolist()))


@app.post("/api/characters/{char_id}/export")
async def character_export(char_id: str, payload: dict = Body(...)):
    """The take the page sends ({fps, active, frames: [[values]], rest?, name?}) on the character: exports/<name>.glb."""
    from starlette.concurrency import run_in_threadpool
    import retarget
    d = character_dir(char_id)
    if not (d / "fit.npz").is_file():
        raise HTTPException(400, "ajuste o personagem antes de exportar")
    g = gnm()
    frames = np.array(payload.get("frames") or [], np.float64)
    active = np.array(payload.get("active") or [], np.int64)
    if frames.ndim != 2 or len(frames) < 1 or frames.shape[1] != len(active) or not len(active) or active.min() < 0 or active.max() >= g.expression_dim:
        raise HTTPException(400, "a tomada não tem expressões para passar ao personagem")
    m, f = np.load(d / "mesh.npz"), np.load(d / "fit.npz")
    fitted = dict(X=f["X"], size=float(f["size"]), mask=retarget.skin_mask(g))
    binding = {k[2:]: f[k] for k in f.files if k.startswith("b_")}
    rest = payload.get("rest")
    name = f"{_slug(str(payload.get('name') or 'tomada'))[:60] or 'tomada'}_{d.name}.glb"

    def work():
        anim = retarget.animate(g, fitted, binding, active, frames, int(rest) if rest is not None else None)
        return retarget.write_glb(m["V"], m["F"], binding, anim, float(payload.get("fps") or 24), EXPORTS / name, d.name)
    info = await run_in_threadpool(work)
    return dict(info, file=name, url=f"/api/exports/{name}")


SPEECH_CONTROLS = {"jawOpen": ("jawOpen",), "pucker": ("pucker",), "funnel": ("funnel",), "stretch": ("stretchL", "stretchR"),
                   "lipsPress": ("lipsPress",), "upperLipUp": ("upperLipUp",), "lowerLipDown": ("lowerLipDown",)}


@app.post("/api/speech/take")
def speech_take(payload: dict = Body(...)):
    """A take from speech: the page analyses the audio (web/src/lipsync.js) and sends, for each frame, how much of
    each mouth control (SPEECH_CONTROLS) the sound asks for; this turns them into the take the timeline plays, on
    the rig's own controls. payload: {fps, name, frames: [{jawOpen, pucker, funnel, stretch, lipsPress, ...}]}."""
    import script
    controls = script.load_controls(MODELS)
    g = gnm()
    frames = payload.get("frames") or []
    if not frames or len(frames) > 20000:
        raise HTTPException(400, "nenhum quadro de fala foi enviado")
    E = np.zeros((len(frames), len(g.expression_names)), np.float64)
    for f, frame in enumerate(frames):
        for name, parts in SPEECH_CONTROLS.items():
            w = float(frame.get(name, 0) or 0)
            if w:
                for part in parts:
                    c = controls[part]
                    E[f, np.asarray(c["index"], int)] += np.asarray(c["value"], float) * w
    active = np.nonzero(np.abs(E).max(0) > 1e-6)[0]
    return {"name": str(payload.get("name") or "Fala")[:80], "fps": float(payload.get("fps") or 24), "active": active.tolist(),
            "frames": [{"e": [round(float(x), 4) for x in row]} for row in E[:, active]], "neutralBase": True, "speech": True}


@app.get("/api/avatars/{avatar_id}/takes")
def list_takes(avatar_id: str):
    d = avatar_dir(avatar_id) / "takes"
    return sorted(p.stem for p in d.glob("*.json")) if d.exists() else []


@app.get("/api/avatars/{avatar_id}/takes/{name}")
def get_take(avatar_id: str, name: str):
    p = avatar_dir(avatar_id) / "takes" / f"{slug(name)}.json"
    if not p.exists():
        raise HTTPException(404, "no such take")
    return FileResponse(p, media_type="application/json", headers={"Cache-Control": "no-store"})


@app.put("/api/avatars/{avatar_id}/takes/{name}")
def put_take(avatar_id: str, name: str, payload: dict = Body(...)):
    d = avatar_dir(avatar_id) / "takes"
    d.mkdir(exist_ok=True)
    (d / f"{slug(name)}.json").write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return dict(ok=True, name=slug(name))


app.mount("/models", StaticFiles(directory=MODELS), name="models")
class FreshStatic(StaticFiles):
    """The page's own files, always revalidated: without this a browser can keep running yesterday's
    script against today's page, and new buttons do nothing."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/", FreshStatic(directory=WEB, html=True), name="web")
