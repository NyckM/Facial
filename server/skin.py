"""The skin texture of a clip avatar (the "map of the face", in GNM's UV layout) and what is made with it.

An avatar holds at most one texture, avatars/<id>/pele.png (with pele.json saying where it came from):

    make it      bake()       from the avatar's own clip, with its own tracking (refined when it has that), or
                              from another video of the same person (GNM Prediction fits it first; a video
                              already fitted is not fitted again)
                 use_image()  or take a picture already in GNM's UV layout (a map exported here and retouched)
    use it       export_map()    the PNG, into exports/
                 uv_guide()      the wire of GNM's skin chart, to paint over
                 textured_glb()  the avatar's animated mesh with the texture, for Blender
                 composite()     the texture over the avatar's own clip, lit by the clip (tools/relight_composite.py)

Baking and compositing need OpenCV and run in GNM Prediction's environment (.venv-gnm), like the tracker.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

import exporter
import gnmfit
from gnmw import GNMHead

ROOT = gnmfit.ROOT
EXPORTS = ROOT / "exports"
TEXTURE, INFO = "pele.png", "pele.json"
FIT_STEPS = [("track", "GNM Prediction no vídeo: achando e seguindo o rosto", 8),
             ("calibrate", "GNM Prediction no vídeo: formato da cabeça e câmera", 26),
             ("temporal", "GNM Prediction no vídeo: pose quadro a quadro", 36)]
BAKE_STEP = ("bake", "Montando o mapa do rosto: cada ponto da pele tirado do quadro que o vê melhor", 10)
COMPOSITE_STEPS = [("glb", "Aplicando a textura na malha do avatar", 2),
                   ("composite", "Compondo a textura sobre o clipe do avatar, com a luz da cena", 18)]
BAR = gnmfit.BAR
COUNT = re.compile(r"^(vista|quadro|passo) (\d+) de (\d+)")


def _run(cmd: list, on_line, what: str) -> None:
    env = dict(os.environ, GNM_CACHE_DIR=str(ROOT / "models" / "gnm_cache"), TF_CPP_MIN_LOG_LEVEL="2",
               PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    proc = subprocess.Popen([str(c) for c in cmd], cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    tail, buf = [], b""
    while True:
        chunk = proc.stdout.read(256)
        if not chunk:
            break
        buf += chunk
        *lines, buf = re.split(rb"[\r\n]", buf)
        for raw in lines:
            line = raw.decode("utf-8", "replace").strip()
            if not line or line.startswith(("INFO:", "WARNING: [", "I0000", "E0000", "W0000")) or "litert" in line:
                continue
            if not on_line(line):
                tail.append(line); del tail[:-30]
    if proc.wait() != 0:
        gpu = next((line for line in reversed(tail) if line.startswith("GPU indisponível")), None)
        raise RuntimeError(gpu or f"{what} falhou: " + " | ".join(tail[-5:]))


def fit_video(video: Path, progress, log) -> Path:
    """Folder with GNM Prediction's fit of `video`; an existing one for the same file name is reused."""
    out = gnmfit.OUT / video.stem
    try:
        gnmfit.ready_info(video.stem)
        log(f"ajuste já existente reaproveitado: gnm_prediction/out/{video.stem}")
        return out
    except ValueError:
        pass
    if not gnmfit.available():
        raise RuntimeError("GNM Prediction: " + gnmfit.why_not())

    def on_line(line):
        m = BAR.match(line)
        if m:
            step = next((key for start, key in gnmfit.STAGES if m.group(1).startswith(start)), None)
            if step:
                progress(step, int(m.group(2)), int(m.group(3)))
            return True
        if line.startswith(("Redes em", "As redes pediram")):
            log(line)
        return False
    import settings
    progress("track")
    _run([gnmfit.PYTHON, gnmfit.SCRIPT, "--input", video, "--out", gnmfit.OUT, "--steps", "0.35", "--max-side", "1920",
          "--target-frames", "125", "--no-overlay", "--accelerator", settings.gnm_device()], on_line, "o GNM Prediction no vídeo")
    gnmfit.ready_info(video.stem)                                        # raises with the reason if the fit is not usable
    return out


def sharpest(fit_dir: Path) -> list:
    """Extra argument for the baker when the fit was made on a reduced copy of a clip and its summary names the
    full-size original ("pixels"): same frames, more pixels, and the texture is only as sharp as its source.
    The baker checks that the two files really have the same frames (it has OpenCV; this Python may not)."""
    try:
        named = json.loads((fit_dir / "summary.json").read_text(encoding="utf-8")).get("pixels")
    except Exception:
        named = None
    if not named:
        return []
    full = Path(named) if Path(named).is_absolute() else ROOT / named
    return ["--pixels", full] if full.exists() else []


def _counted(progress, log, step, note=""):
    result: dict = {}

    def on_line(line):
        m = COUNT.match(line)
        if m:
            progress(step, int(m.group(2)), int(m.group(3)))
            return True
        if line.startswith("resultado "):
            try:
                result.update(json.loads(line[10:]))
            except ValueError:
                pass
            return True
        if note and line.startswith(note):
            log(line)                                                    # what the tool chose, for the result's notes
        return False
    on_line.result = result
    return on_line


def texture_info(avatar_dir: Path) -> dict | None:
    """Where this avatar's texture came from, or None when it has none."""
    if not (avatar_dir / TEXTURE).is_file():
        return None
    try:
        return json.loads((avatar_dir / INFO).read_text(encoding="utf-8"))
    except Exception:
        return dict(kind="?", source="?", size=0)


def _keep(avatar_dir: Path, info: dict) -> dict:
    info = dict(info, created=time.time())
    (avatar_dir / INFO).write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    (avatar_dir / "pele_previa.jpg").unlink(missing_ok=True)
    return info


def bake(g: GNMHead, avatar_dir: Path, video: Path | None = None, progress=lambda *_: None, log=lambda *_: None) -> dict:
    """Makes the avatar's texture. video None: from the avatar's own clip and tracking. Otherwise from that video."""
    out = avatar_dir / "pele.tmp.png"
    if video is None:
        exporter.load_track(g, avatar_dir)                               # raises ValueError for avatars without a GNM tracking
        if not list(avatar_dir.glob("clip.*")):
            raise ValueError("este avatar não guardou o clipe de origem: sem a imagem não há textura a tirar dele")
        progress("bake")
        on = _counted(progress, log, "bake")
        _run([gnmfit.PYTHON, ROOT / "tools" / "bake_texture.py", avatar_dir, "-", out, "--views", "80", "--sharp", "8"], on, "a montagem da textura")
        info = dict(kind="clip", source="clipe deste avatar")
    else:
        fit_dir = fit_video(video, progress, log)
        progress("bake")
        on = _counted(progress, log, "bake", "pixels da pele")
        _run([gnmfit.PYTHON, ROOT / "tools" / "bake_texture.py", fit_dir / "fit.npz", video, out, "--views", "80", "--sharp", "8",
              *sharpest(fit_dir)], on, "a montagem da textura")
        info = dict(kind="video", source=video.name, fit=fit_dir.name)
    if not out.is_file():
        raise RuntimeError("a montagem da textura terminou sem resultado")
    out.replace(avatar_dir / TEXTURE)
    seen = out.with_name("pele.tmp_visto.png")
    if seen.is_file():
        seen.replace(avatar_dir / "pele_visto.png")
    return _keep(avatar_dir, dict(info, **on.result))


def use_image(avatar_dir: Path, data: bytes, name: str) -> dict:
    """A picture in GNM's UV layout becomes the avatar's texture (for a map exported here and retouched elsewhere)."""
    import io
    from PIL import Image
    try:
        img = Image.open(io.BytesIO(data)); img.load()
    except Exception as e:
        raise ValueError(f"não consegui ler a imagem: {e}")
    if img.width != img.height:
        raise ValueError(f"o mapa do rosto é quadrado (layout UV do GNM); esta imagem tem {img.width} × {img.height}")
    if img.width < 512:
        raise ValueError("imagem pequena demais para um mapa do rosto (mínimo 512 × 512)")
    img.convert("RGB").save(avatar_dir / TEXTURE, compress_level=3)
    (avatar_dir / "pele_visto.png").unlink(missing_ok=True)
    return _keep(avatar_dir, dict(kind="image", source=name, size=img.width))


def preview(avatar_dir: Path, side: int = 2048) -> Path:
    """A lighter copy of the texture for the page (the viewport and the map's window)."""
    from PIL import Image
    src, out = avatar_dir / TEXTURE, avatar_dir / "pele_previa.jpg"
    if not out.is_file() or out.stat().st_mtime < src.stat().st_mtime:
        img = Image.open(src).convert("RGB")
        if img.width > side:
            img = img.resize((side, side), Image.LANCZOS)
        img.save(out, quality=92)
    return out


def export_map(avatar_dir: Path, avatar_id: str) -> Path:
    EXPORTS.mkdir(exist_ok=True)
    out = EXPORTS / f"{avatar_id}_mapa_do_rosto.png"
    shutil.copyfile(avatar_dir / TEXTURE, out)
    return out


def uv_guide(g: GNMHead, side: int = 4096) -> Path:
    """The wire of GNM's skin chart on a transparent square: lay it over the map to see where each part of the face is."""
    from PIL import Image, ImageDraw
    from gnmw import read_container
    EXPORTS.mkdir(exist_ok=True)
    out = EXPORTS / "gnm_mapa_uv_guia.png"
    if out.is_file():
        return out
    _, s = read_container(ROOT / "models" / "gnm_head_uvs.bin")
    uv, src, tris = s["vertex_uvs"].astype(np.float64), s["uv_source"].astype(int), s["uv_triangles"].astype(int).reshape(-1, 3)
    quads = np.asarray(g.quads).reshape(-1, 4)
    real = set()
    for q in quads:                                                      # the mesh's own edges, not the diagonals of the triangulation
        for i in range(4):
            a, b = int(q[i]), int(q[(i + 1) % 4])
            real.add((min(a, b), max(a, b)))
    skin = g.component_id[src[tris[:, 0]]] == 0
    P = np.stack([uv[:, 0] * side, (1.0 - uv[:, 1]) * side], 1)
    img = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    done = set()
    for t in tris[skin]:
        for i in range(3):
            a, b = int(t[i]), int(t[(i + 1) % 3])
            key = (min(a, b), max(a, b))
            ma, mb = int(src[a]), int(src[b])
            if key in done or (min(ma, mb), max(ma, mb)) not in real:
                continue
            done.add(key)
            draw.line([tuple(P[a]), tuple(P[b])], fill=(40, 170, 255, 255), width=max(1, side // 2048))
    img.save(out, compress_level=3)
    return out


def textured_glb(g: GNMHead, avatar_dir: Path, avatar_id: str) -> dict:
    """The avatar's animated mesh with its texture (.glb) and the script that opens it in Blender."""
    from PIL import Image
    if not (avatar_dir / TEXTURE).is_file():
        raise ValueError("este avatar ainda não tem textura: crie uma no menu Textura")
    track = exporter.load_track(g, avatar_dir)
    EXPORTS.mkdir(exist_ok=True)
    jpg = EXPORTS / f"{avatar_id}_pele.tmp.jpg"
    Image.open(avatar_dir / TEXTURE).convert("RGB").save(jpg, quality=95)
    plain = EXPORTS / f"{avatar_id}_gnm.glb"
    exporter.write_glb(g, track, plain)
    glb = EXPORTS / f"{avatar_id}_gnm_textura.glb"
    info = exporter.texture_glb(g, plain, jpg, glb)
    jpg.unlink(missing_ok=True)
    clip = next(iter(sorted(avatar_dir.glob("clip.*"))), None)
    script = exporter.write_blender_script(track, glb, clip, EXPORTS / f"{avatar_id}_blender_textura.py")
    return dict(glb=str(glb), script=str(script), frames=info["frames"], megabytes=info["megabytes"], refined=bool(track.get("refine")))


def composite(g: GNMHead, avatar_dir: Path, avatar_id: str, whole: bool = False, progress=lambda *_: None, log=lambda *_: None) -> dict:
    """The texture over the avatar's own clip, lit by the clip. whole: the skin of the whole face; otherwise only where
    the clip has blood. An MP4 and the same frames as PNG."""
    clip = next(iter(sorted(avatar_dir.glob("clip.*"))), None)
    if clip is None:
        raise ValueError("este avatar não guardou o clipe de origem: sem ele não há sobre o que compor a textura")
    progress("glb")
    made = textured_glb(g, avatar_dir, avatar_id)
    progress("composite")
    tag = "rosto_texturizado" if whole else "rosto_limpo"
    out = EXPORTS / f"{avatar_id}_{tag}.mp4"
    stills = EXPORTS / f"{avatar_id}_{tag}_png"                           # lossless: the MP4's compression softens the skin
    _run([gnmfit.PYTHON, ROOT / "tools" / "relight_composite.py", made["glb"], clip, out, "--png", stills, *(["--whole-face"] if whole else [])],
         _counted(progress, log, "composite", ("malha presa", "sangue mapeado")), "a composição sobre o clipe")
    return dict(made, video=str(out), stills=str(stills), whole=whole)
