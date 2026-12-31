"""The Studio's side of the tracking refinement (tools/refine_track.py does the work, with OpenCV, in GNM
Prediction's environment; this Python has none).

A clip avatar tracked by GNM Prediction keeps what GNM fitted untouched; the refinement is a file beside it,
avatars/<id>/refine.npz, and a short entry in the avatar's take (clip.refine: the refined pose of every frame,
for the page). exporter.load_track() adds it on top, so the tracking video, the Blender export and the
clean-skin composite all come out refined; the page's mesh over the clip does too.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

import gnmfit
from skin import COUNT, _run

ROOT = Path(__file__).resolve().parent.parent
STEP = ("refine", "Refinando o tracking: prendendo a malha ao movimento real da imagem", 6)
STEPS = [STEP]
RESULT = re.compile(r"^resultado (\{.*\})\s*$")


def available() -> bool:
    return gnmfit.available()


def status(avatar: Path) -> dict | None:
    """What the refinement of this avatar did, or None when there is none."""
    p = avatar / "refine.npz"
    if not p.is_file():
        return None
    try:
        with np.load(p) as z:
            return json.loads(str(z["stats"]))
    except Exception:
        return None


def _take_entry(avatar: Path, stats: dict | None) -> None:
    """clip.refine in the avatar's take: the refined pose per frame ([Rm(9), T(3)], as in clip.cameras[13:25])
    and the numbers of the step. stats None removes it."""
    p = avatar / "takes" / "clipe.json"
    take = json.loads(p.read_text(encoding="utf-8"))
    clip = take.get("clip") or {}
    if stats is None:
        clip.pop("refine", None)
    else:
        with np.load(avatar / "refine.npz") as z:
            pose = np.concatenate([z["Rm"].reshape(len(z["Rm"]), 9), z["T"]], 1)
        clip["refine"] = dict(stats, pose=[[round(float(x), 7) for x in row] for row in pose])
    take["clip"] = clip
    p.write_text(json.dumps(take, separators=(",", ":")), encoding="utf-8")


def refine(avatar: Path, progress=lambda *_: None, log=lambda *_: None) -> dict:
    """Runs the refinement on a clip avatar and registers it. Returns its numbers."""
    if not available():
        raise ValueError("o refino usa o ambiente do GNM Prediction: " + gnmfit.why_not())
    if not (avatar / "takes" / "clipe.json").is_file():
        raise ValueError("este avatar não veio de um clipe: não há tracking para refinar")
    if not list(avatar.glob("clip.*")):
        raise ValueError("este avatar não guardou o clipe de origem: sem a imagem não há como refinar o tracking")
    cams = (json.loads((avatar / "takes" / "clipe.json").read_text(encoding="utf-8")).get("clip") or {}).get("cameras") or [[]]
    if len(cams[0]) < 29:
        raise ValueError("este avatar é de uma versão antiga do Studio e não tem o tracking do GNM Prediction para refinar")
    got: dict = {}

    def on_line(line):
        m = COUNT.match(line)
        if m:
            progress("refine", int(m.group(2)), int(m.group(3)))
            return True
        r = RESULT.match(line)
        if r:
            got.update(json.loads(r.group(1)))
            return True
        if line.startswith("clipe e tracking estavam"):
            log(line)
        return False

    progress("refine")
    tmp = avatar / "refine.tmp.npz"
    _run([gnmfit.PYTHON, ROOT / "tools" / "refine_track.py", avatar, "--out", tmp], on_line, "o refino do tracking")
    if not got or not tmp.is_file():
        raise RuntimeError("o refino do tracking terminou sem resultado")
    tmp.replace(avatar / "refine.npz")
    _take_entry(avatar, got)
    log(f"tracking refinado pela imagem: a malha tremia {got['tremble_before_px']:.2f} px por quadro contra o movimento real da pele, "
        f"agora {got['tremble_after_px']:.2f} px (pixels do clipe)")
    return got


def remove(avatar: Path) -> None:
    """Back to the tracking as GNM fitted it."""
    p = avatar / "refine.npz"
    if p.is_file():
        p.unlink()
    if (avatar / "takes" / "clipe.json").is_file():
        _take_entry(avatar, None)


def pixels(avatar: Path) -> bytes | None:
    """[F, V, 2] int16, 1/64 px of the fitted frame: what to add to each vertex drawn through the refined pose."""
    p = avatar / "refine.npz"
    if not p.is_file():
        return None
    with np.load(p) as z:
        return np.ascontiguousarray(z["px"].astype("<i2")).tobytes()
