"""What the person chose in the Studio's Configurações tab, kept in settings.json beside the project.

gnm_device: where GNM Prediction's networks (GLR, GMR) run. "gpu" is the default and is strict: a tracking asked
on the GPU stops with a message when the GPU cannot be used, rather than quietly running for an hour on the CPU.
"cpu" is the person's explicit choice.

avatar_size: the longest side, in pixels, of the frames a new clip project is tracked and built from. "1280" is
what every project so far was made with; "1920" keeps a Full HD clip whole (2.25 times the Gaussians and the time
of the build steps).

language: the language of the interface: "pt", "en" or "zh" (Simplified Chinese). "auto" follows the browser. The
server itself always answers in Portuguese; the page translates (web/src/i18n.js).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILE = ROOT / "settings.json"
DEFAULTS = {"gnm_device": "gpu", "avatar_size": "1280", "language": "auto"}
CHOICES = {"gnm_device": ("gpu", "cpu"), "avatar_size": ("1280", "1920"), "language": ("auto", "pt", "en", "zh")}
TEXTS = ("tela_prompt", "tela_video_prompt", "tela_args")                    # free text: what the H3 screen last asked Tela with


def load() -> dict:
    out = dict(DEFAULTS)
    try:
        saved = json.loads(FILE.read_text(encoding="utf-8"))
        out.update({k: v for k, v in saved.items() if k in CHOICES and v in CHOICES[k]})
        out.update({k: v for k, v in saved.items() if k in TEXTS and isinstance(v, str)})
    except Exception:
        pass
    return out


def save(patch: dict) -> dict:
    texts = {k: v[:4000] for k, v in patch.items() if k in TEXTS and isinstance(v, str)}
    patch = {k: v for k, v in patch.items() if k not in texts}
    bad = [k for k, v in patch.items() if k not in CHOICES or v not in CHOICES[k]]
    if bad:
        raise ValueError(f"configuração desconhecida: {', '.join(bad)}")
    out = dict(load(), **patch, **texts)
    FILE.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def gnm_device() -> str:
    return load()["gnm_device"]


def avatar_size() -> int:
    return int(load()["avatar_size"])
