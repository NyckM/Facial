"""MiniMax-H3 through Tela (github.com/sfumato-ai/tela): the face of the project's actor, redrawn by H3 in the
expression the GNM head is posed in.

Tela is a single program (C++/CUDA, no Python) that runs H3. Facial does not ship it: the button in the app runs
Tela's own installer, into Facial's folder, and Tela's own `pull` fetches the weights. Each picture is one call of

    tela render --checkpoint <ref2va> --quant dit=int8 --quant text=int8 --lora <file>:1.0:fold ...
                --ref <actor's frame> --ref <blue head> --frames 1 --size WxH --seed N --prompt "..." -o out.png

which is what Tela's README documents. Two things here are a first guess and are kept in settings.json so they can
be corrected from the screen itself, without touching the code: the prompt ("tela_prompt"; the blue head is handed
over as a second --ref and named there as <Picture 2>) and any extra arguments ("tela_args"). Tela also has a server mode that keeps the model loaded
(tela serve); its request format is in Tela's docs/cli.md and is not used here yet, so every picture pays for
loading the model again.

Weights are under their own licenses (MiniMax-H3 community license); Tela itself is BUSL-1.1.
"""
from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOME = ROOT / "tela"                                   # where the app installs Tela, and where it keeps Tela's models
MODELS = HOME / "models"
INSTALL_PS1 = "https://raw.githubusercontent.com/sfumato-ai/tela/main/install.ps1"
INSTALL_SH = "https://raw.githubusercontent.com/sfumato-ai/tela/main/install.sh"
CHECKPOINT = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
PIKA = "pika_h3_flex_ref2va_v1_bf16.safetensors"
FACE_LORA = "minimax_h3_face_motion_v1.0_ref2va_fro98_384p.safetensors"
FACE_LORA_URL = "https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI/resolve/main/loras/" + FACE_LORA
PROMPT = ("The person from <Picture 1>, same identity, hair, clothes and light, with the head pose and facial expression "
          "of the blue head in <Picture 2>. Photorealistic.")
# A video's prompt, in the six fields H3's Ref2VA reads. The blue head's motion is kept; its look is not.
VIDEO_PROMPT = """Ref2VA:

subject_definitions:
Person: the person shown in Picture 1, matching the face, hair, skin tone, build and clothing.

summary:
A person moves the head and changes facial expression in a continuous shot.

retention_analysis:
Picture 1 is retained for the person's visual appearance, clothing, lighting and background. Video 1 is retained for the head motion, gaze and facial expressions of its blue head, applied to the person, and for its framing; its blue colour, mesh lines and plain background are not retained.

detailed_description:
[Shot 1] Static camera, one continuous shot. The person performs exactly the motion of the blue head in Video 1, at the same moments: the same head turns and tilts, eye direction and blinks, brow, cheek, lip and jaw movement. Skin, wrinkles and teeth stay photorealistic and consistent with Picture 1. No dialogue or narration.

overall_soundscape:
N/A

non_diegetic_music:
N/A"""
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def env() -> dict:
    return dict(os.environ, TELA_INSTALL_DIR=str(HOME), TELA_MODELS=str(MODELS))


def find() -> Path | None:
    """The tela program: the one the app installed, else one already on this machine."""
    name = "tela.exe" if sys.platform == "win32" else "tela"
    for p in (HOME / name, HOME / "bin" / name, Path.home() / ".tela" / "bin" / name):
        if p.is_file():
            return p
    found = shutil.which("tela")
    return Path(found) if found else None


def _has(folder: str, name: str) -> bool:
    return any((base / folder / name).is_file() for base in (MODELS, Path.home() / ".tela" / "models"))


def status() -> dict:
    exe = find()
    return dict(installed=exe is not None, path=str(exe) if exe else None, models=_has("diffusion_models", CHECKPOINT),
                faceLora=_has("loras", FACE_LORA), home=str(HOME))


STEPS = [("program", "Instalando o Tela (instalador oficial de github.com/sfumato-ai/tela)", 10),
         ("models", "Baixando o MiniMax-H3 pelo Tela (dezenas de GB, só na primeira vez)", 80),
         ("lora", "Baixando o LoRA de Face Motion", 10)]


def _run(cmd: list, log, cwd: Path | None = None, **kw) -> int:
    proc = subprocess.Popen(cmd, cwd=str(cwd or ROOT), env=env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace", creationflags=NO_WINDOW, **kw)
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            log(line)
    return proc.wait()


def install(progress=lambda *_: None, log=lambda *_: None) -> dict:
    """Tela's program, H3's weights and the Face Motion LoRA, each only if missing. Raises RuntimeError with the reason."""
    HOME.mkdir(parents=True, exist_ok=True)
    if find() is None:
        progress("program", 0, 0)
        if sys.platform == "win32":
            cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", f"irm {INSTALL_PS1} | iex"]
        else:
            cmd = ["sh", "-c", f"curl -fsSL {INSTALL_SH} | sh"]
        if _run(cmd, log) != 0 or find() is None:
            raise RuntimeError("o instalador do Tela não terminou. Há internet? As últimas linhas dizem onde parou.")
    exe = find()
    if not _has("diffusion_models", CHECKPOINT):
        progress("models", 0, 0)
        if _run([str(exe), "pull", "ref2va", "--yes"], log) != 0:
            raise RuntimeError("o Tela não conseguiu baixar o MiniMax-H3 (tela pull ref2va). As últimas linhas dizem por quê.")
    if not _has("loras", FACE_LORA):
        progress("lora", 0, 0)
        dest = MODELS / "loras" / FACE_LORA
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(FACE_LORA_URL, timeout=60) as r, open(dest.with_suffix(".part"), "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            dest.with_suffix(".part").replace(dest)
        except Exception as e:
            raise RuntimeError(f"não consegui baixar o LoRA de Face Motion de huggingface.co ({e}). Baixe {FACE_LORA} e ponha em {dest.parent}")
    return status()


def render(ref: Path, guide: Path, out: Path, width: int, height: int, seed: int = 0, prompt: str = "", extra: str = "",
           frames: int = 1, log=lambda *_: None) -> Path:
    """The person of `ref` in the pose and expression of the blue head of `guide`: one picture (guide and out are
    pictures, frames 1), or a video that follows a guide video frame for frame (frames = the guide's)."""
    exe = find()
    if exe is None:
        raise RuntimeError("o Tela ainda não está instalado")
    if not (ref.parent == guide.parent == out.parent):
        raise ValueError("ref, guide and out must be in one folder")
    width, height = max(256, width // 32 * 32), max(256, height // 32 * 32)
    video = frames > 1
    cmd = [str(exe), "render", "--checkpoint", CHECKPOINT, "--quant", "dit=int8", "--quant", "text=int8",
           "--lora", f"{PIKA}:1.0:fold", "--lora", f"{FACE_LORA}:1.0:fold",
           "--ref", f"{ref.name}:0.92mp", "--ref", guide.name, "--frames", str(int(frames)), "--size", f"{width}x{height}", "--seed", str(int(seed)),
           "--prompt", prompt.strip() or (VIDEO_PROMPT if video else PROMPT), "-o", out.name]   # plain names, run in their folder: a drive's colon would read as a size
    if extra.strip():
        cmd += shlex.split(extra, posix=sys.platform != "win32")
    out.unlink(missing_ok=True)
    lines: list[str] = []
    code = _run(cmd, lambda line: (lines.append(line), log(line)), cwd=out.parent)
    if code != 0 or not out.is_file():
        raise RuntimeError(("o Tela não gerou o vídeo — " if video else "o Tela não gerou a imagem — ") + (" | ".join(lines[-4:])[-500:] or f"código {code}"))
    return out
