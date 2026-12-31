"""Lets LiteRT's GPU backend start on Windows.

LiteRT runs on the GPU through WebGPU (Dawn) over Direct3D 12, and Dawn needs Microsoft's shader
compiler, dxcompiler.dll (plus dxil.dll on older builds). The pip package does not ship it, so the
GPU refuses to start with "DynamicLib.Open: dxcompiler.dll". Every Windows 11 already has a copy
inside Edge / WebView2 (Chrome and the Windows SDK have one too). enable() copies that copy into
models/dxc inside the project, once, and loads it into the process before LiteRT asks for it.
"""
from __future__ import annotations

import glob
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCAL = ROOT / "models" / "dxc"
NAMES = ("dxil.dll", "dxcompiler.dll")          # dxil first: dxcompiler looks for it when it loads


def _candidates() -> list[Path]:
    pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    pf = os.environ.get("ProgramFiles", r"C:\Program Files")
    local = os.environ.get("LOCALAPPDATA", "")
    patterns = [
        rf"{pf86}\Microsoft\EdgeWebView\Application\*",
        rf"{pf86}\Microsoft\Edge\Application\*",
        rf"{pf}\Google\Chrome\Application\*",
        rf"{pf86}\Google\Chrome\Application\*",
        rf"{local}\Google\Chrome\Application\*",
        rf"{pf86}\Windows Kits\10\bin\*\x64",
        rf"{pf86}\Windows Kits\10\Redist\D3D\x64",
    ]
    found = []
    for pat in patterns:
        for d in sorted(glob.glob(pat), reverse=True):          # newest version folder first
            if (Path(d) / "dxcompiler.dll").is_file():
                found.append(Path(d))
    return found


def enable(verbose: bool = True) -> bool:
    """Returns True when dxcompiler.dll is loaded in this process (GPU can be tried)."""
    if sys.platform != "win32":
        return True
    say = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    if not (LOCAL / "dxcompiler.dll").is_file():
        src = _candidates()
        if not src:
            say("GPU: nao achei dxcompiler.dll (Edge, WebView2, Chrome ou Windows SDK). Sigo em CPU.")
            return False
        LOCAL.mkdir(parents=True, exist_ok=True)
        for name in NAMES:
            if (src[0] / name).is_file():
                shutil.copy2(src[0] / name, LOCAL / name)
        say(f"GPU: copiei o compilador de shaders de {src[0]} para {LOCAL}")
    import ctypes
    try:
        os.add_dll_directory(str(LOCAL))
        os.environ["PATH"] = str(LOCAL) + os.pathsep + os.environ.get("PATH", "")
        for name in NAMES:
            if (LOCAL / name).is_file():
                ctypes.WinDLL(str(LOCAL / name))
        return True
    except OSError as e:
        say(f"GPU: nao consegui carregar o dxcompiler.dll ({e}). Sigo em CPU.")
        return False


def speed(model, repeat: int = 2):
    """Seconds one image takes in `model` (a GNM Prediction network already loaded), or None if it could not be timed.
    LiteRT falls back to the CPU without saying so when its GPU backend does not start; the clock tells: the large
    networks take tens of milliseconds on a GPU and seconds on a CPU."""
    import time
    import numpy as np
    try:
        inputs = {}
        for k, v in model.input_spec.items():
            shape = tuple(1 if d is None else int(d) for d in v.shape)
            inputs[k] = (np.random.rand(*shape) * 255).astype(np.dtype(v.dtype)) if k == model.image_key else np.zeros(shape, np.dtype(v.dtype))
        batch = max(1, int(inputs[model.image_key].shape[0]))
        model.backend(inputs, signature=model.signature)                 # the first run compiles shaders
        best = None
        for _ in range(repeat):
            t = time.time()
            model.backend(inputs, signature=model.signature)
            dt = (time.time() - t) / batch
            best = dt if best is None else min(best, dt)
        return best
    except Exception:
        return None


SLOW = 0.8      # seconds per image in the large GMR network: 0.025 on an RTX 5090, 3.4 on its CPU
