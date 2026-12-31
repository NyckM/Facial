"""Person matte for a photo.

A portrait rarely comes on a plain backdrop, and skin against a warm wall is
exactly where a colour rule fails. The matte comes from a salient-object
network run with ONNX Runtime (IS-Net "general use", the model rembg ships;
Apache-2.0), with the colour-model heuristic only as a fallback when the model
file or the runtime is missing.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

MODEL_NAME = "isnet-general-use.onnx"
MODEL_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx"
_session = {}


def available(models_dir: Path) -> bool:
    try:
        import onnxruntime  # noqa: F401
    except Exception:
        return False
    return (Path(models_dir) / MODEL_NAME).exists()


def network_matte(rgb: np.ndarray, models_dir: Path) -> np.ndarray:
    """Soft matte [H, W] in 0..1 from IS-Net (1024 x 1024 input, mean 0.5, std 1)."""
    import onnxruntime as ort
    from PIL import Image
    path = str(Path(models_dir) / MODEL_NAME)
    if path not in _session:
        providers = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")
                     if p in ort.get_available_providers()]
        _session[path] = ort.InferenceSession(path, providers=providers)
    sess = _session[path]
    h, w = rgb.shape[:2]
    small = np.asarray(Image.fromarray(rgb).resize((1024, 1024), Image.BILINEAR), dtype=np.float32) / 255.0
    x = ((small - 0.5) / 1.0).transpose(2, 0, 1)[None]
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0][0, 0]
    out = (out - out.min()) / max(float(out.max() - out.min()), 1e-6)
    matte = np.asarray(Image.fromarray((out * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR), dtype=np.float64) / 255.0
    return matte
