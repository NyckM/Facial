"""Says how the released GNM Prediction networks run on this machine: shapes, CPU speed, GPU or not.

    .venv-gnm\\Scripts\\python tools\\gnm_probe.py

It changes nothing; it only loads GLR (both sizes) and GMR and times them.
"""
from __future__ import annotations

import importlib.metadata as md
import os
import platform
import sys
import time
import traceback

import numpy as np


def say(*a):
    print(*a, flush=True)


def versions():
    say("python", sys.version.split()[0], platform.platform(), "cpus", os.cpu_count())
    for name in ("google-gnm", "ai-edge-litert", "jax", "jaxlib", "numpy", "opencv-python", "opencv-python-headless",
                 "onnxruntime", "onnxruntime-gpu", "onnxruntime-directml", "tensorflow", "tf2onnx", "torch"):
        try:
            say(f"  {name} {md.version(name)}")
        except Exception:
            pass


def describe(model, label):
    say(f"[{label}] signature em uso: {model.signature}")
    say(f"[{label}] signatures: {model.available_signatures}")
    for sig in model.available_signatures:
        try:
            ins = model.backend.get_input_spec(signature=sig)
            outs = model.backend.get_output_spec(signature=sig)
            say(f"   {sig}")
            for k, v in ins.items():
                say(f"      in  {k}: {tuple(v.shape)} {getattr(v, 'dtype', '')}")
            for k, v in outs.items():
                say(f"      out {k}: {tuple(v.shape)} {getattr(v, 'dtype', '')}")
        except Exception as e:
            say(f"   {sig}: {e!r}")
    for attr in ("roi_size", "batch_size", "num_landmarks", "roi_expansion_factor", "crop_to_image"):
        try:
            say(f"[{label}] {attr} = {getattr(model, attr)}")
        except Exception as e:
            say(f"[{label}] {attr}: {e!r}")


def raw_inputs(model, batch):
    """Builds zero inputs of the right shape for the model's signature."""
    spec = model.input_spec
    out = {}
    for k, v in spec.items():
        shape = tuple(batch if d is None else int(d) for d in v.shape)
        if shape and v.shape[0] is not None and int(v.shape[0]) != batch and k == model.image_key:
            shape = tuple(int(d) for d in v.shape)
        out[k] = (np.random.rand(*shape) * 255).astype(np.dtype(v.dtype)) if k == model.image_key \
            else np.zeros(shape, np.dtype(v.dtype))
    return out


def timeit(model, label, batches=(1, 8), repeat=3):
    for b in batches:
        try:
            inputs = raw_inputs(model, b)
            real_b = inputs[model.image_key].shape[0]
            t = time.time()
            model.backend(inputs, signature=model.signature)
            first = time.time() - t
            ts = []
            for _ in range(repeat):
                t = time.time()
                model.backend(inputs, signature=model.signature)
                ts.append(time.time() - t)
            say(f"[{label}] lote {real_b}: primeira {first:.2f} s, depois {min(ts):.3f} s "
                f"({min(ts) / real_b * 1000:.0f} ms por imagem)")
            if real_b != b:
                break
        except Exception as e:
            say(f"[{label}] lote {b}: FALHOU {e!r}")


def main() -> int:
    versions()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import gnm_gpu
    say("dxcompiler carregado:", gnm_gpu.enable())
    from gnm.prediction.models import catalog
    from gnm.prediction.predictors import gmr, landmarks
    from gnm.shape import gnm_numpy

    V4, HEAD = gnm_numpy.GNMMajorVersion.V4, gnm_numpy.GNMVariant.HEAD
    plans = [
        ("GLR edge_xxs", lambda **k: landmarks.LandmarkModel.from_remote(
            version=V4, variant=HEAD, preset=catalog.LandmarkModelPreset.EDGE_XXS, **k)),
        ("GLR vit_large", lambda **k: landmarks.LandmarkModel.from_remote(
            version=V4, variant=HEAD, preset=catalog.LandmarkModelPreset.VIT_LARGE, **k)),
        ("GMR vit_large", lambda **k: gmr.GMRModel.from_remote(
            version=V4, variant=HEAD, preset=catalog.GMRModelPreset.VIT_LARGE,
            signature="inference_with_camera_to_image", **k)),
    ]
    want = sys.argv[1] if len(sys.argv) > 1 else ""
    accs = (sys.argv[2],) if len(sys.argv) > 2 else ("gpu", "cpu")
    for label, make in plans:
        if want and want not in label:
            continue
        for acc in accs:
            say(f"\n===== {label} em {acc} =====")
            try:
                t = time.time()
                model = make(accelerator=acc)
                say(f"[{label} {acc}] carregou em {time.time() - t:.1f} s")
            except Exception as e:
                say(f"[{label} {acc}] NAO CARREGOU: {e!r}")
                traceback.print_exc(limit=3)
                continue
            try:
                describe(model, f"{label} {acc}")
                timeit(model, f"{label} {acc}", batches=(1, 8) if acc == "gpu" or "edge" in label else (1,),
                       repeat=3 if acc == "gpu" or "edge" in label else 1)
            except Exception as e:
                say(f"[{label} {acc}] erro: {e!r}")
                traceback.print_exc(limit=3)
            finally:
                try:
                    model.backend.close()
                except Exception:
                    pass
    say("\nfim")
    return 0


if __name__ == "__main__":
    sys.exit(main())
