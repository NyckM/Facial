"""Times GNM Prediction's networks on one device, to see that the GPU is really the one working.

    .venv-gnm\\Scripts\\python tools\\gnm_device_test.py gpu      (or cpu)

Loads GLR and GMR (the large ones the Studio uses), runs each a few times on a random image and prints the
milliseconds per image. On a GPU they take tens of milliseconds; on a CPU, seconds. Ends with one line
"resultado {json}". Nothing is written.
"""
from __future__ import annotations

import json
import os
import sys
import time


def main() -> int:
    device = (sys.argv[1] if len(sys.argv) > 1 else "gpu").lower()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import gnm_gpu
    out = dict(device=device, ok=False)
    if device == "gpu" and not gnm_gpu.enable():
        out["error"] = "não consegui carregar o compilador de shaders (dxcompiler.dll) de que a GPU precisa"
        print("resultado " + json.dumps(out), flush=True)
        return 0
    from gnm.prediction.models import catalog
    from gnm.prediction.predictors import gmr, landmarks
    from gnm.shape import gnm_numpy
    V4, HEAD = gnm_numpy.GNMMajorVersion.V4, gnm_numpy.GNMVariant.HEAD
    try:
        t = time.time()
        glr = landmarks.LandmarkModel.from_remote(version=V4, variant=HEAD, preset=catalog.LandmarkModelPreset.VIT_LARGE, accelerator=device)
        gm = gmr.GMRModel.from_remote(version=V4, variant=HEAD, preset=catalog.GMRModelPreset.VIT_LARGE,
                                      signature="inference_with_camera_to_image", accelerator=device)
        out["seconds_load"] = round(time.time() - t, 1)
        a, b = gnm_gpu.speed(glr, 2 if device == "gpu" else 1), gnm_gpu.speed(gm, 2 if device == "gpu" else 1)
        out.update(glr_ms=(round(a * 1000, 1) if a else None), gmr_ms=(round(b * 1000, 1) if b else None))
        out["ok"] = a is not None and b is not None
        # asked for the GPU and it runs at CPU speed: LiteRT fell back without saying
        out["really"] = "cpu" if (b is not None and b > gnm_gpu.SLOW) else device
        try:
            import jax
            out["fitter"] = f"jax {jax.default_backend()}"
        except Exception:
            pass
    except Exception as e:
        out["error"] = repr(e)
    print("resultado " + json.dumps(out), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
