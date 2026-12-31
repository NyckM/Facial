"""Downloads the model files Facial needs into models/ (skips what is already there).

    python tools/fetch_models.py

Sources:
  * GNM head, web container  - github.com/xrblocks/assets-gnm (Apache-2.0), exported from google/gnm
  * IS-Net general-use matting - github.com/danielgatis/rembg releases (Apache-2.0)
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
GNM = "https://raw.githubusercontent.com/xrblocks/assets-gnm/main/"
FILES = {
    "gnm_head_web.bin": (GNM + "gnm_head_web.bin", 34_000_000),
    "gnm_head_uvs.bin": (GNM + "gnm_head_uvs.bin", 300_000),
    "gnm_edgeflow_bw_4k.png": ("https://raw.githubusercontent.com/google/GNM/main/gnm/shape/data/textures/edgeflow_bw_4k.png", 1_000_000),
    "gnm_samplers_web.bin": (GNM + "gnm_samplers_web.bin", 2_000_000),
    "gnm_skin_mona_lisa.png": (GNM + "gnm_skin_mona_lisa.png", 5_000_000),
    "gnm_skin_mona_lisa_pose.json": (GNM + "gnm_skin_mona_lisa_pose.json", 1_000),
    "isnet-general-use.onnx": ("https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx", 170_000_000),
}


def main() -> int:
    MODELS.mkdir(exist_ok=True)
    failed = []
    for name, (url, min_size) in FILES.items():
        dest = MODELS / name
        if dest.exists() and dest.stat().st_size >= min_size:
            print(f"ok       {name}")
            continue
        print(f"baixando {name} ...", flush=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            urllib.request.urlretrieve(url, tmp)
            if tmp.stat().st_size < min_size:
                raise IOError(f"arquivo incompleto ({tmp.stat().st_size} bytes)")
            tmp.replace(dest)
        except Exception as e:                                     # keep going, report at the end
            failed.append((name, url, e))
            tmp.unlink(missing_ok=True)
    # The table of the rig's controls (sliders, handles, presets) comes with the Studio.
    sem = MODELS / "gnm_semantics.json"
    if not sem.exists():
        import shutil
        shutil.copyfile(ROOT / "server" / "data" / "gnm_semantics.json", sem)
        print("copiado  gnm_semantics.json")
    for name, url, e in failed:
        print(f"FALHOU   {name}: {e}\n         baixe manualmente de {url} para models/")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
