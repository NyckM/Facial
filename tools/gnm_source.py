"""Downloads google/gnm (Apache-2.0) from GitHub into third_party/gnm, without needing git."""
from __future__ import annotations

import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "third_party" / "gnm"
URL = "https://github.com/google/gnm/archive/refs/heads/main.zip"


def main() -> int:
    if (DEST / "pyproject.toml").exists() and "--force" not in sys.argv:
        print(f"ok       {DEST}")
        return 0
    print("baixando google/gnm ...", flush=True)
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("git") and not DEST.exists() and "--zip" not in sys.argv:
        import subprocess
        if subprocess.call(["git", "clone", "--depth", "1", "https://github.com/google/gnm.git", str(DEST)]) == 0:
            print(f"pronto   {DEST}")
            return 0
        shutil.rmtree(DEST, ignore_errors=True)
    url = next((a for a in sys.argv[1:] if a.startswith("http")), URL)
    data = urllib.request.urlopen(url, timeout=300).read()
    tmp = DEST.parent / "_gnm_unpack"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        z.extractall(tmp)
    inner = next(p for p in tmp.iterdir() if p.is_dir())
    if DEST.exists():
        shutil.rmtree(DEST)
    inner.replace(DEST)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"pronto   {DEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
