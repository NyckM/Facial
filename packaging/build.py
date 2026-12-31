"""Builds the Windows installer of Facial: dist/Facial-Setup.exe.

    python packaging/build.py                 everything
    python packaging/build.py --no-runtime    without the bundled Python (only to test the other steps)

What goes in the installer (build/stage/Facial):
  Facial.exe     the launcher (packaging/launcher/facial.c), built with MinGW-w64
  runtime\\       Python for Windows, the official package of python.org on nuget.org, with the app's requirements
                 unpacked into Lib\\site-packages: the person installs nothing, not even Python
  server, web, tools, the head model of GNM (models\\), NOTICE
GNM Prediction and its networks (about 2 GB) are not in it: the app installs them itself, in Configurações.

Needs: Python 3.10+ with pip, x86_64-w64-mingw32-gcc and windres (or gcc and windres on Windows), makensis.
On Ubuntu: sudo apt-get install nsis gcc-mingw-w64-x86-64. The release workflow (.github/workflows/release.yml)
runs exactly this.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACK = ROOT / "packaging"
BUILD, DIST = ROOT / "build", ROOT / "dist"
STAGE = BUILD / "stage" / "Facial"
PYTHON = "3.12.10"                                  # the last 3.12 with Windows binaries; GNM Prediction wants 3.12 or 3.13
NUPKG = "https://www.nuget.org/api/v2/package/python/{version}"
WINDOWS_ONLY = ["colorama", "pyreadline3"]         # asked for by click and humanfriendly on Windows only: pip, run on
                                                   # another system, does not see those conditions
APP = ["server", "web", "tools"]
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", "_test*", ".DS_Store")
RUNTIME_DROP = ["include", "libs", "tcl", "Lib/test", "Lib/idlelib", "Lib/tkinter", "Lib/turtledemo", "Lib/lib2to3",
                "DLLs/_tkinter.pyd", "DLLs/tcl86t.dll", "DLLs/tk86t.dll", "Lib/site-packages"]
HEAD_MODELS = ["gnm_head_web.bin", "gnm_head_uvs.bin", "gnm_samplers_web.bin", "gnm_edgeflow_bw_4k.png",
               "gnm_skin_mona_lisa.png", "gnm_skin_mona_lisa_pose.json"]


def say(text: str) -> None:
    print(f"[build] {text}", flush=True)


def run(cmd: list, **kw) -> None:
    say(" ".join(str(c) for c in cmd))
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def tool(*names: str) -> str:
    for name in names:
        if shutil.which(name):
            return name
    raise SystemExit(f"falta uma ferramenta no PATH: {' ou '.join(names)}")


def stage_app() -> None:
    shutil.rmtree(STAGE, ignore_errors=True)
    STAGE.mkdir(parents=True)
    for name in APP:
        shutil.copytree(ROOT / name, STAGE / name, ignore=SKIP)
    for name in ("NOTICE", "README.md", "requirements.txt", "VERSION"):
        shutil.copyfile(ROOT / name, STAGE / name)
    # The head model: what the app needs to show anything. From models/ when it is there, else from where
    # tools/fetch_models.py takes it. The matting model (170 MB) stays out: the app downloads it when first needed.
    sys.path.insert(0, str(ROOT / "tools"))
    import fetch_models
    (STAGE / "models").mkdir()
    for name in HEAD_MODELS:
        have, (url, least) = ROOT / "models" / name, fetch_models.FILES[name]
        if have.is_file() and have.stat().st_size >= least:
            shutil.copyfile(have, STAGE / "models" / name)
            continue
        say(f"baixando {name}")
        data = urllib.request.urlopen(url, timeout=600).read()
        if len(data) < least:
            raise SystemExit(f"{name}: download incompleto ({len(data)} bytes)")
        (STAGE / "models" / name).write_bytes(data)
    shutil.copyfile(ROOT / "server" / "data" / "gnm_semantics.json", STAGE / "models" / "gnm_semantics.json")


def stage_runtime() -> None:
    """Python itself, then every requirement as a Windows wheel, unpacked where Python looks for packages."""
    runtime = STAGE / "runtime"
    cache = BUILD / f"python-{PYTHON}.nupkg"
    if not cache.is_file():
        say(f"baixando o Python {PYTHON} para Windows (nuget.org)")
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(urllib.request.urlopen(NUPKG.format(version=PYTHON), timeout=600).read())
    with zipfile.ZipFile(cache) as z:
        for info in z.infolist():
            if info.filename.startswith("tools/") and not info.is_dir():
                dest = runtime / info.filename[len("tools/"):]
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(info))
    if not (runtime / "python.exe").is_file():
        raise SystemExit("o pacote do Python não trouxe tools/python.exe")
    for part in RUNTIME_DROP:
        p = runtime / part
        shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
    wheels = stage_wheels()
    site = runtime / "Lib" / "site-packages"
    site.mkdir(parents=True)
    for wheel in wheels:
        unpack_wheel(wheel, site)


def stage_wheels() -> list[Path]:
    wheels = BUILD / "wheels"
    shutil.rmtree(wheels, ignore_errors=True)
    minor = "".join(PYTHON.split(".")[:2])
    run([sys.executable, "-m", "pip", "download", "--quiet", "--dest", wheels, "--only-binary=:all:", "--platform", "win_amd64",
         "--python-version", ".".join(PYTHON.split(".")[:2]), "--implementation", "cp", "--abi", f"cp{minor}", "--abi", "abi3", "--abi", "none",
         "-r", ROOT / "requirements.txt", "pip", *WINDOWS_ONLY])
    found = sorted(wheels.glob("*.whl"))
    say(f"{len(found)} pacotes: " + ", ".join(w.name.split("-")[0] for w in found))
    return found


def unpack_wheel(wheel: Path, site: Path) -> None:
    """A wheel is a zip of what goes in site-packages; what it keeps under <name>.data/purelib or platlib goes there too."""
    with zipfile.ZipFile(wheel) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            parts = info.filename.split("/")
            if parts[0].endswith(".data"):
                if len(parts) < 3 or parts[1] not in ("purelib", "platlib"):
                    continue                                              # scripts, headers: not needed to run
                parts = parts[2:]
            dest = site.joinpath(*parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(info))


def build_launcher(version: str) -> None:
    cross = shutil.which("x86_64-w64-mingw32-gcc") is not None
    gcc = tool("x86_64-w64-mingw32-gcc", "gcc") if cross else tool("gcc")
    windres = tool("x86_64-w64-mingw32-windres", "windres") if cross else tool("windres")
    numbers = (version.split("-")[0].split(".") + ["0", "0", "0"])[:4]
    res = BUILD / "facial_res.o"
    BUILD.mkdir(exist_ok=True)
    run([windres, f"-DVER_COMMA={','.join(numbers)}", f'-DVER_TEXT=\\"{version}\\"', "facial.rc", "-O", "coff", "-o", res], cwd=PACK / "launcher")
    run([gcc, "-O2", "-Wall", "-municode", "-mwindows", "-static", "-o", STAGE / "Facial.exe", "facial.c", res,
         "-lws2_32", "-lshlwapi", "-lshell32", "-lole32", "-ladvapi32"], cwd=PACK / "launcher")


def build_installer(version: str, out: Path) -> None:
    DIST.mkdir(exist_ok=True)
    size_kb = sum(p.stat().st_size for p in STAGE.rglob("*") if p.is_file()) // 1024
    numbers = ".".join((version.split("-")[0].split(".") + ["0", "0", "0"])[:4])
    run([tool("makensis"), "-V2", "-INPUTCHARSET", "UTF8", f"-DVERSION={version}", f"-DVERSION4={numbers}", f"-DSTAGE={STAGE}",
         f"-DOUT={out}", f"-DSIZE_KB={size_kb}", PACK / "installer" / "facial.nsi"])
    say(f"{out}  ({out.stat().st_size / 1e6:.1f} MB; instalado: {size_kb / 1024:.0f} MB)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-runtime", action="store_true", help="leave Python out: only to test the other steps")
    a = ap.parse_args()
    version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    say(f"Facial {version}")
    stage_app()
    if not a.no_runtime:
        stage_runtime()
    build_launcher(version)
    build_installer(version, DIST / ("Facial-Setup.exe" if not a.no_runtime else "Facial-Setup-SEM-PYTHON.exe"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
