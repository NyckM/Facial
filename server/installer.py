"""Installs GNM Prediction from inside the Studio (the Configurações tab), with nothing to run by hand.

GNM Prediction is the Studio's only tracker and lives in its own Python environment, .venv-gnm, because it
needs Python 3.12 or newer and its own packages (JAX, LiteRT). install() does, in order, what a person used to
do with a script:

    1 python     find a Python 3.12 / 3.13 on the machine; if there is none, fetch one (the `uv` tool downloads a
                 standalone Python, no administrator rights and nothing added to the system)
    2 source     download google/gnm (Apache-2.0) from GitHub into third_party/gnm
    3 packages   install it, with what prediction needs, into .venv-gnm
    4 check      see that the environment can import everything the Studio's tools use
    5 networks   download the networks' weights (about 2 GB, once) by loading them, and time them on the device
                 chosen in Configurações: the install ends knowing whether the GPU really works

Every step is safe to repeat: install() on a machine that already has everything only checks it (a repair).
Progress is a job like the others (/api/jobs/{job}); the lines the tools print go to its `log`.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import gnmfit
import settings

ROOT = gnmfit.ROOT
ENV = ROOT / ".venv-gnm"
STEPS = [("python", "Procurando um Python 3.12 ou mais novo para o GNM Prediction", 4),
         ("source", "Baixando o GNM Prediction do Google (github.com/google/gnm)", 4),
         ("packages", "Instalando os pacotes do GNM Prediction (JAX, LiteRT…): alguns minutos", 50),
         ("check", "Conferindo o ambiente", 2),
         ("networks", "Baixando as redes (cerca de 2 GB, só na primeira vez) e testando o dispositivo", 40)]
NEEDED = "import gnm, jax, cv2, scipy, numpy, tqdm"       # what tools/gnm_fit.py and the other tools import


def _stream(cmd: list, log, env: dict | None = None, cwd: Path = ROOT) -> int:
    """Runs a command, hands its output to log() line by line, returns its exit code."""
    full = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PIP_DISABLE_PIP_VERSION_CHECK="1", **(env or {}))
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)                   # no console window flashing on Windows
    try:
        proc = subprocess.Popen([str(c) for c in cmd], cwd=str(cwd), env=full, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                creationflags=flags)
    except OSError as e:
        log(f"{cmd[0]}: {e}")
        return 127
    buf = b""
    while True:
        chunk = proc.stdout.read(256)
        if not chunk:
            break
        buf += chunk
        *lines, buf = buf.replace(b"\r", b"\n").split(b"\n")
        for raw in lines:
            line = raw.decode("utf-8", "replace").strip()
            if line:
                log(line)
    return proc.wait()


def _version_ok(cmd: list) -> bool:
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        r = subprocess.run([*cmd, "-c", "import sys; sys.exit(0 if (3, 12) <= sys.version_info[:2] <= (3, 13) else 1)"],
                           capture_output=True, timeout=30, creationflags=flags)
        return r.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def find_python() -> list | None:
    """A command that starts Python 3.12 or 3.13 already on this machine, or None."""
    here = [sys.executable]
    candidates = [["py", "-3.13"], ["py", "-3.12"], here, ["python3.13"], ["python3.12"], ["python"], ["python3"]]
    for cmd in candidates:
        if (cmd[0] == sys.executable or shutil.which(cmd[0])) and _version_ok(cmd):
            return cmd
    return None


def status() -> dict:
    """What is installed, for the Configurações tab."""
    env_ok, source_ok = gnmfit.PYTHON.is_file(), (ROOT / "third_party" / "gnm" / "pyproject.toml").is_file()
    cache = ROOT / "models" / "gnm_cache"
    weights = sum(f.stat().st_size for f in cache.rglob("*") if f.is_file()) if cache.is_dir() else 0
    return dict(installed=gnmfit.available(), environment=env_ok, source=source_ok,
                networks_mb=round(weights / 1e6), device=settings.gnm_device())


def network_error(error: str, device: str) -> str:
    """The device test's error, in words for the person: a download that failed is not a GPU that failed."""
    low = error.lower()
    if "could not download" in low or "urlopen" in low or "huggingface.co" in low or "connection" in low:
        return ("não consegui baixar as redes de huggingface.co (o repositório do Google). Confira a internet, ou se um "
                "firewall ou antivírus bloqueia o site, e tente de novo: o que já foi baixado é aproveitado.")
    if device == "gpu":
        return ("as redes não rodaram na GPU: " + error[:300] + " Atualize o driver da placa de vídeo e tente de novo, "
                "ou escolha CPU logo abaixo.")
    return "as redes não rodaram: " + error[:300]


def install(progress=lambda *_: None, log=lambda *_: None) -> dict:
    """Installs or repairs GNM Prediction. Raises RuntimeError with what went wrong, in words for the person."""
    # 1 a Python for the environment
    progress("python")
    if not gnmfit.PYTHON.is_file():
        py = find_python()
        if py:
            log(f"Python encontrado: {' '.join(py)}")
            if _stream([*py, "-m", "venv", ENV], log) != 0:
                raise RuntimeError("não consegui criar o ambiente .venv-gnm com o Python encontrado")
        else:
            log("Nenhum Python 3.12/3.13 nesta máquina: baixando um, só para o Studio (ferramenta uv)")
            if _stream([sys.executable, "-m", "pip", "install", "--quiet", "uv"], log) != 0:
                raise RuntimeError("não consegui baixar a ferramenta que instala o Python (uv). Há internet?")
            if _stream([sys.executable, "-m", "uv", "venv", "--python", "3.12", "--seed", ENV], log) != 0:
                raise RuntimeError("não consegui baixar o Python 3.12 para o GNM Prediction. Há internet?")
        if not gnmfit.PYTHON.is_file():
            raise RuntimeError("o ambiente .venv-gnm foi criado sem o Python dentro; apague a pasta .venv-gnm e tente de novo")
    else:
        log("ambiente .venv-gnm já existe")
    # 2 google/gnm
    progress("source")
    if _stream([sys.executable, ROOT / "tools" / "gnm_source.py"], log) != 0:
        raise RuntimeError("não consegui baixar o GNM Prediction de github.com/google/gnm. Há internet?")
    # 3 its packages
    progress("packages")
    lines = [0]

    def counted(line):
        lines[0] += 1
        progress("packages", min(lines[0], 390), 400)                    # pip gives no total; the bar creeps, the log tells
        log(line)
    if _stream([gnmfit.PYTHON, "-c", NEEDED], lambda _line: None) == 0:
        log("pacotes do GNM Prediction já instalados")                   # a repair: nothing to install again
    else:
        _stream([gnmfit.PYTHON, "-m", "pip", "install", "--upgrade", "pip", "--quiet"], log)
        if _stream([gnmfit.PYTHON, "-m", "pip", "install", "-e", str(ROOT / "third_party" / "gnm") + "[predict]"], counted) != 0:
            raise RuntimeError("a instalação dos pacotes do GNM Prediction falhou; as últimas linhas abaixo dizem em qual pacote. "
                               "Clique de novo para tentar outra vez.")
    # 4 everything the tools import
    progress("check")
    if _stream([gnmfit.PYTHON, "-c", NEEDED], lambda _line: None) != 0:
        log("faltou algum pacote que as ferramentas do Studio usam; instalando opencv, scipy e tqdm")
        _stream([gnmfit.PYTHON, "-m", "pip", "install", "opencv-python", "scipy", "tqdm"], log)
        tail: list[str] = []
        if _stream([gnmfit.PYTHON, "-c", NEEDED], tail.append) != 0:
            raise RuntimeError("o ambiente foi instalado, mas não importa o que precisa: " + " | ".join(tail[-3:]))
    # 5 the networks, on the chosen device
    progress("networks")
    device = settings.gnm_device()
    got: dict = {}

    def on_line(line):
        if line.startswith("resultado "):
            try:
                got.update(json.loads(line[10:]))
            except ValueError:
                pass
        elif not line.startswith(("INFO:", "WARNING: [", "I0000", "E0000", "W0000")):
            log(line)
    code = _stream([gnmfit.PYTHON, ROOT / "tools" / "gnm_device_test.py", device], on_line,
                   env=dict(GNM_CACHE_DIR=str(ROOT / "models" / "gnm_cache"), TF_CPP_MIN_LOG_LEVEL="2"))
    if code != 0 or not got:
        raise RuntimeError("o GNM Prediction foi instalado, mas as redes não carregaram (o download dos pesos pode ter falhado). "
                           "Tente de novo: o que já foi baixado é aproveitado.")
    if got.get("error"):
        raise RuntimeError("o GNM Prediction foi instalado, mas " + network_error(got["error"], device))
    return dict(status(), test=got)
