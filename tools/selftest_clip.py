"""Builds an avatar from a folder of frames through the Studio's own server route, without a browser.

    .venv\\Scripts\\python tools\\selftest_clip.py frames_dir [--name NAME] [--steps 0.35] [--tracker gnm]

Starts a private copy of the server on another port, posts the frames to /api/avatars/clip exactly as the
page does, prints the progress it reports and the result, and stops the server.
"""
import argparse
import http.client
import json
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("frames"); ap.add_argument("--name", default="teste-gnm")
ap.add_argument("--steps", default="0.35"); ap.add_argument("--tracker", default="gnm"); ap.add_argument("--port", type=int, default=8791)
a = ap.parse_args()
say = lambda *x: print(*x, flush=True)

server = subprocess.Popen([sys.executable, "-m", "uvicorn", "app:app", "--app-dir", str(ROOT / "server"), "--host", "127.0.0.1",
                           "--port", str(a.port), "--log-level", "warning"], cwd=str(ROOT))
try:
    base = f"http://127.0.0.1:{a.port}"
    for _ in range(120):
        try:
            status = json.load(urllib.request.urlopen(base + "/api/status", timeout=2))
            break
        except Exception:
            time.sleep(0.5)
    else:
        raise SystemExit("o servidor nao subiu")
    say("status:", status)
    files = sorted(Path(a.frames).glob("*.jpg"))
    fps = (Path(a.frames) / "fps.txt").read_text().strip() if (Path(a.frames) / "fps.txt").exists() else "24"
    job = "selftest" + uuid.uuid4().hex[:8]
    boundary = uuid.uuid4().hex
    body = bytearray()
    def field(name, value):
        body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    for name, value in (("fps", fps), ("name", a.name), ("job", job), ("tracker", a.tracker), ("steps", a.steps)):
        field(name, value)
    for f in files:
        body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="frames"; filename="{f.name}"\r\nContent-Type: image/jpeg\r\n\r\n'.encode())
        body.extend(f.read_bytes()); body.extend(b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode())
    say(f"{len(files)} quadros, {len(body) / 1e6:.1f} MB, fps {fps}, tracker {a.tracker}, steps {a.steps}")
    stop = False
    def watch():
        last = None
        while not stop:
            try:
                j = json.load(urllib.request.urlopen(f"{base}/api/jobs/{job}", timeout=3))
                key = (j["step"], j["label"])
                if key != last:
                    say(f"  [{j['elapsed']:6.1f} s] etapa {j['step']}/{j['steps']}: {j['label']}")
                    last = key
            except Exception:
                pass
            time.sleep(1.0)
    threading.Thread(target=watch, daemon=True).start()
    t0 = time.time()
    conn = http.client.HTTPConnection("127.0.0.1", a.port, timeout=3600)
    conn.request("POST", "/api/avatars/clip", body=bytes(body), headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    resp = conn.getresponse()
    text = resp.read().decode("utf-8", "replace")
    stop = True
    say(f"resposta {resp.status} em {time.time() - t0:.1f} s")
    try:
        meta = json.loads(text)
        fit = meta.get("fit", {})
        say("avatar:", meta.get("id"), "gaussianos:", meta.get("numGaussians"))
        for k in ("frames", "tracked", "base", "residual_mm", "tracker", "gnm", "coverage", "matte", "seconds"):
            say(f"  {k}: {json.dumps(fit.get(k), ensure_ascii=False)}")
        for n in fit.get("notes", []):
            say("  nota:", n)
        say("  banco:", json.dumps({k: v for k, v in (fit.get("bank") or {}).items() if not isinstance(v, list)}, ensure_ascii=False)[:600])
    except Exception:
        say(text[:3000])
finally:
    server.terminate()
