"""End-to-end check on the synthetic demo head, where ground truth is known.

  demo .ply (GNM head of a known identity, expression and placement) -> bind -> deform -> measure.
"""
import sys, time, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "server")]
from gnmw import GNMHead
from splat_io import read_ply
from bind import bind_splat, closest_surface
from demo_avatar import build_demo_ply, demo_truth
from deform_ref import palette, deform


def main():
    models = ROOT / "models"
    g = GNMHead(models / "gnm_head_web.bin")
    out = ROOT / "avatars" / "_test"; out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    truth = build_demo_ply(g, models, out / "source.ply")
    ply = read_ply(out / "source.ply")
    print(f"demo ply: {truth['count']} gaussians  ({time.time()-t0:.1f}s)")
    fit = dict(scale=truth["scale"], rotation=truth["rotation"], translation=truth["translation"],
               identity=truth["identity"], expression=truth["expression"])

    t0 = time.time()
    meta, sec = bind_splat(g, ply, fit)
    print(f"bind: {meta['numGaussians']} gaussians, stats {meta['stats']}  ({time.time()-t0:.1f}s)")

    # ---- deformation ---------------------------------------------------------
    sem = json.loads((models / "gnm_semantics.json").read_text())
    def expr_of(name, wgt=1.0):
        c = sem["controls"][name]; e = np.zeros(g.expression_dim); e[c["index"]] = np.array(c["value"]) * wgt; return e
    rest = sec["rest_vertices"].astype(np.float64)
    ident = np.array(meta["identity"]); bexp = np.array(meta["bindExpression"])
    pos0 = sec["pos"].astype(np.float64)
    src = (sec["flags"] & 1) == 0
    near_skin = src & ((sec["flags"] & 2) == 0)
    cases = {"identity": (bexp, None),
             "jawOpen": (bexp + expr_of("jawOpen"), None),
             "blink+smile": (bexp + expr_of("blinkL") + expr_of("blinkR") + expr_of("smileL") + expr_of("smileR"), None),
             "head turn": (bexp, np.array([[0, 0, 0], [0.1, 0.5, 0.05], [0, 0, 0], [0, 0, 0]]))}
    for name, (ex, rot) in cases.items():
        cur = g.forward(ident, ex, rot)
        pal = palette(g, sec, rest, cur)
        p1, cov1 = deform(sec, pal)
        _, _, d0 = closest_surface(pos0[near_skin][::7], rest, g.triangles)
        _, _, d1 = closest_surface(p1[near_skin][::7], cur, g.triangles)
        drift = np.abs(d1 - d0) * 1000
        moved = np.linalg.norm(p1 - pos0, axis=1) * 1000
        ev = np.linalg.eigvalsh(cov1[src][::11])
        print(f"  {name:12s} surface-distance drift: median {np.median(drift):.3f} mm, p99 {np.percentile(drift,99):.2f} mm;"
              f" max move {moved.max():.1f} mm; cov PSD {bool((ev > -1e-12).all())}")
        if name == "identity":
            assert moved.max() < 1e-3, "identity pose must not move anything"
        assert np.percentile(drift, 99) < 2.5
    (out / "report.json").write_text(json.dumps(meta["stats"], indent=1))
    from bind import write_package
    size = write_package(out / "avatar.gsa", meta, sec)
    print(f"package: {size/1e6:.1f} MB")
    print("OK")


if __name__ == "__main__":
    main()
