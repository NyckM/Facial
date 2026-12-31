"""Builds a stand-in head splat so the app runs before a real .ply exists.

Gaussians are scattered over a GNM head, coloured from the GNM skin texture
that ships with xrblocks/assets-gnm, given some hair fuzz, and written as an
ordinary 3DGS .ply in an arbitrary scale and orientation — the same kind of
file an image-to-splat pipeline produces. It then goes through the normal
import -> register -> bind path like any other splat, which is also how the
pipeline is tested end to end with a known ground truth.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from bind import _sample_on_triangles
from geometry import mat_to_quat, vertex_normals
from gnmw import GNMHead, read_container, rodrigues
from splat_io import SH_C0, write_ply


def _texture_lookup(img: np.ndarray, uv: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x = np.clip(uv[:, 0] * (w - 1), 0, w - 1.001); y = np.clip((1 - uv[:, 1]) * (h - 1), 0, h - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    c = (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy) +
         img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)
    return c / 255.0


def demo_truth(g: GNMHead, models: Path) -> dict:
    """Ground-truth parameters of the demo head."""
    identity = np.zeros(g.identity_dim)
    sp = models / "gnm_samplers_web.bin"
    if sp.exists():
        from sampler import Samplers
        rng = np.random.default_rng(11)
        identity = Samplers(sp).identity(0, 2, rng.standard_normal(64) * 0.7)
    expression = np.zeros(g.expression_dim)
    pose = models / "gnm_skin_mona_lisa_pose.json"
    if pose.exists():
        e = np.asarray(json.loads(pose.read_text()).get("expression", []), float)
        expression[: len(e)] = e
    yaw, pitch = np.deg2rad(9.0), np.deg2rad(-4.0)
    R = rodrigues(np.array([0.0, yaw, 0.0])) @ rodrigues(np.array([pitch, 0.0, 0.0])) @ np.diag([1.0, -1.0, -1.0])
    return dict(identity=identity, expression=expression, scale=3.1, rotation=R, translation=np.array([0.3, -0.2, 2.5]))


def build_demo_ply(g: GNMHead, models: Path, out_path: Path, density_mm2: float = 1.5, seed: int = 3) -> dict:
    rng = np.random.default_rng(seed)
    truth = demo_truth(g, models)
    rest = g.bind_vertices(truth["identity"], truth["expression"])
    vn = vertex_normals(rest, g.triangles)
    light = np.array([0.25, 0.45, 0.86]); light /= np.linalg.norm(light)

    def shade(n):
        return (0.42 + 0.58 * np.clip(n @ light, 0, 1) + 0.10 * np.clip(n @ np.array([-0.7, 0.1, 0.2]), 0, 1))[:, None]

    P, S, C, A = [], [], [], []
    # ---- skin, textured ------------------------------------------------------
    skin_mask = g.tri_component == 0
    unl = (g.component_id == 0) & (g.region_id == 255)
    lips = np.isin(g.region_id, [17, 18])
    z_front = rest[lips, 2].max()
    inside = unl & (np.abs(rest[:, 0]) < 0.04) & (rest[:, 2] < z_front - 0.012) & (rest[:, 2] > z_front - 0.09) & \
        (np.abs(rest[:, 1] - rest[lips, 1].mean()) < 0.045)
    eye_c = [rest[g.component_id == c].mean(0) for c in (1, 2)]
    for ec in eye_c:                                         # sockets behind the eyeballs
        inside |= unl & (np.linalg.norm(rest - ec, axis=1) < 0.02) & (rest[:, 2] < ec[2] + 0.004)
    visible = skin_mask & ~inside[g.triangles].all(1)
    tris = g.triangles[visible]
    pos, cov, ti, bary, nrm = _sample_on_triangles(rest, tris, density_mm2 * 1e6, rng, thickness=0.3)
    tex_path, uv_path = models / "gnm_skin_mona_lisa.png", models / "gnm_head_uvs.bin"
    smooth_n = (vn[tris[ti]] * bary[..., None]).sum(1)
    smooth_n /= np.linalg.norm(smooth_n, axis=1, keepdims=True).clip(1e-9)
    if tex_path.exists() and uv_path.exists():
        from PIL import Image
        img = np.asarray(Image.open(tex_path).convert("RGB"), dtype=np.float64)
        _, uvs = read_container(uv_path)
        uv_tris = uvs["uv_triangles"].astype(int)[visible]
        uv = (uvs["vertex_uvs"].astype(np.float64)[uv_tris[ti]] * bary[..., None]).sum(1)
        albedo = _texture_lookup(img, uv)
    else:
        albedo = np.tile(np.array([0.78, 0.60, 0.52]), (len(pos), 1)) * (1 + 0.04 * rng.standard_normal((len(pos), 1)))
    P.append(pos); S.append(cov); C.append(np.clip(albedo * shade(smooth_n), 0, 1)); A.append(np.full(len(pos), 0.96))

    # ---- eyes ----------------------------------------------------------------
    names = g.material_names
    table = np.array([[0.8, 0.78, 0.75]] * len(names))
    table[names.index("irises")] = [0.33, 0.27, 0.17]; table[names.index("pupils")] = [0.04, 0.03, 0.03]
    for c in (1, 2):
        tris = g.triangles[g.tri_component == c]
        front = rest[tris].mean(1)[:, 2] > rest[g.component_id == c][:, 2].mean() - 0.002
        tris = tris[front]
        pos, cov, ti, bary, nrm = _sample_on_triangles(rest, tris, 7e6, rng, thickness=0.3)
        m = g.material_id[tris[ti][np.arange(len(ti)), np.argmax(bary, 1)]]
        P.append(pos); S.append(cov); C.append(np.clip(table[m] * (0.75 + 0.25 * np.clip(nrm[:, [2]], 0, 1)), 0, 1))
        A.append(np.full(len(pos), 0.97))

    # ---- hair fuzz above the scalp --------------------------------------------
    head_top = rest[g.component_id == 0, 1].max()
    scalp_v = (g.component_id == 0) & (g.region_id == 255) & ~inside & \
        ((rest[:, 1] > head_top - 0.075) | ((rest[:, 2] < 0.02) & (rest[:, 1] > head_top - 0.16)))
    scalp_t = g.triangles[(g.tri_component == 0) & scalp_v[g.triangles].all(1)]
    if len(scalp_t):
        pos, cov, ti, bary, nrm = _sample_on_triangles(rest, scalp_t, 0.35e6, rng)
        sn = (vn[scalp_t[ti]] * bary[..., None]).sum(1); sn /= np.linalg.norm(sn, axis=1, keepdims=True).clip(1e-9)
        height = rng.uniform(0.002, 0.022, len(pos))
        droop = np.array([0.0, -0.35, -0.25]) * (height[:, None] / 0.022)
        d = sn + droop; d /= np.linalg.norm(d, axis=1, keepdims=True)
        hp = pos + d * height[:, None] + rng.normal(0, 0.0012, pos.shape)
        r_long, r_thin = 0.0028, 0.0006
        e1 = np.cross(d, np.array([0.0, 0.0, 1.0])); e1 /= np.linalg.norm(e1, axis=1, keepdims=True).clip(1e-9)
        e2 = np.cross(d, e1)
        hc = r_long ** 2 * d[:, :, None] * d[:, None, :] + r_thin ** 2 * (e1[:, :, None] * e1[:, None, :] + e2[:, :, None] * e2[:, None, :])
        tone = (0.16 + 0.22 * rng.random((len(pos), 1))) * np.array([[0.55, 0.42, 0.30]]) * (0.6 + 0.6 * height[:, None] / 0.022)
        P.append(hp); S.append(hc); C.append(np.clip(tone * shade(sn) * 1.6, 0, 1)); A.append(rng.uniform(0.35, 0.8, len(pos)))

    pos = np.concatenate(P); cov = np.concatenate(S); rgb = np.concatenate(C); alpha = np.concatenate(A)
    # canonical -> the "foreign" world frame
    s, R, t = truth["scale"], truth["rotation"], truth["translation"]
    xyz = s * pos @ R.T + t
    cov_w = s * s * np.einsum("ab,nbc,dc->nad", R, cov, R)
    evals, evecs = np.linalg.eigh(cov_w)
    evecs[np.linalg.det(evecs) < 0, :, 0] *= -1
    write_ply(out_path, xyz.astype(np.float32), ((rgb - 0.5) / SH_C0).astype(np.float32),
              np.log(alpha / (1 - alpha)).astype(np.float32), (0.5 * np.log(np.maximum(evals, 1e-12))).astype(np.float32),
              mat_to_quat(evecs).astype(np.float32))
    truth["count"] = int(len(pos))
    return truth
