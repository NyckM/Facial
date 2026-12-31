"""GNMW container reader and NumPy forward pass for the GNM head.

Reads the same `gnm_head_web.bin` the browser loads (int8-quantised PCA bases,
one float32 scale per component), so the mesh the backend binds a splat to is
bit-for-bit the mesh the front-end deforms it with.

Container format and forward maths follow xrblocks/samples/avatar_lab/gnm
(Apache-2.0) and google/GNM gnm_common.py (Apache-2.0).
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

MAGIC = 0x574D4E47  # b'GNMW' read little-endian

_DTYPES = {
    "float32": np.float32,
    "int8": np.int8,
    "uint8": np.uint8,
    "uint16": np.uint16,
    "int32": np.int32,
}


def read_container(path: str | Path) -> tuple[dict, dict[str, np.ndarray]]:
    raw = Path(path).read_bytes()
    magic, version, header_len = struct.unpack_from("<III", raw, 0)
    if magic != MAGIC:
        raise ValueError(f"{path}: not a GNMW container")
    if version != 1:
        raise ValueError(f"{path}: unsupported GNMW version {version}")
    header = json.loads(raw[12 : 12 + header_len].decode("utf-8"))
    base = 12 + header_len
    sections = {}
    for s in header["sections"]:
        dt = np.dtype(_DTYPES[s["dtype"]])
        arr = np.frombuffer(raw, dtype=dt, count=s["byteLength"] // dt.itemsize,
                            offset=base + s["offset"])
        sections[s["name"]] = arr.reshape(s["shape"]) if "shape" in s else arr
    return header["meta"], sections


def rodrigues(aa: np.ndarray) -> np.ndarray:
    """Axis-angle (..., 3) -> rotation matrices (..., 3, 3)."""
    aa = np.asarray(aa, dtype=np.float64)
    angle = np.sqrt(np.maximum((aa * aa).sum(-1), 1e-16))
    ax = aa / angle[..., None]
    s, c = np.sin(angle), np.cos(angle)
    t = 1 - c
    x, y, z = ax[..., 0], ax[..., 1], ax[..., 2]
    R = np.stack([
        c + t * x * x, t * x * y - s * z, t * x * z + s * y,
        t * x * y + s * z, c + t * y * y, t * y * z - s * x,
        t * x * z - s * y, t * y * z + s * x, c + t * z * z,
    ], -1)
    return R.reshape(aa.shape[:-1] + (3, 3))


def expression_regions(names: list[str]) -> dict[str, tuple[int, int]]:
    """Contiguous PCA regions: name -> (start, count)."""
    import re
    regions: dict[str, list[int]] = {}
    key = None
    for i, n in enumerate(names):
        nxt = re.sub(r"_mean$", "", re.sub(r"_?\d+$", "", n))
        if nxt != key:
            key = nxt
            regions[key] = [i, 0]
        regions[key][1] += 1
    return {k: (v[0], v[1]) for k, v in regions.items()}


class GNMHead:
    def __init__(self, path: str | Path):
        self.meta, s = read_container(path)
        self.V = int(self.meta["numVertices"])
        self.J = int(self.meta["numJoints"])
        self.identity_dim = int(self.meta["identityDim"])
        self.expression_dim = int(self.meta["expressionDim"])
        self.template = s["template"].astype(np.float64)
        self.triangles = s["triangles"].astype(np.int32)
        self.quads = s["quads"].astype(np.int32)
        self.template_joints = s["template_joints"].astype(np.float64)
        self.joint_parents = s["joint_parents"].astype(np.int32)
        self.skinning_weights = s["skinning_weights"].astype(np.float64)  # [J, V]
        self.joint_identity_basis = s["joint_identity_basis"].astype(np.float64)
        self.identity_basis_q = s["identity_basis"]          # int8 [Kid, 3V]
        self.identity_scales = s["identity_scales"].astype(np.float64)
        self.expression_basis_q = s["expression_basis"]      # int8 [Kex, 3V]
        self.expression_scales = s["expression_scales"].astype(np.float64)
        self.component_id = s["component_id"].astype(np.int32)
        self.material_id = s["material_id"].astype(np.int32)
        self.region_id = s["region_id"].astype(np.int32)
        self.landmark_indices = s["landmark_indices"].astype(np.int32)
        self.landmark_weights = s["landmark_weights"].astype(np.float64)
        self.component_names = list(self.meta["componentNames"])
        self.material_names = list(self.meta["materialNames"])
        self.region_names = list(self.meta["regionNames"])
        self.joint_names = list(self.meta["jointNames"])
        self.expression_names = list(self.meta["expressionNames"])
        self.regions = expression_regions(self.expression_names)
        self.tri_component = self.component_id[self.triangles[:, 0]]

    # -- basis access -------------------------------------------------------
    def identity_basis(self, k: slice | np.ndarray, verts=None) -> np.ndarray:
        """Dequantised identity basis rows -> [K, V', 3] (metres per unit)."""
        return self._basis(self.identity_basis_q, self.identity_scales, k, verts)

    def expression_basis(self, k, verts=None) -> np.ndarray:
        return self._basis(self.expression_basis_q, self.expression_scales, k, verts)

    def _basis(self, q, scales, k, verts):
        rows = q[k].reshape(-1, self.V, 3)
        if verts is not None:
            rows = rows[:, verts]
        return rows.astype(np.float64) * np.atleast_1d(scales[k])[:, None, None]

    # -- forward ------------------------------------------------------------
    def bind_vertices(self, identity=None, expression=None) -> np.ndarray:
        v = self.template.copy()
        if identity is not None:
            idv = np.asarray(identity, dtype=np.float64)
            nz = np.nonzero(idv)[0]
            if len(nz):
                v += ((idv[nz] * self.identity_scales[nz]) @
                      self.identity_basis_q[nz].astype(np.float64)).reshape(-1, 3)
        if expression is not None:
            ex = np.asarray(expression, dtype=np.float64)
            nz = np.nonzero(ex)[0]
            if len(nz):
                v += ((ex[nz] * self.expression_scales[nz]) @
                      self.expression_basis_q[nz].astype(np.float64)).reshape(-1, 3)
        return v

    def bind_joints(self, identity=None) -> np.ndarray:
        j = self.template_joints.copy()
        if identity is not None:
            idv = np.asarray(identity, dtype=np.float64)
            j += np.tensordot(idv, self.joint_identity_basis[: len(idv)], axes=1)
        return j

    def joint_transforms(self, identity=None, rotations=None, translation=None):
        """World rotation [J,3,3] and skinning translation [J,3] per joint."""
        joints = self.bind_joints(identity)
        rot = np.zeros((self.J, 3)) if rotations is None else np.asarray(rotations, float)
        tr = np.zeros(3) if translation is None else np.asarray(translation, float)
        local = rodrigues(rot)
        Rw = np.zeros((self.J, 3, 3))
        tw = np.zeros((self.J, 3))
        for j in range(self.J):
            p = int(self.joint_parents[j])
            if j == 0:
                Rw[0] = local[0]
                tw[0] = joints[0] + tr
            else:
                Rw[j] = Rw[p] @ local[j]
                tw[j] = Rw[p] @ (joints[j] - joints[p]) + tw[p]
        skin_t = tw - np.einsum("jab,jb->ja", Rw, joints)
        return Rw, skin_t, tw

    def forward(self, identity=None, expression=None, rotations=None, translation=None):
        bind = self.bind_vertices(identity, expression)
        Rw, skin_t, _ = self.joint_transforms(identity, rotations, translation)
        out = np.zeros_like(bind)
        for j in range(self.J):
            w = self.skinning_weights[j][:, None]
            out += w * (bind @ Rw[j].T + skin_t[j])
        return out

    def landmarks68(self, vertices: np.ndarray) -> np.ndarray:
        return (vertices[self.landmark_indices] * self.landmark_weights[..., None]).sum(1)
