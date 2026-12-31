"""Read and write standard 3D Gaussian Splatting .ply files (INRIA layout)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814

_PLY_TYPES = {"float": "f4", "float32": "f4", "double": "f8", "float64": "f8", "uchar": "u1", "uint8": "u1",
              "char": "i1", "int8": "i1", "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
              "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4"}


def read_ply(path: str | Path) -> dict:
    """Returns dict(xyz, f_dc, f_rest, opacity (logit), scale (log), rot (wxyz), sh_degree)."""
    raw = Path(path).read_bytes()
    end = raw.find(b"end_header")
    if end < 0 or not raw.startswith(b"ply"):
        raise ValueError("not a PLY file")
    header = raw[:end].decode("ascii", "replace").splitlines()
    data_start = raw.index(b"\n", end) + 1
    fmt = next((l.split()[1] for l in header if l.startswith("format")), "")
    if fmt not in ("binary_little_endian",):
        raise ValueError(f"unsupported PLY format '{fmt}' (need binary_little_endian)")
    count, props, in_vertex = 0, [], False
    for line in header:
        tok = line.split()
        if not tok:
            continue
        if tok[0] == "element":
            in_vertex = tok[1] == "vertex"
            if in_vertex:
                count = int(tok[2])
        elif tok[0] == "property" and in_vertex:
            if tok[1] == "list":
                raise ValueError("list properties on vertices are not supported")
            props.append((tok[2], "<" + _PLY_TYPES[tok[1]]))
    names = [p[0] for p in props]
    need = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "rot_0", "rot_1", "rot_2", "rot_3"]
    missing = [n for n in need if n not in names]
    if missing:
        raise ValueError("not a Gaussian-splat PLY (missing %s). Compressed .spz/.sog/.splat files must be "
                         "exported as a standard 3DGS .ply first." % ", ".join(missing))
    arr = np.frombuffer(raw, dtype=np.dtype(props), count=count, offset=data_start)
    col = lambda *n: np.stack([arr[k].astype(np.float32) for k in n], 1)
    rest = sorted((n for n in names if n.startswith("f_rest_")), key=lambda n: int(n.split("_")[-1]))
    f_rest = col(*rest) if rest else np.zeros((count, 0), np.float32)
    k = f_rest.shape[1] // 3
    degree = {0: 0, 3: 1, 8: 2, 15: 3}.get(k, 0)
    scale_names = [n for n in ("scale_0", "scale_1", "scale_2") if n in names]
    scale = col(*scale_names)
    if scale.shape[1] == 2:                       # 2DGS surfels: give them a thin third axis
        scale = np.concatenate([scale, np.full((count, 1), np.log(1e-5), np.float32)], 1)
    out = dict(xyz=col("x", "y", "z"), f_dc=col("f_dc_0", "f_dc_1", "f_dc_2"), f_rest=f_rest,
               opacity=arr["opacity"].astype(np.float32), scale=scale,
               rot=col("rot_0", "rot_1", "rot_2", "rot_3"), sh_degree=degree)
    ok = np.isfinite(out["xyz"]).all(1) & np.isfinite(out["scale"]).all(1) & np.isfinite(out["opacity"])
    if not ok.all():
        for key in ("xyz", "f_dc", "f_rest", "opacity", "scale", "rot"):
            out[key] = out[key][ok]
    return out


def write_ply(path: str | Path, xyz, f_dc, opacity, scale, rot, f_rest=None) -> None:
    n = len(xyz)
    f_rest = np.zeros((n, 0), np.float32) if f_rest is None else f_rest
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"] + \
            [f"f_rest_{i}" for i in range(f_rest.shape[1])] + \
            ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    arr = np.zeros(n, dtype=[(k, "<f4") for k in names])
    for i, k in enumerate("xyz"):
        arr[k] = xyz[:, i]
    for i in range(3):
        arr[f"f_dc_{i}"] = f_dc[:, i]; arr[f"scale_{i}"] = scale[:, i]
    for i in range(f_rest.shape[1]):
        arr[f"f_rest_{i}"] = f_rest[:, i]
    for i in range(4):
        arr[f"rot_{i}"] = rot[:, i]
    arr["opacity"] = opacity
    header = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n + \
             "".join(f"property float {k}\n" for k in names) + "end_header\n"
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(arr.tobytes())
