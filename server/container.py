"""Writer for the GNMW typed-array container (the reader lives in gnmw.py).

Layout: 'GNMW' | uint32 version | uint32 header length | JSON header | payload.
The header is space-padded and every section is 8-byte aligned so the browser
can view each one in place as a typed array.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

_NAMES = {np.dtype("float32"): "float32", np.dtype("int8"): "int8", np.dtype("uint8"): "uint8",
          np.dtype("uint16"): "uint16", np.dtype("int32"): "int32", np.dtype("uint32"): "uint32"}


def write_container(path: str | Path, meta: dict, sections: dict[str, np.ndarray]) -> int:
    entries, blobs, offset = [], [], 0
    for name, arr in sections.items():
        arr = np.ascontiguousarray(arr)
        if arr.dtype not in _NAMES:
            raise TypeError(f"section {name}: unsupported dtype {arr.dtype}")
        pad = (-offset) % 8
        if pad:
            blobs.append(b"\0" * pad); offset += pad
        data = arr.tobytes()
        entries.append({"name": name, "dtype": _NAMES[arr.dtype], "shape": list(arr.shape),
                        "offset": offset, "byteLength": len(data)})
        blobs.append(data); offset += len(data)
    header = json.dumps({"meta": meta, "sections": entries}, separators=(",", ":")).encode("utf-8")
    header += b" " * ((-(12 + len(header))) % 8)
    with open(path, "wb") as f:
        f.write(b"GNMW" + struct.pack("<II", 1, len(header)) + header)
        for b in blobs:
            f.write(b)
    return 12 + len(header) + offset
