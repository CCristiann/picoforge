"""A small streaming GGUF v3 writer for the Inkling 2 conversion.

Metadata values: bool, int (written as uint32, or uint64 above 2^32), float (float32), str, and
lists of one of those. Tensors are (name, ggml type, dims innermost-first, size, writer), where
writer(f) writes exactly `size` bytes; every tensor starts on a 32-byte boundary (GGUF default
alignment) and the file is hashed as it is written, so the sha256 needs no second read.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import struct

ALIGN = 32


def _string(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def _scalar(v) -> tuple[int, bytes]:
    if isinstance(v, bool):
        return 7, struct.pack("<?", v)
    if isinstance(v, int):
        if v < 0:
            raise ValueError("negative metadata integers are not used")
        return (4, struct.pack("<I", v)) if v < 2 ** 32 else (10, struct.pack("<Q", v))
    if isinstance(v, float):
        return 6, struct.pack("<f", v)
    if isinstance(v, str):
        return 8, _string(v)
    raise TypeError(f"unsupported metadata value {v!r}")


def _kv(key: str, value) -> bytes:
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError(f"{key}: empty array")
        kinds = {_scalar(v)[0] for v in value}
        if len(kinds) != 1:
            raise ValueError(f"{key}: mixed array element types")
        kind = kinds.pop()
        body = b"".join(_scalar(v)[1] for v in value)
        return _string(key) + struct.pack("<IIQ", 9, kind, len(value)) + body
    kind, body = _scalar(value)
    return _string(key) + struct.pack("<I", kind) + body


class _Hashing:
    def __init__(self, f):
        self.f, self.h, self.n = f, hashlib.sha256(), 0

    def write(self, b) -> None:
        self.h.update(b)
        self.n += len(b)
        self.f.write(b)


def write_gguf(out: Path, metadata: dict, tensors: list) -> str:
    """Writes `out` (via out.part, renamed at the end) and returns its sha256."""
    kv = b"".join(_kv(k, v) for k, v in metadata.items())
    table, offset, placed = b"", 0, []
    for name, gtype, dims, size, writer in tensors:
        offset = (offset + ALIGN - 1) // ALIGN * ALIGN
        table += _string(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims)
        table += struct.pack("<IQ", gtype, offset)
        placed.append((offset, size, writer, name))
        offset += size
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata)) + kv + table
    base = (len(header) + ALIGN - 1) // ALIGN * ALIGN
    out = Path(out)
    tmp = out.with_suffix(out.suffix + ".part")
    with open(tmp, "wb") as raw:
        f = _Hashing(raw)
        f.write(header + bytes(base - len(header)))
        for offset, size, writer, name in placed:
            f.write(bytes(base + offset - f.n))
            start = f.n
            writer(f)
            if f.n - start != size:
                raise AssertionError(f"{name}: writer wrote {f.n - start} bytes, expected {size}")
    tmp.rename(out)
    return f.h.hexdigest()
