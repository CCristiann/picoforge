"""Minimal safetensors reader/writer for the Inkling 2 conversion (stdlib + numpy, no extra package).

Format: an 8-byte little-endian header length, a JSON header mapping each tensor name to
{dtype, shape, data_offsets: [begin, end)} relative to the data section, then the data. The
reader maps the file once and hands out zero-copy views; offsets are checked to lie inside the
file and not to overlap, because the converter trusts them to copy bytes exactly.
"""
from __future__ import annotations

import json
import mmap
from pathlib import Path
import struct

import numpy as np

# bytes per element of every dtype the official checkpoint uses
DTYPE_BYTES = {"F32": 4, "F16": 2, "BF16": 2, "U8": 1, "I8": 1, "F8_E4M3": 1, "I32": 4, "I64": 8}


def e4m3_table() -> np.ndarray:
    """All 256 float8 E4M3 (fn variant: no infinities, 0x7f/0xff are NaN) codes as float32."""
    out = np.empty(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if code & 0x80 else 1.0
        exp, man = (code >> 3) & 0xF, code & 0x7
        if exp == 0xF and man == 0x7:
            out[code] = np.nan
        elif exp == 0:
            out[code] = sign * man * 2.0 ** -9          # subnormal: man/8 * 2^(1-7)
        else:
            out[code] = sign * (1 + man / 8) * 2.0 ** (exp - 7)
    return out


_E4M3 = e4m3_table()


class SafeTensors:
    def __init__(self, path: Path):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            self._map = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        (n,) = struct.unpack_from("<Q", self._map, 0)
        if 8 + n > len(self._map):
            raise ValueError(f"{path}: header longer than the file")
        header = json.loads(bytes(self._map[8:8 + n]))
        self.metadata = header.pop("__metadata__", {})
        self._base = 8 + n
        self._entries = header
        spans = []
        for name, e in header.items():
            begin, end = e["data_offsets"]
            count = int(np.prod(e["shape"], dtype=np.int64))
            if e["dtype"] not in DTYPE_BYTES or end - begin != count * DTYPE_BYTES[e["dtype"]]:
                raise ValueError(f"{path}: {name}: dtype/shape do not match its byte span")
            if begin < 0 or self._base + end > len(self._map):
                raise ValueError(f"{path}: {name}: data outside the file")
            spans.append((begin, end, name))
        spans.sort()
        for (_, end, a), (begin, _, b) in zip(spans, spans[1:]):
            if begin < end:
                raise ValueError(f"{path}: {a} and {b} overlap")

    def names(self) -> list[str]:
        return list(self._entries)

    def info(self, name: str) -> tuple[str, tuple]:
        e = self._entries[name]
        return e["dtype"], tuple(e["shape"])

    def raw(self, name: str) -> memoryview:
        begin, end = self._entries[name]["data_offsets"]
        return memoryview(self._map)[self._base + begin:self._base + end]

    def array(self, name: str) -> np.ndarray:
        """The tensor as numpy: BF16 and F8_E4M3 widened to float32 exactly, other dtypes as stored."""
        dtype, shape = self.info(name)
        raw = self.raw(name)
        if dtype == "BF16":
            bits = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
            return bits.view(np.float32).reshape(shape)
        if dtype == "F8_E4M3":
            return _E4M3[np.frombuffer(raw, dtype=np.uint8)].reshape(shape)
        np_type = {"F32": np.float32, "F16": np.float16, "U8": np.uint8, "I8": np.int8,
                   "I32": np.int32, "I64": np.int64}[dtype]
        return np.frombuffer(raw, dtype=np_type).reshape(shape)


def write_safetensors(path: Path, tensors: dict) -> None:
    """Fixture writer: tensors maps name -> (dtype, array). BF16 inputs are float32 values that
    must be exact in BF16 (low 16 bits zero); F8_E4M3 and U8 inputs are raw uint8 codes."""
    header, chunks, offset = {}, [], 0
    for name, (dtype, array) in tensors.items():
        array = np.ascontiguousarray(array)
        if dtype == "BF16":
            bits = array.astype(np.float32).view(np.uint32)
            if np.any(bits & 0xFFFF):
                raise ValueError(f"{name}: value not exact in BF16")
            data = (bits >> 16).astype(np.uint16).tobytes()
        else:
            data = array.tobytes()
        header[name] = {"dtype": dtype, "shape": list(array.shape), "data_offsets": [offset, offset + len(data)]}
        chunks.append(data)
        offset += len(data)
    blob = json.dumps(header).encode()
    blob += b" " * (-len(blob) % 8)
    Path(path).write_bytes(struct.pack("<Q", len(blob)) + blob + b"".join(chunks))
