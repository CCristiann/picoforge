"""Read tensors of a Hugging Face safetensors checkpoint by HTTP range requests.

The Mistral 5 Nano shards (63 GB) do not fit beside its conversion on the reference machine, so the
converter and the reference never store them: each tensor's bytes are fetched when needed. Headers
are cached on disk. Adjacent tensors are fetched as one range, split in 64 MB parts read in parallel.
"""
from __future__ import annotations

import json
import struct
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

DTYPES = {"BF16": np.uint16, "F32": np.float32, "F16": np.float16, "U8": np.uint8, "I8": np.int8}
PART = 64 << 20
GAP = 4 << 20


def _get(url: str, start: int, end: int, tries: int = 5) -> bytes:
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end - 1}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) == end - start:
                return data
        except OSError:
            if attempt == tries - 1:
                raise
    raise IOError(f"short read {url} [{start}, {end})")


def bf16_to_f32(a: np.ndarray) -> np.ndarray:
    return (a.astype(np.uint32) << 16).view(np.float32)


class Remote:
    def __init__(self, repo: str, revision: str, cache: Path):
        self.base = f"https://huggingface.co/{repo}/resolve/{revision}/"
        cache.mkdir(parents=True, exist_ok=True)
        index = json.loads(self.text("consolidated.safetensors.index.json", cache))
        self.index: dict[str, tuple] = {}
        for shard in sorted(set(index["weight_map"].values())):
            hp = cache / f"{shard}.header.json"
            if not hp.exists():
                n = struct.unpack("<Q", _get(self.base + shard, 0, 8))[0]
                hp.write_bytes(_get(self.base + shard, 8, 8 + n))
            raw = hp.read_bytes()
            header = json.loads(raw)
            header.pop("__metadata__", None)
            for k, v in header.items():
                a, b = v["data_offsets"]
                self.index[k] = (shard, 8 + len(raw) + a, 8 + len(raw) + b, v["dtype"], v["shape"])
        self.pool = ThreadPoolExecutor(8)

    def text(self, name: str, cache: Path) -> str:
        p = cache / name
        if not p.exists():
            p.write_bytes(urllib.request.urlopen(self.base + name, timeout=120).read())
        return p.read_text()

    def fetch(self, keys) -> dict[str, np.ndarray]:
        """The tensors named in keys, BF16 kept as uint16 bit patterns."""
        by_shard: dict[str, list] = {}
        for k in keys:
            shard, a, b, _, _ = self.index[k]
            by_shard.setdefault(shard, []).append((a, b, k))
        out = {}
        for shard, items in by_shard.items():
            items.sort()
            runs: list[list] = []
            for a, b, k in items:
                if runs and a - runs[-1][1] < GAP:
                    runs[-1][1] = max(runs[-1][1], b)
                    runs[-1][2].append((a, b, k))
                else:
                    runs.append([a, b, [(a, b, k)]])
            for ra, rb, members in runs:
                parts = [(s, min(s + PART, rb)) for s in range(ra, rb, PART)]
                buf = b"".join(self.pool.map(lambda p: _get(self.base + shard, *p), parts))
                for a, b, k in members:
                    _, _, _, dt, shape = self.index[k]
                    t = DTYPES[dt]
                    out[k] = np.frombuffer(buf, t, (b - a) // np.dtype(t).itemsize, a - ra).reshape(shape)
        return out
