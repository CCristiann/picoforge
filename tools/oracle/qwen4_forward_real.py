"""The G3 reference on a real qwen4exp GGUF: the G1 graph oracle (qwen4_forward.py) with the
weights decoded on demand instead of from a fixture manifest.

  qwen4_forward_real.py MODEL.gguf HF_CONFIG.json --tokens ID ... --output OUT.npz [--layers N]
                        [--bf16 SOURCE_DIR]

With --bf16 the weights are the official checkpoint's, before any quantization (through
tools/quant/qwen4_hf.py, the converter the GGUF was built with): the quality reference. The
GGUF then only supplies the n-gram hash constants.

The operators are the same hash-pinned Transformers bodies; quantized tensors go through the
pinned reference decoder (in pieces of at most 32 MiB), F32/F16/BF16 are read directly. Two
things keep a 35B-parameter file within a few GiB of memory:
  - routed experts: the MoE block runs once with empty experts to learn which ones the router
    picks (routing does not read them), then only those are decoded;
  - the n-gram table is an embedding that reads its rows from the file.
CPU only, whole prefix at every call, minutes per run: for a dozen tokens.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/oracle"), str(ROOT / "tools/quant")]
import qwen4_forward as fwd  # noqa: E402
import qwen4_packed as packed  # noqa: E402
from gguf_header import read_header  # noqa: E402
from qwen4_hf import Source, bf16_to_f32, ple_shards, tensors as hf_tensors  # noqa: E402

DIRECT = {0: "<f4", 1: "<f2", 30: "<u2"}        # formats NumPy reads itself (30 = BF16)
TABLE = "per_layer_token_embd.weight"


def plain(value):
    return value.tolist() if isinstance(value, np.ndarray) else value


class RealWeights(fwd.Weights):
    def __init__(self, gguf, hf_config, reference=fwd.REFERENCE):
        self.path, self.reference = Path(gguf), Path(reference)
        meta, tensors = read_header(self.path)
        self.meta = {k: plain(v) for k, v in meta.items() if not k.startswith("tokenizer.")}
        self.tensors = {name: dict(type_id=int(t), shape=[int(d) for d in dims], file_offset=int(offset))
                        for name, (t, dims, offset) in tensors.items()}
        hf = json.loads(Path(hf_config).read_text())
        self.hf = hf.get("text_config", hf)
        self.fd = os.open(self.path, os.O_RDONLY)
        self.selected = {}                       # expert tensor name prefix -> experts to decode

    def rows(self, name, first, count):
        """`count` physical rows of `name` from row `first`, FP32 [count, columns]."""
        t = self.tensors[name]
        columns, kind = t["shape"][0], t["type_id"]
        block, size = packed.FORMATS[kind]
        row_bytes = columns // block * size
        raw = os.pread(self.fd, count * row_bytes, t["file_offset"] + first * row_bytes)
        if len(raw) != count * row_bytes: raise OSError(f"{name}: short read")
        if kind in DIRECT:
            a = np.frombuffer(raw, DIRECT[kind]).reshape(count, columns)
            return (a.astype("<u4") << 16).view("<f4") if kind == 30 else a.astype(np.float32)
        step = max(1, packed.BYTE_LIMIT // (columns * 4))
        return np.concatenate([packed.decode(self.reference, raw[i * row_bytes:(i + step) * row_bytes], kind,
                                             columns, min(step, count - i)) for i in range(0, count, step)])

    def physical(self, name):
        shape = self.tensors[name]["shape"]
        total = int(np.prod(shape[1:])) if len(shape) > 1 else 1
        want = self.selected.get(name)
        if want is None:
            return self.rows(name, 0, total).reshape(*shape[:0:-1], shape[0])
        out = np.zeros((shape[2], shape[1], shape[0]), np.float32)        # [experts, out, in]
        for e in want:
            out[e] = self.rows(name, e * shape[1], shape[1])
        return out

    def table(self):
        return TableRows(self)


class Bf16Weights(RealWeights):
    """The same tensors from the official BF16 safetensors, unquantized."""

    def __init__(self, gguf, hf_config, source):
        super().__init__(gguf, hf_config)
        self.src = Source(source)
        self.thunks = dict(hf_tensors(self.src, self.hf))
        self.shards = [self.src.raw(name) for name in ple_shards(self.hf)[0]]

    def rows(self, name, first, count):
        assert name == TABLE and count == 1
        for shard in self.shards:                # shards are consecutive row ranges of the table
            if first < shard.shape[0]: return bf16_to_f32(np.asarray(shard[first:first + 1]))
            first -= shard.shape[0]
        raise IndexError("n-gram row outside the table")

    def physical(self, name):
        want = self.selected.get(name)
        if want is None:
            return bf16_to_f32(np.asarray(a)) if (a := self.thunks[name]()).dtype != np.float32 else a
        raw = self.thunks[name]()                # routed experts: a BF16 view [experts, out, in]
        out = np.zeros(raw.shape, np.float32)
        for e in want: out[e] = bf16_to_f32(np.asarray(raw[e]))
        return out


class TableRows(nn.Module):
    """The n-gram table as an embedding that reads only the rows it is asked for."""

    def __init__(self, weights):
        super().__init__()
        self.w = weights
        self.weight = torch.zeros(0)             # the upstream code only asks this for its device

    def forward(self, ids):
        flat = ids.reshape(-1).tolist()
        rows = np.concatenate([self.w.rows(TABLE, i, 1) for i in flat])
        return torch.from_numpy(rows).reshape(*ids.shape, -1)


def install():
    """Replace the graph oracle's MoE step with the two-pass version, and its bounded product."""
    mlp = fwd.mlp

    def lazy_mlp(weights, p, x):
        names = [p + f"ffn_{part}_exps.weight" for part in ("gate", "up", "down")]
        weights.selected.update({n: [] for n in names})                  # pass 1: routing only
        ids = mlp(weights, p, x)[1]
        chosen = sorted(set(int(i) for i in np.asarray(ids).reshape(-1)))
        weights.selected.update({n: chosen for n in names})              # pass 2: the experts in use
        out = mlp(weights, p, x)
        for n in names: del weights.selected[n]
        return out

    def linear(w, x):                 # qwen4_forward.linear without the fixtures' 32 MiB bound
        product = np.ascontiguousarray(x, np.float32).astype(np.float64) @ w.astype(np.float64).T
        return torch.from_numpy(product.astype(np.float32))

    fwd.mlp, fwd.linear = lazy_mlp, linear


def forward(gguf, hf_config, tokens, layers=None, bf16=None):
    install()
    weights = Bf16Weights(gguf, hf_config, bf16) if bf16 else RealWeights(gguf, hf_config)
    return fwd.forward(gguf, tokens, layers=layers, weights=weights)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("hf_config", type=Path)
    parser.add_argument("--tokens", type=int, nargs="+", required=True)
    parser.add_argument("--layers", type=int)
    parser.add_argument("--bf16", type=Path, help="official checkpoint folder: unquantized weights")
    parser.add_argument("--output", type=Path, required=True, help=".npz trace, or .f32: the logits alone")
    args = parser.parse_args()
    with torch.no_grad():
        trace = fwd.flatten(forward(args.gguf, args.hf_config, args.tokens, args.layers, args.bf16))
    if args.output.suffix == ".f32":             # rows x vocabulary, as pf --logits writes them
        trace["logits"].astype("<f4").tofile(args.output); print(args.output); sys.exit(0)
    keep = {k: v for k, v in trace.items() if k in ("logits", "final", "embedding") or k.endswith((".output", ".moe_ids"))}
    np.savez(args.output, tokens=np.asarray(args.tokens, np.int32), **keep)
    print(args.output)
