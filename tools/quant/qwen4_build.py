"""qwen4_build.py — build picoforge's qwen4exp GGUF from the official Qwen4 checkpoint.

  qwen4_build.py SOURCE_DIR TEMPLATE.gguf OUT.gguf [--experts q4|q2] [--imatrix PATH]
                 [--threads 12] [--layers N]

SOURCE_DIR holds config.json and the safetensors shards (BF16). TEMPLATE is any llama.cpp GGUF
of the same model: only its tokenizer.* keys are copied. The output has the layout the engine
reads (tools/oracle/qwen4_config.py: Q8_0 dense, F16 hyper-connections, BF16 embeddings and
n-gram table, MTP layer as the last block) with the routed experts of the trunk in

  q4 (default)  Q4_K gate/up, MXFP4 down
  q2            IQ2_XXS gate/up, Q2_K down

An imatrix (llama.cpp format, per expert) weights the experts' quantization error by how much
each input column is used; without it every column counts the same. --layers N keeps the first
N layers' tensors and drops the n-gram table (a smoke test: the file does not load).
"""

import argparse
import concurrent.futures as cf
import ctypes
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "oracle"), str(HERE.parent / "synth")]
import qw4q  # noqa: E402
import qwen4_config as ref  # noqa: E402
from gguf_header import _Reader  # noqa: E402
from imatrix import Imatrix, file_sha256  # noqa: E402
from make_qwen4_graph import q4_experts  # noqa: E402
from qwen4_hf import Source, bf16_to_f32, ple_shards, tensors as hf_tensors  # noqa: E402

ALIGN = 32
PAGE = 16384        # Apple Silicon page size
MXFP4_LEVELS = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], "<f4")
MXFP4_EDGES = (MXFP4_LEVELS[1:] + MXFP4_LEVELS[:-1]) / 2


def string(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def kv(key: str, value) -> bytes:
    """One metadata pair; integers are u32 (u64 in arrays), as the engine's reader expects."""
    if isinstance(value, str): kind, data = 8, string(value)
    elif isinstance(value, bool): kind, data = 7, struct.pack("<?", value)
    elif isinstance(value, float) or key.endswith(("freq_base", "epsilon")): kind, data = 6, struct.pack("<f", value)
    elif isinstance(value, list): kind, data = 9, struct.pack("<IQ", 10, len(value)) + struct.pack(f"<{len(value)}Q", *value)
    else: kind, data = 4, struct.pack("<I", value)
    return string(key) + struct.pack("<I", kind) + data


def tokenizer_kvs(template: Path) -> list:
    """The template's tokenizer.* pairs as raw bytes (tokens, merges, types, chat template)."""
    out = []
    with open(template, "rb") as f:
        r = _Reader(f)
        if f.read(4) != b"GGUF": raise ValueError(f"{template}: not a GGUF")
        r.unpack("<I"); r.unpack("<Q"); count = r.unpack("<Q")
        for _ in range(count):
            start = f.tell(); key = r.string(); r.value(r.unpack("<I")); end = f.tell()
            if key.startswith("tokenizer."):
                f.seek(start); out.append(f.read(end - start))
    if not out: raise ValueError(f"{template}: no tokenizer keys")
    return out


def ds4q():
    lib = qw4q.lib()
    lib.ds4q_quantize_init.argtypes = [ctypes.c_int]
    lib.ds4q_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                        ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    lib.ds4q_quantize_chunk.restype = ctypes.c_size_t
    return lib


def ggml_rows(qtype: int, x: np.ndarray, importance=None) -> bytes:
    """Q8_0 or Q4_K blocks of the rows of x, through the GGML encoder."""
    x = np.ascontiguousarray(x, "<f4")
    block, nbytes = {8: (32, 34), 12: (256, 144)}[qtype]
    out = np.empty(x.size // block * nbytes, np.uint8)
    w = None if importance is None else np.ascontiguousarray(importance, "<f4")
    lib = ds4q()
    n = lib.ds4q_quantize_chunk(qtype, x.ctypes.data, out.ctypes.data, 0, x.shape[0], x.shape[1],
                                None if w is None else w.ctypes.data)
    if n != out.size: raise ValueError(f"GGML type {qtype}: wrote {n} of {out.size} bytes")
    return out.tobytes()


def mxfp4_rows(x: np.ndarray, importance=None) -> bytes:
    """MXFP4: blocks of 32 values share a power of two 2^(e-127); each value is a sign and one
    of eight magnitudes (0, 0.5, 1, 1.5, 2, 3, 4, 6). For each block the exponent with the
    smallest (importance-weighted) squared error among four candidates is kept."""
    rows, cols = x.shape
    v = np.ascontiguousarray(x, "<f4").reshape(-1, 32)
    w = np.ones(32, "<f4") if importance is None else np.maximum(np.asarray(importance, "<f4").reshape(-1, 32), 1e-20)
    w = np.broadcast_to(w if w.ndim == 1 else np.tile(w, (rows, 1)), v.shape)
    top = np.abs(v).max(axis=1)
    centre = np.where(top > 0, np.ceil(np.log2(np.maximum(top, 1e-38) / 6)), 0).astype(np.int64) + 127
    best_err = np.full(v.shape[0], np.inf); best_e = np.zeros(v.shape[0], np.int64)
    best_m = np.zeros(v.shape, np.uint8)
    for shift in (-2, -1, 0, 1):
        e = np.clip(centre + shift, 2, 252)
        scale = np.exp2((e - 127).astype(np.float64))[:, None]
        m = np.digitize(np.abs(v) / scale, MXFP4_EDGES).astype(np.uint8)
        err = (w * (np.abs(v) - MXFP4_LEVELS[m] * scale) ** 2).sum(axis=1)
        better = err < best_err
        best_err[better], best_e[better], best_m[better] = err[better], e[better], m[better]
    codes = best_m | (np.signbit(v).astype(np.uint8) << 3)
    out = np.empty((v.shape[0], 17), np.uint8)
    out[:, 0] = best_e
    out[:, 1:] = codes[:, :16] | (codes[:, 16:] << 4)
    return out.tobytes()


def encode(fmt: str, a: np.ndarray, importance=None, mode=qw4q.COMPAT) -> bytes:
    """a: FP32 [rows, columns] in PyTorch order (a GGUF row = a row of the matrix)."""
    a = a.reshape(1, -1) if a.ndim == 1 else a
    if fmt == "F32": return np.ascontiguousarray(a, "<f4").tobytes()
    if fmt == "F16": return a.astype("<f2").tobytes()
    if fmt == "BF16":
        bits = np.ascontiguousarray(a, "<f4").view("<u4")
        if (bits & 0xFFFF).any(): raise ValueError("BF16 output needs values that came from BF16 unchanged")
        return (bits >> 16).astype("<u2").tobytes()
    if fmt == "Q8_0": return ggml_rows(8, a)
    if fmt == "Q4_K": return ggml_rows(12, a, importance)
    if fmt == "MXFP4": return mxfp4_rows(a, importance)
    uniform = np.ones(a.shape[1], "<f4") if importance is None else importance
    return qw4q.quantize({"IQ2_XXS": qw4q.IQ2_XXS, "Q2_K": qw4q.Q2_K}[fmt], np.ascontiguousarray(a, "<f4"), uniform,
                         mode if fmt == "IQ2_XXS" else qw4q.COMPAT)


def encode_experts(name, fmt, raw, width, imatrix, pool) -> bytes:
    """Routed experts [experts, rows, columns] (BF16 view), one expert per task; `width` pads the
    columns with zeros of zero importance (Q2_K needs a multiple of 256)."""
    # the MTP layer is not in a trunk imatrix: its experts are quantized unweighted
    weighted = imatrix is not None and name + ".in_sum2" in imatrix.tensors

    def one(e):
        x = bf16_to_f32(np.asarray(raw[e]))
        w = imatrix.expert_importance(name, e, x) if weighted else None
        if width > x.shape[1]:
            x = np.pad(x, ((0, 0), (0, width - x.shape[1])))
            w = None if w is None else np.pad(w, (0, width - w.shape[0]))
        return encode(fmt, x, w)
    return b"".join(pool.map(one, range(raw.shape[0])))


def metadata(hf, cfg, src, rows) -> dict:
    meta = {"general.architecture": "qwen4exp", "general.name": "Qwen4-35B-A3B", "general.alignment": ALIGN,
            **ref.reference_metadata(hf)}
    if cfg.get("ple_layer_ids"):
        _, constants = ple_shards(cfg)
        meta[ref.PREFIX + "ple.row_count"] = rows
        for key, name in constants.items():
            meta[ref.PREFIX + "ple." + key] = [int(x) for x in src.raw(name)]
    ff = cfg["moe_intermediate_size"]           # Q2_K pads the down input to 256; Q4 files carry the keys unused
    meta.update({"ds4.qwen4.down.logical_input": ff, "ds4.qwen4.down.physical_input": (ff + 255) // 256 * 256})
    ref.check_metadata(hf, meta)
    return meta


def build(args) -> str:
    hf = json.loads((args.source / "config.json").read_text())
    cfg, src = hf["text_config"], Source(args.source)
    shards, _ = ple_shards(cfg) if cfg.get("ple_layer_ids") else ([], None)
    rows = sum(src.raw(s).shape[0] for s in shards)
    plan = ref.reference_tensors(hf, rows)
    if args.experts == "q4": plan = q4_experts(plan, hf)
    thunks = dict(hf_tensors(src, cfg))
    if args.layers is not None:
        plan = {n: p for n, p in plan.items() if n != "per_layer_token_embd.weight" and
                (not n.startswith("blk.") or int(n.split(".")[1]) < args.layers)}
    missing = set(plan) - set(thunks) - {"per_layer_token_embd.weight"}
    if missing: raise ValueError(f"no source for {sorted(missing)[:5]}")
    meta = metadata(hf, cfg, src, rows)
    pairs = [kv(k, v) for k, v in meta.items()] + tokenizer_kvs(args.template)
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(plan), len(pairs)) + b"".join(pairs))
    # A tensor's entry has a fixed size, so the data start is known before the offsets are.
    entries = sum(len(string(name)) + 4 + 8 * len(shape) + 4 + 8 for name, (shape, _, _) in plan.items())
    start = (len(header) + entries + ALIGN - 1) // ALIGN * ALIGN
    offset, offsets = 0, {}
    for name, (shape, fmt, _) in plan.items():
        type_id, block, nbytes = ref.FORMATS[fmt]
        size = int(np.prod(shape, dtype=np.int64)) // block * nbytes
        offset = (offset + ALIGN - 1) // ALIGN * ALIGN
        if name == "per_layer_token_embd.weight":
            # The engine reads the n-gram table from the SSD and maps the tensors around it into
            # Metal buffers, which begin and end on pages: the table must do the same in the file.
            offset += -(start + offset) % PAGE
            if size % PAGE: raise ValueError("the n-gram table is not a whole number of pages")
        offsets[name] = (offset, size)
        header += string(name) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, type_id, offset)
        offset += size
    assert len(header) + ALIGN > start >= len(header)
    imatrix = Imatrix(args.imatrix, file_sha256(args.imatrix)) if args.imatrix else None
    ds4q().ds4q_quantize_init(8); ds4q().ds4q_quantize_init(12)
    with open(args.out, "wb") as f, cf.ThreadPoolExecutor(args.threads) as pool:
        f.write(header + bytes(start - len(header)))
        for i, (name, (shape, fmt, _)) in enumerate(plan.items()):
            at, size = offsets[name]
            f.seek(start + at)
            if name == "per_layer_token_embd.weight":      # BF16 rows copied as they are, shard by shard
                written = sum(f.write(np.asarray(src.raw(s)).tobytes()) for s in shards)
            elif name.endswith("_exps.weight"):
                written = f.write(encode_experts(name, fmt, thunks[name](), shape[0], imatrix, pool))
            else:
                a = thunks[name]()
                if list(reversed(a.shape)) != list(shape): raise ValueError(f"{name}: source {a.shape}, plan {shape}")
                written = f.write(encode(fmt, a))
            if written != size: raise ValueError(f"{name}: wrote {written} bytes, planned {size}")
            print(f"[{i + 1}/{len(plan)}] {name} {fmt} {size}", flush=True)
        f.truncate(start + offset)
    h = hashlib.sha256()
    with open(args.out, "rb") as f:
        while chunk := f.read(1 << 24): h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path); ap.add_argument("template", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--experts", choices=("q4", "q2"), default="q4")
    ap.add_argument("--imatrix", type=Path); ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--layers", type=int)
    args = ap.parse_args()
    print(f"{args.out}: sha256 {build(args)}")


if __name__ == "__main__":
    main()
