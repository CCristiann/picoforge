"""Convert Mistral 5 Nano (mistralai/NemoChonk-Nano-95B-A7B-Preview) to picoforge's GGUF.

Formats (a model change only where noted):
- routed experts: the checkpoint's own MXFP4, repacked bit for bit from OCP pairs (code 2i in the
  low nibble of byte i) to GGUF blocks (column j and 16 + j in byte j). No change.
- large dense projections: Q8_0 from BF16 (the ggml reference rounding). Model change, measured.
- small projections (router, decay, beta, indexer weights), norms, convolution, gates: F32. No change.
- wide-residual gates stored as the weights the forward uses (sigmoid of the stored logits), as
  mlx-lm's sanitize computes them, in FP32.
The checkpoint is read with HTTP range requests (tools/m5/remote.py): it is never stored.
Text only: the vision encoder is not converted. The MTP layer is kept under mtp.*.

    tools/venv/bin/python tools/m5/convert.py --out models/Mistral-5-Nano/Mistral-5-Nano.gguf
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ink2"))
from gguf_write import write_gguf  # noqa: E402
from remote import Remote, bf16_to_f32  # noqa: E402

REPO, REVISION = "mistralai/NemoChonk-Nano-95B-A7B-Preview", "734979ee6f2e51b194a223139ce58b00f7a6dde2"
F32, Q8_0, MXFP4 = 0, 8, 39
SKIP = ("vision_encoder", "patch_merger", "pre_mm_projector_norm", "vision_language_adapter")


def f32(a: np.ndarray) -> np.ndarray:
    return bf16_to_f32(a) if a.dtype == np.uint16 else a.astype(np.float32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-x.astype(np.float64)))).astype(np.float32)


def q8_0(x: np.ndarray) -> bytes:
    """ggml quantize_row_q8_0_ref: d = amax / 127 (stored as fp16), q = roundf(x / d)."""
    out = []
    rows = x.reshape(-1, x.shape[-1])
    for s in range(0, rows.shape[0], 4096):
        b = f32(rows[s:s + 4096]).reshape(-1, 32)
        d = np.abs(b).max(axis=1) / 127.0
        inv = np.divide(1.0, d, out=np.zeros_like(d), where=d != 0)
        v = b * inv[:, None]
        q = np.trunc(v + np.copysign(0.5, v)).clip(-128, 127).astype(np.int8)
        blk = np.empty(b.shape[0], dtype=[("d", "<f2"), ("q", "i1", 32)])
        blk["d"], blk["q"] = d.astype(np.float16), q
        out.append(blk.tobytes())
    return b"".join(out)


def mxfp4_repack(codes: np.ndarray, scales: np.ndarray) -> bytes:
    """[rows, cols/2] OCP pairs + [rows, cols/32] E8M0 -> GGUF MXFP4 blocks of 17 bytes."""
    rows, half = codes.shape
    c = codes.reshape(rows, half // 16, 16)
    lo, hi = c & 15, c >> 4
    vals = np.empty((rows, half // 16, 32), np.uint8)
    vals[..., 0::2], vals[..., 1::2] = lo, hi                     # value order 0..31
    blk = np.empty((rows, half // 16, 17), np.uint8)
    blk[..., 0] = scales.reshape(rows, half // 16)
    blk[..., 1:] = vals[..., :16] | (vals[..., 16:] << 4)
    return blk.tobytes()


def reorder_updates(w: np.ndarray, heads: int, steps: int) -> np.ndarray:
    """Rows (head, step, d) -> (step, head, d), as the forward consumes the R update steps."""
    return w.reshape(heads, steps, -1, w.shape[-1]).transpose(1, 0, 2, 3).reshape(w.shape)


def bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def tokenizer_metadata(tekken: dict) -> dict:
    """Tekken (tiktoken ranks after num_special control ids) as a byte-level BPE vocabulary + merges."""
    cfg, n_special = tekken["config"], tekken["config"]["default_num_special_tokens"]
    enc = bytes_to_unicode()
    ranked = [base64.b64decode(v["token_bytes"]) for v in tekken["vocab"]]
    n_vocab = cfg["default_vocab_size"] - n_special
    ranked = ranked[:n_vocab]
    rank = {b: i for i, b in enumerate(ranked)}
    tokens, types = [""] * (n_special + n_vocab), [1] * (n_special + n_vocab)
    for s in tekken["special_tokens"]:
        tokens[s["rank"]], types[s["rank"]] = s["token_str"], 3 if s["is_control"] else 4
    for i, b in enumerate(ranked):
        tokens[n_special + i] = "".join(enc[x] for x in b)
    merges = []
    for i, b in enumerate(ranked):
        local = [(rank[b[:j]], rank[b[j:]]) for j in range(1, len(b)) if b[:j] in rank and b[j:] in rank]
        merges += [(i, l, r) for l, r in sorted(local)]
    merges.sort(key=lambda m: m[0])
    text = [tokens[n_special + l] + " " + tokens[n_special + r] for _, l, r in merges]
    return {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "tekken-v15",
            "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.token_type": types,
            "tokenizer.ggml.merges": text, "tokenizer.ggml.bos_token_id": 1,
            "tokenizer.ggml.eos_token_id": 2, "tokenizer.picoforge.pre_regex": cfg["pattern"],
            "tokenizer.picoforge.ignore_merges": True}


class Layers:
    """Raw checkpoint layers fetched on first use; the last two stay cached."""

    def __init__(self, remote: Remote):
        self.remote, self.cache = remote, {}

    def get(self, prefix: str) -> dict[str, np.ndarray]:
        if prefix not in self.cache:
            keys = [k for k in self.remote.index if k.startswith(prefix) and not k.endswith(".qscale_weight")]
            print(f"fetch {prefix} ({len(keys)} tensors)", flush=True)
            if len(self.cache) >= 2:
                self.cache.pop(next(iter(self.cache)))
            self.cache[prefix] = self.remote.fetch(keys)
        return self.cache[prefix]


class Plan:
    def __init__(self, layers: Layers):
        self.layers, self.tensors = layers, []

    def _add(self, name, gtype, dims, size, make):
        self.tensors.append((name, gtype, dims, size, lambda f: f.write(make())))

    def dense(self, name, prefix, key, rows, cols, fmt=Q8_0, rows_fn=None):
        size = rows * cols * 4 if fmt == F32 else rows * cols // 32 * 34
        def make():
            w = self.layers.get(prefix)[prefix + key]
            assert w.shape == (rows, cols), (name, w.shape)
            w = rows_fn(w) if rows_fn else w
            return f32(w).tobytes() if fmt == F32 else q8_0(w)
        self._add(name, fmt, [cols, rows], size, make)

    def vec(self, name, prefix, key, n, fn=f32):
        def make():
            v = fn(self.layers.get(prefix)[prefix + key])
            assert v.size == n, (name, v.shape)
            return v.astype(np.float32).tobytes()
        self._add(name, F32, [n], n * 4, make)

    def experts(self, name, prefix, proj, n, rows, cols):
        def make():
            raw = self.layers.get(prefix)
            return b"".join(mxfp4_repack(raw[f"{prefix}experts.{e}.{proj}.weight"],
                                         raw[f"{prefix}experts.{e}.{proj}.weight_scale"]) for e in range(n))
        self._add(name, MXFP4, [cols, rows, n], n * rows * cols // 32 * 17, make)


def block_layout(pattern: str) -> list[tuple[str, int, int | None]]:
    """(spec, mixer raw layer, ffn raw layer) for each block, as the checkpoint numbers them."""
    out, pos = [], 0
    for spec in re.findall(r"[M*][-E]?", pattern):
        if len(spec) == 1:
            out.append((spec, pos, None)); pos += 1
        elif spec[1] == "-":
            out.append((spec, pos, pos + 1)); pos += 2
        else:
            out.append((spec, pos, pos)); pos += 2
    return out


def add_mixer(p: Plan, b: str, src: str, spec: str, c: dict):
    D, g, d = c["dim"], c["gdp"], c["dsa"]
    H, R, Dk, Dv = g["n_qk_heads"], g["num_householder"], g["qk_head_dim"], g["v_head_dim"]
    p.vec(f"{b}.attn_norm.weight", src, "attention_norm.weight", D)
    if spec[0] == "M":
        a = src + "attention."
        reo = lambda w: reorder_updates(w, H, R)
        p.dense(f"{b}.gdp.q.weight", src, "attention.wq.weight", H * Dk, D)
        p.dense(f"{b}.gdp.k.weight", src, "attention.wk.weight", R * H * Dk, D, rows_fn=reo)
        p.dense(f"{b}.gdp.v.weight", src, "attention.wv.weight", R * H * Dv, D, rows_fn=reo)
        p.dense(f"{b}.gdp.beta.weight", src, "attention.w_beta.weight", R * H, D, F32, rows_fn=reo)
        p.dense(f"{b}.gdp.decay.weight", src, "attention.w_decay.weight", H, D, F32)
        p.dense(f"{b}.gdp.gate.weight", src, "attention.wo_gate.weight", H * Dv, D)
        p.dense(f"{b}.gdp.o.weight", src, "attention.wo.weight", D, H * Dv)
        conv_rows = H * Dk + R * H * Dk + R * H * Dv
        def conv():
            r = p.layers.get(src)
            parts = [f32(r[a + "q_conv1d.weight"]), reo(f32(r[a + "k_conv1d.weight"])), reo(f32(r[a + "v_conv1d.weight"]))]
            w = np.concatenate(parts)
            assert w.shape == (conv_rows, c["gdp"]["conv_kernel_size"])
            return w.tobytes()
        p._add(f"{b}.gdp.conv.weight", F32, [g["conv_kernel_size"], conv_rows], conv_rows * g["conv_kernel_size"] * 4, conv)
        p.vec(f"{b}.gdp.a_log", src, "attention.decay.A_log", H)
        p.vec(f"{b}.gdp.dt_bias", src, "attention.decay.dt_bias", H)
        p.vec(f"{b}.gdp.o_norm.weight", src, "attention.o_norm.weight", H * Dv)
    else:
        Hq, hd = c["n_heads"], c["head_dim"]
        p.dense(f"{b}.attn.q.weight", src, "attention.wq.weight", Hq * hd, D)
        p.dense(f"{b}.attn.k.weight", src, "attention.wk.weight", c["n_kv_heads"] * hd, D)
        p.dense(f"{b}.attn.v.weight", src, "attention.wv.weight", c["n_kv_heads"] * hd, D)
        p.dense(f"{b}.attn.o.weight", src, "attention.wo.weight", D, Hq * hd)
        i = "attention.indexer."
        p.vec(f"{b}.idx.q_norm.weight", src, i + "q_input_norm.weight", D)
        p.vec(f"{b}.idx.q_norm.bias", src, i + "q_input_norm.bias", D)
        p.dense(f"{b}.idx.q.weight", src, i + "wq_b.weight", d["n_heads"] * d["head_dim"], D)
        p.dense(f"{b}.idx.k.weight", src, i + "wk.weight", d["head_dim"], D)
        p.vec(f"{b}.idx.k_norm.weight", src, i + "k_norm.weight", d["head_dim"])
        p.vec(f"{b}.idx.k_norm.bias", src, i + "k_norm.bias", d["head_dim"])
        p.dense(f"{b}.idx.w.weight", src, i + "weights_proj.weight", d["n_heads"], D, F32)


def add_connection(p: Plan, b: str, src: str, name: str, c: dict):
    n, mf = c["residual"]["wide_residual"]["num_residuals"], c["residual"]["wide_residual"]["retention"]["max_forget"]
    p.vec(f"{b}.{name}.read", src, f"{name}ection.reader.read_logit", n, lambda x: sigmoid(f32(x)))
    p.vec(f"{b}.{name}.write", src, f"{name}ection.writer.write_logit", n, lambda x: 2.0 * sigmoid(f32(x)))
    p.vec(f"{b}.{name}.retain", src, f"{name}ection.writer.discount.retention_logit", n,
          lambda x: (1.0 - mf * sigmoid(-f32(x))).astype(np.float32))


def add_moe(p: Plan, b: str, src: str, c: dict, reader: bool = True):
    D, m = c["dim"], c["moe"]
    E, L, F = m["num_experts"], m["expert_latent_dim"], m["expert_hidden_dim"]
    if reader:   # the MTP layer has one stream and no reader
        p.vec(f"{b}.shortcut.read", src, "shortcut_moe_reader.read_logit",
              c["residual"]["wide_residual"]["num_residuals"], lambda x: sigmoid(f32(x)))
    p.vec(f"{b}.shortcut_norm.weight", src, "shortcut_moe_pre_norm.weight", D)
    p.dense(f"{b}.router.weight", src, "gate.weight", E, D, F32)
    p.vec(f"{b}.router.bias", src, "router_biases", E)
    p.dense(f"{b}.latent.down.weight", src, "routed_expert_down_proj.weight", L, D)
    p.dense(f"{b}.latent.up.weight", src, "routed_expert_up_proj.weight", D, L)
    p.vec(f"{b}.latent.norm.weight", src, "routed_expert_norm.weight", L)
    p.dense(f"{b}.shared.w1.weight", src, "shared_experts.w1.weight", F, D)
    p.dense(f"{b}.shared.w2.weight", src, "shared_experts.w2.weight", D, F)
    p.experts(f"{b}.experts.w1.weight", src, "w1", E, F, L)
    p.experts(f"{b}.experts.w2.weight", src, "w2", E, L, F)


def metadata(c: dict) -> dict:
    g, d, m, wr = c["gdp"], c["dsa"], c["moe"], c["residual"]["wide_residual"]
    a = "nemochonk."
    return {"general.architecture": "nemochonk", "general.name": "Mistral 5 Nano Preview",
            "general.source": REPO,
            a + "embedding_length": c["dim"], a + "block_count": len(block_layout(c["hybrid_layer_pattern"])),
            a + "block_pattern": c["hybrid_layer_pattern"], a + "vocab_size": c["vocab_size"],
            a + "context_length": c["max_position_embeddings"], a + "rms_eps": float(c["norm_eps"]),
            a + "attention.head_count": c["n_heads"], a + "attention.head_count_kv": c["n_kv_heads"],
            a + "attention.head_dim": c["head_dim"], a + "feed_forward_length": c["hidden_dim"],
            a + "squared_relu_clamp": float(c["squared_relu_tanh_clamp_scale"]),
            a + "gdp.head_count": g["n_qk_heads"], a + "gdp.key_dim": g["qk_head_dim"],
            a + "gdp.value_dim": g["v_head_dim"], a + "gdp.conv_kernel": g["conv_kernel_size"],
            a + "gdp.householder": g["num_householder"],
            a + "dsa.top_k": d["topk"], a + "dsa.head_count": d["n_heads"], a + "dsa.head_dim": d["head_dim"],
            a + "dsa.norm_eps": float(d["norm_eps"]),
            a + "moe.expert_count": m["num_experts"], a + "moe.expert_used_count": m["num_experts_per_tok"],
            a + "moe.routed_scale": float(m["routed_scale"]), a + "moe.expert_hidden": m["expert_hidden_dim"],
            a + "moe.latent_dim": m["expert_latent_dim"],
            a + "moe.normalize_weights": m["renorm_strategy"] == "NORMALIZED_SIGMOID",
            a + "moe.bias_on_logits": m["router_bias_space"] == "logit",
            a + "wide.streams": wr["num_residuals"]}


def build(remote: Remote, c: dict) -> Plan:
    p = Plan(Layers(remote))
    for b, (spec, mix, ffn) in enumerate(block_layout(c["hybrid_layer_pattern"])):
        bn = f"blk.{b}"
        add_mixer(p, bn, f"layers.{mix}.", spec, c)
        add_connection(p, bn, f"layers.{mix}.", "attention_conn", c)
        if ffn is None:
            continue
        fs = f"layers.{ffn}."
        p.vec(f"{bn}.ffn_norm.weight", fs, "ffn_norm.weight", c["dim"])
        add_connection(p, bn, fs, "ffn_conn", c)
        if spec[1] == "-":
            p.dense(f"{bn}.ffn.w1.weight", fs, "ffn.ffn.w1.weight", c["hidden_dim"], c["dim"])
            p.dense(f"{bn}.ffn.w2.weight", fs, "ffn.ffn.w2.weight", c["dim"], c["hidden_dim"])
        else:
            add_moe(p, bn, fs, c)
    D, V = c["dim"], c["vocab_size"]
    p.vec("output_norm.weight", "norm.", "weight", D)
    p.vec("output_read", "wide_residual_readout.", "read_logit", c["residual"]["wide_residual"]["num_residuals"],
          lambda x: sigmoid(f32(x)))
    p.dense("output.weight", "output.", "weight", V, D)
    p.dense("token_embd.weight", "tok_embeddings.", "weight", V, D)
    # The MTP layer: concat(norm_e(embedding), norm_h(hidden)) -> linear -> attention + shortcut MoE.
    mtp = "mtp_layers.0."
    add_mixer(p, "mtp", mtp, "*", c)
    p.vec("mtp.ffn_norm.weight", mtp, "ffn_norm.weight", D)
    add_moe(p, "mtp", mtp, c, reader=False)
    p.dense("mtp.linear.weight", "mtp_linear.", "weight", D, 2 * D)
    for n in ("norm", "norm_e", "norm_h"):
        p.vec(f"mtp.{n}.weight", f"mtp_{n}.", "weight", D)
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("build/m5/headers"))
    ap.add_argument("--plan-only", action="store_true")
    a = ap.parse_args()
    remote = Remote(REPO, REVISION, a.cache)
    c = json.loads(remote.text("params.json", a.cache))
    tekken = json.loads(remote.text("tekken.json", a.cache))
    plan = build(remote, c)
    meta = {**metadata(c), **tokenizer_metadata(tekken)}
    total = sum(t[3] for t in plan.tensors)
    print(f"{len(plan.tensors)} tensors, {total / 2**30:.2f} GiB, {len(meta)} metadata keys", flush=True)
    if a.plan_only:
        return
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sha = write_gguf(a.out, meta, plan.tensors)
    print(f"wrote {a.out} sha256 {sha}", flush=True)


if __name__ == "__main__":
    main()
