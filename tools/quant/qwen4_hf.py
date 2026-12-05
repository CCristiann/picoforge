"""qwen4_hf.py — the official Qwen4 checkpoint (safetensors, BF16) as the tensors of a qwen4exp GGUF.

`Source` reads tensors from the shards through model.safetensors.index.json. `tensors(source, cfg)`
yields (gguf name, thunk): the thunk returns the FP32 values in PyTorch axis order (a GGUF stores
the axes reversed). The layout is the one llama.cpp's conversion/qwen4exp.py writes, read at
ggml-org/llama.cpp master on 2026-12-04, without its merged tensors (attn_qkv_gate,
hc_*_down_inject, ssm_beta_alpha stay separate, as the engine reads them):

  - RMS-norm gains are stored zero-centred: +1 (not the GDN norm).
  - ssm_a = -exp(A_log).
  - GDN value heads go from grouped by key head to tiled (value head j pairs with key head
    j % key_heads): rows of the V part of qkv, of the gate, of alpha/beta, of a/dt, the V
    channels of the conv, the columns of the output projection.
  - gate_up_proj splits into gate and up; index_qk_proj into the indexer's q and k rows.
  - The MTP layer is block `num_hidden_layers`; eh_proj = [fc_embedding | fc_hidden].
"""

import json
import struct
from pathlib import Path

import numpy as np


class Source:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.where = json.loads((self.root / "model.safetensors.index.json").read_text())["weight_map"]
        self._headers = {}

    def _header(self, shard: str):
        if shard not in self._headers:
            with open(self.root / shard, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                self._headers[shard] = (json.loads(f.read(n)), 8 + n)
        return self._headers[shard]

    def available(self, name: str) -> bool:
        return (self.root / self.where[name]).exists()

    def raw(self, name: str) -> np.ndarray:
        """The tensor as stored: a read-only memmap of uint16 (BF16) or int64."""
        header, base = self._header(self.where[name])
        info = header[name]
        dtype = {"BF16": "<u2", "I64": "<i8"}[info["dtype"]]
        start, end = info["data_offsets"]
        if end - start != int(np.prod(info["shape"], dtype=np.int64)) * np.dtype(dtype).itemsize:
            raise ValueError(f"{name}: byte count does not match its shape")
        return np.memmap(self.root / self.where[name], dtype, "r", base + start, tuple(info["shape"]))

    def f32(self, name: str) -> np.ndarray:
        return bf16_to_f32(self.raw(name))


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray((u16.astype("<u4") << 16).view("<f4"))


def tile_v(x: np.ndarray, axis: int, key_heads: int, per_key: int, head_dim: int) -> np.ndarray:
    """Value heads along `axis`: [k0v0 k0v1 .. k1v0 ..] -> [k0v0 k1v0 .. k0v1 k1v1 ..]."""
    shape = x.shape
    x = x.reshape(*shape[:axis], key_heads, per_key, head_dim, *shape[axis + 1:])
    return np.ascontiguousarray(np.swapaxes(x, axis, axis + 1)).reshape(shape)


def _gdn(src, cfg, p, blk):
    kh, vh = cfg["linear_num_key_heads"], cfg["linear_num_value_heads"]
    kd, vd = cfg["linear_key_head_dim"], cfg["linear_value_head_dim"]
    qk, per = 2 * kh * kd, vh // kh
    heads = lambda x: tile_v(x.reshape(-1, 1), 0, kh, per, 1).reshape(-1)   # one value per value head

    def v_rows(name):          # the first qk rows (q, k) stay, the V rows are tiled
        x = src.f32(name)
        return np.concatenate([x[:qk], tile_v(x[qk:], 0, kh, per, vd)])

    yield blk + "attn_qkv.weight", lambda: v_rows(p + "in_proj_qkv.weight")
    yield blk + "attn_gate.weight", lambda: tile_v(src.f32(p + "in_proj_z.weight"), 0, kh, per, vd)
    yield blk + "ssm_out.weight", lambda: tile_v(src.f32(p + "out_proj.weight"), 1, kh, per, vd)
    yield blk + "ssm_alpha.weight", lambda: tile_v(src.f32(p + "in_proj_a.weight"), 0, kh, per, 1)
    yield blk + "ssm_beta.weight", lambda: tile_v(src.f32(p + "in_proj_b.weight"), 0, kh, per, 1)
    yield blk + "ssm_a", lambda: heads(-np.exp(src.f32(p + "A_log")))
    yield blk + "ssm_dt.bias", lambda: heads(src.f32(p + "dt_bias"))
    yield blk + "ssm_norm.weight", lambda: src.f32(p + "norm.weight")
    yield blk + "ssm_conv1d.weight", lambda: v_rows(p + "conv1d.weight").squeeze(1)


def _attention(src, cfg, p, blk):
    n_q = cfg["indexer_n_heads"] * cfg["indexer_head_dim"]
    for hf, name in (("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"), ("o_proj", "attn_output")):
        yield blk + name + ".weight", lambda hf=hf: src.f32(p + hf + ".weight")
    for hf, name in (("q_norm", "attn_q_norm"), ("k_norm", "attn_k_norm"),
                     ("indexer.q_layernorm", "indexer.q_norm"), ("indexer.k_layernorm", "indexer.k_norm")):
        yield blk + name + ".weight", lambda hf=hf: src.f32(p + hf + ".weight") + 1
    yield blk + "indexer.q_proj.weight", lambda: src.f32(p + "indexer.index_qk_proj.weight")[:n_q]
    yield blk + "indexer.k_proj.weight", lambda: src.f32(p + "indexer.index_qk_proj.weight")[n_q:]


def _hc(src, p, out):
    yield out + "_norm.weight", lambda: src.f32(p + "hc_norm.weight") + 1
    yield out + "_down.weight", lambda: src.f32(p + "input_mix_weight_down.weight")
    yield out + "_up.weight", lambda: src.f32(p + "input_mix_weight_up.weight")


def _block(src, cfg, p, blk, linear, ple):
    for hf, name in (("attn_hyper_connection.", "hc_attn"), ("mlp_hyper_connection.", "hc_ffn")):
        yield from _hc(src, p + hf, blk + name)
        yield blk + name + "_inject.weight", lambda hf=hf: src.f32(p + hf + "block_inject_weight.weight")
    ff = cfg["moe_intermediate_size"]
    yield blk + "ffn_gate_inp.weight", lambda: src.f32(p + "mlp.gate.weight")
    yield blk + "ffn_gate_inp_shexp.weight", lambda: src.f32(p + "mlp.shared_expert_gate.weight").reshape(-1)
    for part in ("gate", "up", "down"):
        yield blk + f"ffn_{part}_shexp.weight", lambda part=part: src.f32(p + f"mlp.shared_expert.{part}_proj.weight")
    # routed experts: raw BF16 views [experts, rows, columns], converted one expert at a time by the caller
    yield blk + "ffn_gate_exps.weight", lambda: src.raw(p + "mlp.experts.gate_up_proj")[:, :ff]
    yield blk + "ffn_up_exps.weight", lambda: src.raw(p + "mlp.experts.gate_up_proj")[:, ff:]
    yield blk + "ffn_down_exps.weight", lambda: src.raw(p + "mlp.experts.down_proj")
    if linear:
        yield from _gdn(src, cfg, p + "linear_attn.", blk)
    else:
        yield from _attention(src, cfg, p + "self_attn.", blk)
    if ple:
        yield blk + "ple_key.weight", lambda: src.f32(p + "ple.key_proj.weight")
        yield blk + "ple_value.weight", lambda: src.f32(p + "ple.value_proj.weight")
        for part in ("key", "query", "conv"):
            yield blk + f"ple_norm_{part}.weight", lambda part=part: src.f32(p + f"ple.norm_{part}.weight") + 1
        yield blk + "ple_conv1d.weight", lambda: src.f32(p + "ple.conv1d.weight").squeeze(1)


def tensors(src: Source, cfg: dict):
    """(gguf name, thunk) for every text tensor but the n-gram table (see ple_shards)."""
    n, lm = cfg["num_hidden_layers"], "model.language_model."
    yield "token_embd.weight", lambda: src.f32(lm + "embed_tokens.weight")
    yield "output.weight", lambda: src.f32("lm_head.weight")
    yield from _hc(src, lm + "hyper_connection_mixer.", "output_hc")
    ple_layers = {i - 1 for i in cfg.get("ple_layer_ids") or []}      # 1-based in the HF config
    for i, kind in enumerate(cfg["layer_types"]):
        yield from _block(src, cfg, f"{lm}layers.{i}.", f"blk.{i}.", kind == "linear_attention", i in ple_layers)
    if cfg.get("mtp_num_hidden_layers"):
        blk = f"blk.{n}."
        yield from _block(src, cfg, "mtp.layers.0.", blk, False, False)
        yield blk + "nextn.eh_proj.weight", lambda: np.concatenate(
            [src.f32("mtp.fc_embedding.weight"), src.f32("mtp.fc_hidden.weight")], axis=1)
        yield blk + "nextn.enorm.weight", lambda: src.f32("mtp.pre_fc_norm_embedding.weight") + 1
        yield blk + "nextn.hnorm.weight", lambda: src.f32("mtp.pre_fc_norm_hidden.weight") + 1
        yield from _hc(src, "mtp.hyper_connection_mixer.", blk + "nextn.hc_head")


def ple_shards(cfg: dict) -> list:
    """The n-gram table's shards in row order, and the names of its three int64 hash constants."""
    base = f"model.language_model.layers.{cfg['ple_layer_ids'][0] - 1}.ple.ple_embedding."
    return [f"{base}ngram_embedding.shard_{i}.weight" for i in range(cfg["split_ngram_parts"])], {
        "layer_multipliers": base + "layer_multipliers", "head_offsets": base + "ngram_heads_offsets",
        "head_vocab_sizes": base + "ngram_heads_vocab_sizes"}


def text_config(root: Path) -> dict:
    cfg = json.loads((Path(root) / "config.json").read_text())
    return cfg.get("text_config", cfg)
