"""reference.py — the FP32 reference of Inkling 2 (inkling2_loop), reading a picoforge GGUF.

The first link of the oracle chain for this model (principle 2). It follows Transformers b62646bb
(models/inkling2_loop/modeling_inkling2_loop.py) operation by operation, in float32, for one
sequence processed whole (no cache: position t attends to 0..t directly, which is what a cached
decoder must reproduce). Weights are read lazily from the GGUF mapping, and routed experts are
decoded one at a time when a token picks them, so the real model runs in a few GB of memory.

  python -I tools/ink2/reference.py MODEL.gguf --tokens 1,2,3 [--out logits.npy]

tests/test_ink2_reference.py checks it against the Transformers modules on the tiny fixture.
"""
from __future__ import annotations

import argparse
import math
import mmap
import re
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quant"))
import fp_formats as ff  # noqa: E402
from gguf_header import read_header  # noqa: E402
from loop_order import schedule  # noqa: E402

A = "inkling2_loop."
# the dense matrices of ink2_model_dense (src/ink2_model.c)
DENSE = re.compile(r"(blk\.\d+\.(attn_(q|k|v|output|gate|rel|sink_proj|k_conv_proj|v_conv_proj)|ffn_gate_inp|loop_\w+_ctrl_(down|forget|gain))|output)\.weight")


class Weights:
    """Tensors of the GGUF as torch tensors (float32, or float64 with dtype=torch.float64: the exact
    weights computed in double precision, the judge when two float32 results disagree), in
    PyTorch's (outer-first) dimension order."""

    def __init__(self, path: Path, dtype=torch.float32, dense8=None):
        """dense8: the 8-bit model that PICOFORGE_INK2_DENSE8 makes of the checkpoint (src/ink2_f8.h):
        "1" rounds the dense matrices the decode packing takes, "all" every one made of whole blocks."""
        self.dtype, self.dense8 = dtype, dense8
        self.meta, self.table = read_header(path)
        self.f = open(path, "rb")
        self.map = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        self.cache = {}

    def has(self, name: str) -> bool:
        return name in self.table

    def _raw(self, name: str, start: int, size: int) -> memoryview:
        _, _, offset = self.table[name]
        return memoryview(self.map)[offset + start:offset + start + size]

    def get(self, name: str) -> torch.Tensor:
        if name in self.cache:
            return self.cache[name]
        gtype, dims, _ = self.table[name]
        n = int(np.prod(dims))
        shape = list(reversed([int(d) for d in dims]))
        if gtype == 30:
            bits = np.frombuffer(self._raw(name, 0, 2 * n), np.uint16)
            if self.rounds(name, dims):
                bits = ff.f8_round(bits)[0]
            bits = bits.astype(np.uint32) << 16
            t = torch.from_numpy(bits.view(np.float32).reshape(shape).copy())
        elif gtype == 0:
            t = torch.from_numpy(np.frombuffer(self._raw(name, 0, 4 * n), np.float32).reshape(shape).copy())
        else:
            raise ValueError(f"{name}: type {gtype} is an expert tensor, use expert()")
        t = t.to(self.dtype)
        if n * 4 <= 64 << 20:                       # keep small tensors; stream the large ones
            self.cache[name] = t
        return t

    def rounds(self, name: str, dims) -> bool:
        """ink2_model.c, rounds(): a dense matrix (ink2_model_dense) of whole blocks of 32; with "1"
        only those the packing takes (cols a multiple of 256, at least 64K weights)."""
        if not self.dense8 or len(dims) != 2 or not DENSE.fullmatch(name) or int(dims[0]) % 32:
            return False
        return self.dense8 == "all" or (int(dims[0]) % 256 == 0 and int(dims[0]) * int(dims[1]) >= 1 << 16)

    def rows(self, name: str, ids) -> torch.Tensor:
        """Selected rows of a 2-D BF16 tensor (the embedding), without widening the whole table."""
        gtype, dims, _ = self.table[name]
        width = int(dims[0])
        out = np.empty((len(ids), width), np.float32)
        for i, r in enumerate(ids):
            bits = np.frombuffer(self._raw(name, 2 * width * int(r), 2 * width), np.uint16).astype(np.uint32) << 16
            out[i] = bits.view(np.float32)
        return torch.from_numpy(out).to(self.dtype)

    def expert(self, name: str, e: int) -> torch.Tensor:
        """One expert of a [E, rows, cols] NVFP4 or MXFP8 tensor, as float32 [rows, cols]."""
        gtype, dims, _ = self.table[name + ".weight"]
        cols, rows = int(dims[0]), int(dims[1])
        n = rows * cols
        if gtype == ff.GGML_NVFP4:
            per = n // 64 * 36
            v = ff.ggml_nvfp4_decode(self._raw(name + ".weight", e * per, per), n)
            v = v * self.get(name + ".scale")[e].item()
        elif gtype == ff.PF_MXFP8:
            per = n // 32 * 33
            v = ff.mxfp8_blocks_decode(self._raw(name + ".weight", e * per, per), n)
        else:
            raise ValueError(f"{name}: unexpected expert type {gtype}")
        return torch.from_numpy(np.ascontiguousarray(v, np.float32).reshape(rows, cols)).to(self.dtype)


class Config:
    def __init__(self, meta: dict):
        g = lambda k: meta[A + k]  # noqa: E731
        self.layers, self.hidden = int(g("block_count")), int(g("embedding_length"))
        self.heads, self.kv_heads, self.head_dim = int(g("attention.head_count")), int(g("attention.head_count_kv")), int(g("attention.key_length"))
        self.heads_swa, self.kv_heads_swa = int(g("attention.head_count_swa")), int(g("attention.head_count_kv_swa"))
        self.head_dim_swa = int(g("attention.key_length_swa"))
        self.window, self.rel_dim, self.rel_extent = int(g("attention.sliding_window")), int(g("attention.relative_dim")), int(g("attention.relative_extent"))
        self.qk_clip, self.rel_clip = float(g("attention.qk_clip")), float(g("attention.relative_clip"))
        self.log_floor, self.log_alpha = int(g("attention.log_scale_floor")), float(g("attention.log_scale_alpha"))
        self.eps, self.taps, self.block = float(g("attention.layer_norm_rms_epsilon")), int(g("shortconv.kernel")), int(g("attn_res.block_size"))
        self.experts, self.top_k, self.ffn = int(g("expert_count")), int(g("expert_used_count")), int(g("expert_feed_forward_length"))
        self.route_scale = float(g("expert_weights_scale"))
        self.gate_softcap, self.up_softcap = float(g("ffn.gate_softcap")), float(g("ffn.up_softcap"))
        self.logit_softcap = float(g("final_logit_softcapping"))
        self.full = set(int(x) for x in g("attention.full_layers"))
        self.loop = (int(g("loop.start")), int(g("loop.end")), int(g("loop.count")))


# ---------------------------------------------------------------- small operations (float32)

def rms(x, eps=1e-6):
    """Unweighted RMS norm (Inkling2LoopUnweightedRMSNorm, eps 1e-6 as in Transformers)."""
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


def rms_w(x, w, eps):
    return rms(x, eps) * w


def l2_clip(x, threshold):
    """Scale each head vector down to `threshold` when longer (Inkling2LoopL2Clip)."""
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return x * (threshold / (norm + 1e-6)).clamp(max=1.0)


def log_scale(x, pos, cfg):
    """tau = 1 + alpha * log(max((pos + 1) / floor, 1)), per position, on [T, heads, d]."""
    tau = 1.0 + cfg.log_alpha * torch.log(((pos + 1).float() / cfg.log_floor).clamp(min=1.0))
    return x * tau[:, None, None]


def softcap(x, cap):
    return torch.tanh(x / cap) * cap


def depth_attention(queries, states, eps=1e-6):
    """Attention over depth (block attention residuals, message retrieval): queries [Q, H] read the
    RMS-normalized states [T, S, H] (keys and values are the same normalized vectors)."""
    s = rms(states, eps)
    scores = torch.einsum("qh,tsh->tqs", queries, s) / math.sqrt(states.shape[-1])
    return torch.einsum("tqs,tsh->tqh", torch.softmax(scores, dim=-1), s)


def short_conv(x, w, taps):
    """Depthwise causal conv with residual (Inkling2LoopShortConvolution): x [T, C], w [C, taps],
    the LAST tap weighting the current token (F.conv1d with left padding)."""
    padded = torch.cat([x.new_zeros(taps - 1, x.shape[1]), x], 0)
    out = sum(padded[j:j + x.shape[0]] * w[:, j] for j in range(taps))
    return (out + x) / math.sqrt(taps + 1)


def dynamic_conv(x, dyn_in, static_w, proj_w, kv_heads, taps):
    """Inkling2LoopDynamicShortConvolution: taps = static [taps, C] (tap 0 = current token) plus
    per-token taps projected from dyn_in, shared by the channels of each kv head."""
    t, c = x.shape
    dyn = (dyn_in @ proj_w.T).view(t, kv_heads, 1, taps)
    weights = static_w.T.reshape(kv_heads, c // kv_heads, taps) + dyn          # [T, kvh, hd, taps]
    padded = torch.cat([x.new_zeros(taps - 1, c), x], 0)
    lagged = torch.stack([padded[taps - 1 - lag:taps - 1 - lag + t] for lag in range(taps)], -1)
    out = (lagged.view(t, kv_heads, c // kv_heads, taps) * weights).sum(-1).reshape(t, c)
    return (out + x) / math.sqrt(2 * taps + 1)


def message_gate(h, m, w, pre, rank_eps):
    """(1 - tanh(F z)) * h + tanh(G z) * m with z = D [rms(h); rms(m)] (Inkling2LoopMessageGate)."""
    z = torch.cat([rms(h, rank_eps), rms(m, rank_eps)], -1) @ w.get(pre + "_down.weight").T
    forget = torch.tanh(z @ w.get(pre + "_forget.weight").T)
    gain = torch.tanh(z @ w.get(pre + "_gain.weight").T)
    return (1 - forget) * h + gain * m


# ---------------------------------------------------------------- attention and experts

def attention(w, cfg, i, hidden, k_in, v_in, pos):
    b = f"blk.{i}."
    full = i in cfg.full
    heads, kvh, hd = (cfg.heads, cfg.kv_heads, cfg.head_dim) if full else (cfg.heads_swa, cfg.kv_heads_swa, cfg.head_dim_swa)
    t = hidden.shape[0]
    q = (hidden @ w.get(b + "attn_q.weight").T).view(t, heads, hd) * w.get(b + "attn_q_clip.weight")
    q = l2_clip(q, cfg.qk_clip)
    if full:
        q = log_scale(q, pos, cfg)
    k, v = k_in @ w.get(b + "attn_k.weight").T, v_in @ w.get(b + "attn_v.weight").T
    if full:
        k = dynamic_conv(k, k_in, w.get(b + "attn_k_conv_static.weight"), w.get(b + "attn_k_conv_proj.weight"), kvh, cfg.taps)
        v = dynamic_conv(v, v_in, w.get(b + "attn_v_conv_static.weight"), w.get(b + "attn_v_conv_proj.weight"), kvh, cfg.taps)
    else:
        k = short_conv(k, w.get(b + "attn_k_conv.weight"), cfg.taps)
        v = short_conv(v, w.get(b + "attn_v_conv.weight"), cfg.taps)
    k = l2_clip(k.view(t, kvh, hd), cfg.qk_clip)
    v = rms(v.view(t, kvh, hd), cfg.eps)
    # relative position bias from per-token relative states and a bank of distance profiles
    rel = (hidden @ w.get(b + "attn_rel.weight").T).view(t, heads, cfg.rel_dim) * w.get(b + "attn_rel_clip.weight")
    rel = l2_clip(rel, cfg.rel_clip)
    if full:
        rel = log_scale(rel, pos, cfg)
    extent = cfg.rel_extent if full else cfg.window
    profiles = rel @ w.get(b + "attn_rel_bias.weight")                         # [T, heads, extent]
    dist = pos[:, None] - pos[None, :]                                         # query - key
    inside = (dist >= 0) & (dist < extent)
    bias = torch.gather(profiles.permute(1, 0, 2), 2, dist.clamp(0, extent - 1).expand(heads, t, t))
    bias = torch.where(inside, bias, torch.zeros(()))
    allowed = dist >= 0 if full else (dist >= 0) & (dist < cfg.window)
    groups = heads // kvh
    kx, vx = k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1)
    scores = torch.einsum("thd,shd->hts", q, kx) / math.sqrt(hd) + bias
    scores = scores.masked_fill(~allowed, float("-inf"))
    sinks = (hidden @ w.get(b + "attn_sink_proj.weight").T).T[:, :, None]       # [heads, T, 1]
    probs = torch.softmax(torch.cat([scores, sinks], -1), -1)[..., :-1]       # the sink has value zero
    out = torch.einsum("hts,shd->thd", probs, vx).reshape(t, heads * hd)
    gate = torch.sigmoid(hidden @ w.get(b + "attn_gate.weight").T)
    return (out * gate) @ w.get(b + "attn_output.weight").T


def moe(w, cfg, i, x):
    b = f"blk.{i}."
    scores = torch.sigmoid(x @ w.get(b + "ffn_gate_inp.weight").T)
    chosen = torch.topk(scores + w.get(b + "exp_probs_b.bias"), cfg.top_k, dim=-1).indices
    weights = scores.gather(1, chosen)
    weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * cfg.route_scale
    out = torch.zeros_like(x)
    for e in torch.unique(chosen).tolist():
        tok, slot = torch.where(chosen == e)
        gu = x[tok] @ w.expert(b + "ffn_gate_up_exps", e).T
        g, u = gu[:, :cfg.ffn], gu[:, cfg.ffn:]
        act = softcap(g, cfg.gate_softcap) * torch.sigmoid(g) * softcap(u, cfg.up_softcap)
        out.index_add_(0, tok, (act @ w.expert(b + "ffn_down_exps", e).T) * weights[tok, slot, None])
    return out


# ---------------------------------------------------------------- decoder layer and model

def layer(w, cfg, i, h, blocks, pos, messages=None):
    """One decoder-layer application. blocks: [T, S, H] attention-residual sources (S may be 0)."""
    b = f"blk.{i}."
    full, boundary = i in cfg.full, i % cfg.block == 0
    stacked = lambda states, cur: torch.cat([states, cur[:, None]], 1)  # noqa: E731
    if i == 0:
        q_in = k_in = v_in = h
    elif full:
        q_in, k_in, v_in = depth_attention(w.get(b + "attn_res_query.weight"), stacked(blocks, h)).unbind(1)
    else:
        q_in = k_in = v_in = depth_attention(w.get(b + "attn_res_query.weight").view(1, -1), stacked(blocks, h))[:, 0]
    if messages is not None:
        q_in = message_gate(q_in, messages[:, 0], w, b + "loop_q_ctrl", cfg.eps)
        k_in = message_gate(k_in, messages[:, 1], w, b + "loop_k_ctrl", cfg.eps)
        v_in = message_gate(v_in, messages[:, 2], w, b + "loop_v_ctrl", cfg.eps)
    if full:
        q_in = rms_w(q_in, w.get(b + "attn_q_inp_norm.weight"), cfg.eps)
        k_in = rms_w(k_in, w.get(b + "attn_k_inp_norm.weight"), cfg.eps)
        v_in = rms_w(v_in, w.get(b + "attn_v_inp_norm.weight"), cfg.eps)
    else:
        norm = w.get(b + "attn_norm.weight")
        q_in, k_in, v_in = rms_w(q_in, norm, cfg.eps), rms_w(k_in, norm, cfg.eps), rms_w(v_in, norm, cfg.eps)
    a = short_conv(attention(w, cfg, i, q_in, k_in, v_in, pos), w.get(b + "attn_post_conv.weight"), cfg.taps)
    if boundary:                     # the block's input becomes a residual source; the sum restarts
        blocks, residual = stacked(blocks, h), a
    else:
        residual = h + a
    m_in = depth_attention(w.get(b + "ffn_res_query.weight").view(1, -1), stacked(blocks, residual))[:, 0]
    if messages is not None:
        m_in = message_gate(m_in, messages[:, 3], w, b + "loop_ffn_ctrl", cfg.eps)
    m = moe(w, cfg, i, rms_w(m_in, w.get(b + "ffn_norm.weight"), cfg.eps))
    return residual + short_conv(m, w.get(b + "ffn_post_conv.weight"), cfg.taps)


def forward(w: Weights, ids, trace=None, final=None) -> torch.Tensor:
    """Logits [T, unpadded vocab] for every position of the token sequence `ids`. Lists, when given:
    trace gets (layer, pass, output) of every application, final the state that is unembedded."""
    cfg = Config(w.meta)
    pos = torch.arange(len(ids))
    h = rms_w(w.rows("token_embd.weight", ids), w.get("token_embd_norm.weight"), cfg.eps)
    blocks = h.new_zeros(len(ids), 0, cfg.hidden)
    start, end, passes = cfg.loop
    pre_loop = None
    for step in schedule(cfg.layers, start, end, passes):
        if step.first_of_pass:       # restart from the pre-loop state, read the previous pass
            n_pre = pre_loop[1].shape[1]
            previous_blocks, previous_h = blocks[:, n_pre + 1:], h
            h, blocks = pre_loop
        if step.layer == start and step.pass_ == 0:
            pre_loop = (h, blocks)
        messages = None
        if step.pass_ > 0:
            queries = w.get("loop_msg_query.weight")[step.layer - start]       # [4, H]: q, k, v, mlp
            messages = depth_attention(queries, torch.cat([previous_blocks, previous_h[:, None]], 1))
        new_h = layer(w, cfg, step.layer, h, blocks, pos, messages)
        if step.layer % cfg.block == 0:
            blocks = torch.cat([blocks, h[:, None]], 1)
        h = new_h
        if trace is not None:
            trace.append((step.layer, step.pass_, h.clone()))
    h = depth_attention(w.get("output_res_query.weight").view(1, -1), torch.cat([blocks, h[:, None]], 1))[:, 0]
    h = rms_w(h, w.get("output_norm.weight"), cfg.eps)
    if final is not None:
        final.append(h)
    return softcap(h @ w.get("output.weight").T, cfg.logit_softcap)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf", type=Path)
    ap.add_argument("--tokens", required=True, help="comma-separated token ids")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    ids = [int(x) for x in a.tokens.split(",")]
    logits = forward(Weights(a.gguf), ids)
    if a.out:
        np.save(a.out, logits.numpy())
    print("argmax per position:", logits.argmax(-1).tolist())


if __name__ == "__main__":
    main()
