"""dspark.py — the FP32 reference of DSpark, the draft model of Inkling 2 Mini (mtp.safetensors).

One pass of three layers drafts a block: a row for the last token (the anchor, at position p) and
block_size - 1 copies of a learned mask vector. Every row sees the whole block and the target's
states of the tokens before p, in four places of its forward ("visits": the input of three layer
applications, and the final normed state). Each layer mixes them with its own softmax weights into
its context keys and values. Then a small recurrent head walks the mask rows in order and adds to
each row's logits a bias that depends on the token drafted before it. The embedding and the
unembedding are the target's.

There is no Transformers module to compare with. The equations come from reading the vLLM
(WoosukKwon/vllm d664cd1e) and inkling2-mlx implementations; nothing is copied. Both round some
steps to BF16, this reference does not. Not settled by those sources: how the 24 query heads share
the 8 key/value heads (consecutive groups here). A wrong drafter shows as drafts that the target
almost never accepts (dspark_accept.py).
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reference import rms, rms_w, softcap  # noqa: E402
from st_reader import SafeTensors  # noqa: E402


class Config:
    """The checkpoint's mtp_config."""

    def __init__(self, c: dict):
        if c["markov_head_type"] != "rnn_hidden" or c["q_bias"] or c["o_bias"]:
            raise ValueError("dspark: unsupported drafter")
        self.hidden, self.layers = c["hidden_size"], c["num_hidden_layers"]
        self.heads, self.kv_heads, self.head_dim = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.eps, self.theta = c["rms_norm_eps"], c["rope_theta"]
        self.local, self.window = set(c["local_layer_ids"]), c["sliding_window_size"]
        self.block, self.rank, self.visits = c["block_size"], c["markov_rank"], list(c["target_layer_ids"])


def load(path: Path) -> dict:
    """The tensors of mtp.safetensors (all BF16) as float32."""
    st, out = SafeTensors(path), {}
    for name in st.names():
        if st.info(name)[0] != "BF16":
            raise ValueError(f"dspark: {name} is {st.info(name)[0]}, not BF16")
        out[name] = torch.from_numpy(st.array(name).copy())
    return out


def rope(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    """x [heads, n, d] rotated at positions [n]: value i pairs with value i + d/2."""
    half = x.shape[-1] // 2
    freq = theta ** (-torch.arange(half, dtype=torch.float64) / half)
    angle = pos.double()[:, None] * freq
    cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


class Target:
    """What the drafter uses of the target model: its normed embedding, unembedding and softcap."""

    def __init__(self, embed, unembed: torch.Tensor, cap: float):
        self.embed, self.unembed, self.cap = embed, unembed, cap


class Drafter:
    def __init__(self, weights: dict, cfg: Config, target: Target):
        self.w, self.c, self.target = weights, cfg, target

    def _mix(self, states, row, norm):
        """The four visits [T, 4, H] under row `row` of fuse_weight, then a norm: [T, H]."""
        alpha = torch.softmax(self.w["fuse_weight"][row], -1)
        return rms_w(torch.einsum("v,tvh->th", alpha, states), self.w[norm], self.c.eps)

    def _heads(self, x, matrix, heads):
        return (x @ self.w[matrix].T).view(x.shape[0], heads, self.c.head_dim).transpose(0, 1)

    def context(self, states: torch.Tensor, first: int = 0) -> dict:
        """The context of the target states [T, 4, H] of the tokens first, first + 1, ...: per layer its
        keys (normed and rotated) and values [kv_heads, T, head_dim], and the Markov head's mix."""
        pos, kv = torch.arange(first, first + states.shape[0]), []
        for i in range(self.c.layers):
            a = f"layers.{i}.self_attn."
            x = self._mix(states, i, f"layers.{i}.dflare_norm.weight")
            k = rms_w(self._heads(x, a + "k_proj_ctx.weight", self.c.kv_heads), self.w[a + "k_norm_ctx.weight"], self.c.eps)
            kv.append((rope(k, pos, self.c.theta), self._heads(x, a + "v_proj_ctx.weight", self.c.kv_heads)))
        return {"first": first, "kv": kv, "markov": self._mix(states, -1, "markov_head.dflare_norm.weight")}

    def _attention(self, i, x, pos, ctx_k, ctx_v):
        c, a = self.c, f"layers.{i}.self_attn."
        q = rope(rms_w(self._heads(x, a + "q_proj.weight", c.heads), self.w[a + "q_norm.weight"], c.eps), pos, c.theta)
        k = rope(rms_w(self._heads(x, a + "k_proj.weight", c.kv_heads), self.w[a + "k_norm.weight"], c.eps), pos, c.theta)
        groups = c.heads // c.kv_heads
        keys = torch.cat([ctx_k, k], 1).repeat_interleave(groups, 0)
        values = torch.cat([ctx_v, self._heads(x, a + "v_proj.weight", c.kv_heads)], 1).repeat_interleave(groups, 0)
        p = torch.softmax(q @ keys.transpose(1, 2) / math.sqrt(c.head_dim), -1)      # no mask
        return (p @ values).transpose(0, 1).reshape(x.shape[0], -1) @ self.w[a + "o_proj.weight"].T

    def hidden(self, ctx: dict, p: int, anchor: int) -> torch.Tensor:
        """The normed rows [block, H] of the block that starts with the token `anchor` at position p.
        Only the context of positions below p is read (a local layer: its last `window` positions)."""
        c, w = self.c, self.w
        x = torch.cat([self.target.embed([anchor]), w["mask_embed"].expand(c.block - 1, -1)])
        pos = torch.arange(p, p + c.block)
        for i, (k, v) in enumerate(ctx["kv"]):
            lo, hi = max(ctx["first"], p - c.window) if i in c.local else ctx["first"], p
            span, b = slice(lo - ctx["first"], hi - ctx["first"]), f"layers.{i}."
            x = x + self._attention(i, rms_w(x, w[b + "input_layernorm.weight"], c.eps), pos, k[:, span], v[:, span])
            m = rms_w(x, w[b + "post_attention_layernorm.weight"], c.eps)
            gated = torch.nn.functional.silu(m @ w[b + "mlp.gate_proj.weight"].T) * (m @ w[b + "mlp.up_proj.weight"].T)
            x = x + gated @ w[b + "mlp.down_proj.weight"].T
        return rms_w(x, w["norm.weight"], c.eps)

    def steps(self, ctx: dict, p: int, anchor: int):
        """A generator of the drafts' logits: each next() gives the logits of one draft, and send(token)
        tells the token drafted from them, which the next draft depends on."""
        h, r, w = self.hidden(ctx, p, anchor), self.c.rank, self.w
        W, bias = w["markov_head.rnn_proj.weight"], w["markov_head.rnn_proj.bias"]
        mixed, state, token = ctx["markov"][p - 1 - ctx["first"]], torch.zeros(r), anchor
        for row in h[1:]:
            raw = W @ torch.cat([state, w["markov_head.markov_w1.weight"][token], row, mixed]) + bias
            gate, new, out = raw.split(r)
            gate = torch.sigmoid(gate)
            state = gate * state + (1 - gate) * torch.tanh(new)
            # base + bias = U h + U (A latent + a) = U (h + A latent + a): one product, then the softcap
            shifted = row + w["markov_head.hidden_out.weight"] @ torch.tanh(out) + w["markov_head.hidden_out.bias"]
            token = yield softcap(self.target.unembed @ shifted, self.target.cap)

    def draft(self, ctx: dict, p: int, anchor: int, count: int) -> list[int]:
        """`count` greedy drafts (at most block_size - 1) after the token `anchor` at position p >= 1."""
        steps, out = self.steps(ctx, p, anchor), []
        logits = next(steps)
        while True:
            out.append(int(logits.argmax()))
            if len(out) == count:
                return out
            logits = steps.send(out[-1])


def target_states(trace: list, final: torch.Tensor, visits: list[int]) -> torch.Tensor:
    """[T, visits, H] from reference.forward's trace and final state: visit v < len(trace) is the
    input of layer application v (no pass may start there), visit len(trace) the final state."""
    out = []
    for v in visits:
        if v == len(trace):
            out.append(final)
        elif not 0 < v < len(trace) or trace[v][1] != trace[v - 1][1] and trace[v][1] > 0:
            raise ValueError(f"dspark: visit {v} is not the output of the application before it")
        else:
            out.append(trace[v - 1][2])
    return torch.stack(out, 1)
