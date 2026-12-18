"""Independent FP32 reference for Mistral 5 Nano (GGUF arch "nemochonk"), NumPy only.

Reads picoforge's GGUF (tools/m5/convert.py), dequantizes each tensor when it is used and runs the
whole prompt through one block at a time, so its memory stays near one block. It follows the
mlx-lm model of PR #2203 (mlx_lm/models/nemochonk/layers.py, commit 2c56535) operation by operation,
in FP32 with FP64 reductions where a norm or a softmax sums many terms. Speed is not a goal.

    tools/venv/bin/python tools/oracle/m5_reference.py GGUF --tokens 1,1784,... --dump DIR
"""
from __future__ import annotations

import argparse
import json
import re
import struct
from pathlib import Path

import numpy as np

E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
BLOCK = {0: (1, 4), 8: (32, 34), 39: (32, 17)}


class Gguf:
    def __init__(self, path: Path):
        self.f = open(path, "rb")
        raw = np.memmap(path, np.uint8, "r")
        self.raw, pos = raw, 0

        def take(fmt):
            nonlocal pos
            v = struct.unpack_from("<" + fmt, raw, pos); pos += struct.calcsize("<" + fmt)
            return v[0] if len(v) == 1 else v

        def string():
            nonlocal pos
            n = take("Q"); s = bytes(raw[pos:pos + n]).decode(); pos += n
            return s

        def value(t):
            scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
            if t == 8:
                return string()
            if t == 9:
                et, n = take("I"), take("Q")
                return [value(et) for _ in range(n)]
            return take(scalar[t])

        assert bytes(raw[:4]) == b"GGUF"
        pos = 4
        _, n_t, n_kv = take("I"), take("Q"), take("Q")
        self.meta = {}
        for _ in range(n_kv):
            k = string(); self.meta[k] = value(take("I"))
        self.tensors = {}
        for _ in range(n_t):
            name = string(); rank = take("I"); dims = [take("Q") for _ in range(rank)]
            t, off = take("I"), take("Q")
            self.tensors[name] = (t, dims, off)
        self.base = (pos + 31) // 32 * 32

    def bytes(self, name: str, start: int = 0, count: int | None = None) -> np.ndarray:
        t, dims, off = self.tensors[name]
        blk, size = BLOCK[t]
        total = int(np.prod(dims)) // blk * size
        count = total - start if count is None else count
        a = self.base + off + start
        return np.asarray(self.raw[a:a + count])

    def get(self, name: str) -> np.ndarray:
        """The whole tensor in FP32, shape outermost-first."""
        t, dims, _ = self.tensors[name]
        return decode(t, self.bytes(name), dims[0]).reshape(list(reversed(dims)))

    def expert(self, name: str, e: int) -> np.ndarray:
        t, dims, _ = self.tensors[name]
        cols, rows = dims[0], dims[1]
        per = rows * cols // 32 * 17
        return decode(t, self.bytes(name, e * per, per), cols).reshape(rows, cols)


def decode(t: int, b: np.ndarray, cols: int) -> np.ndarray:
    if t == 0:
        return b.view(np.float32).copy()
    if t == 8:
        blk = b.view([("d", "<f2"), ("q", "i1", 32)])
        return (blk["q"].astype(np.float32) * blk["d"].astype(np.float32)[:, None]).reshape(-1)
    if t == 39:
        blk = b.reshape(-1, 17)
        v = np.concatenate([E2M1[blk[:, 1:] & 15], E2M1[blk[:, 1:] >> 4]], axis=1)
        return (v * np.ldexp(np.float32(1), blk[:, 0].astype(np.int32) - 127)[:, None]).reshape(-1)
    raise ValueError(f"type {t}")


def rms(x: np.ndarray, w: np.ndarray | None, eps: float) -> np.ndarray:
    ms = np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True)
    y = (x / np.sqrt(ms + eps)).astype(np.float32)
    return y * w if w is not None else y


def layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    x64 = x.astype(np.float64)
    mu = x64.mean(-1, keepdims=True)
    var = ((x64 - mu) ** 2).mean(-1, keepdims=True)
    return ((x64 - mu) / np.sqrt(var + eps)).astype(np.float32) * w + b


def silu(x):
    return x / (1.0 + np.exp(-x))


def softplus(x):
    return np.logaddexp(0.0, x)


def sq_relu(x, limit):
    if limit > 0:
        x = limit * np.tanh(x / limit)
    return np.square(np.maximum(x, 0.0))


class Model:
    def __init__(self, path: Path):
        self.g = g = Gguf(path)
        m, a = g.meta, "nemochonk."
        self.D, self.eps = m[a + "embedding_length"], m[a + "rms_eps"]
        self.specs = re.findall(r"[M*][-E]?", m[a + "block_pattern"])
        self.Hq, self.Hkv, self.hd = m[a + "attention.head_count"], m[a + "attention.head_count_kv"], m[a + "attention.head_dim"]
        self.H, self.Dk, self.Dv = m[a + "gdp.head_count"], m[a + "gdp.key_dim"], m[a + "gdp.value_dim"]
        self.R, self.K = m[a + "gdp.householder"], m[a + "gdp.conv_kernel"]
        self.topk, self.ih, self.id, self.ieps = m[a + "dsa.top_k"], m[a + "dsa.head_count"], m[a + "dsa.head_dim"], m[a + "dsa.norm_eps"]
        self.E, self.used, self.scale = m[a + "moe.expert_count"], m[a + "moe.expert_used_count"], m[a + "moe.routed_scale"]
        self.norm_w, self.bias_logits = m[a + "moe.normalize_weights"], m[a + "moe.bias_on_logits"]
        self.clamp, self.S = m[a + "squared_relu_clamp"], m[a + "wide.streams"]

    def w(self, name):
        return self.g.get(name)

    def read(self, streams, prefix, norm):
        r = self.w(prefix + ".read")
        return rms(np.einsum("tsd,s->td", streams, r), self.w(norm), self.eps)

    def write(self, streams, prefix, update):
        return streams * self.w(prefix + ".retain")[None, :, None] + update[:, None, :] * self.w(prefix + ".write")[None, :, None]

    def gdp(self, b, x):
        T, H, Dk, Dv, R, K = x.shape[0], self.H, self.Dk, self.Dv, self.R, self.K
        p = f"blk.{b}.gdp."
        qkv = np.concatenate([x @ self.w(p + "q.weight").T, x @ self.w(p + "k.weight").T, x @ self.w(p + "v.weight").T], 1)
        conv = self.w(p + "conv.weight")                      # [channels, K]
        pad = np.concatenate([np.zeros((K - 1, qkv.shape[1]), np.float32), qkv])
        mixed = silu(sum(pad[j:j + T] * conv[:, j] for j in range(K)))
        dq, dk = H * Dk, R * H * Dk
        q = mixed[:, :dq].reshape(T, H, Dk)
        k = mixed[:, dq:dq + dk].reshape(T, R, H, Dk)
        v = mixed[:, dq + dk:].reshape(T, R, H, Dv)
        q = q / np.sqrt(np.sum(q.astype(np.float64) ** 2, -1, keepdims=True) + 1e-6).astype(np.float32) * Dk ** -0.5
        k = k / np.sqrt(np.sum(k.astype(np.float64) ** 2, -1, keepdims=True) + 1e-6).astype(np.float32)
        a = x @ self.w(p + "decay.weight").T + self.w(p + "dt_bias")
        g = np.exp(-np.exp(self.w(p + "a_log")) * softplus(a))        # [T, H]
        beta = (1.0 / (1.0 + np.exp(-(x @ self.w(p + "beta.weight").T)))).reshape(T, R, H)
        S = np.zeros((H, Dv, Dk), np.float32)
        y = np.empty((T, H, Dv), np.float32)
        for t in range(T):
            S *= g[t][:, None, None]
            for r in range(R):
                kv = np.einsum("hvk,hk->hv", S, k[t, r])
                S += np.einsum("hv,hk->hvk", (v[t, r] - kv) * beta[t, r][:, None], k[t, r])
            y[t] = np.einsum("hvk,hk->hv", S, q[t])
        gate = x @ self.w(p + "gate.weight").T
        y = (y.reshape(T, H * Dv) * silu(gate)).reshape(T, H, Dv)
        y = rms(y, None, self.eps).reshape(T, H * Dv) * self.w(p + "o_norm.weight")
        return y @ self.w(p + "o.weight").T

    def attention(self, b, x):
        T, Hq, hd = x.shape[0], self.Hq, self.hd
        p = f"blk.{b}." if b != "mtp" else "mtp."
        q = (x @ self.w(p + "attn.q.weight").T).reshape(T, Hq, hd)
        k = x @ self.w(p + "attn.k.weight").T                 # one KV head, no position encoding
        v = x @ self.w(p + "attn.v.weight").T
        s = np.einsum("thd,sd->hts", q.astype(np.float64), k.astype(np.float64)) * hd ** -0.5
        allowed = np.tril(np.ones((T, T), bool))
        if T > self.topk:
            allowed &= self.indexer_mask(p, x)
        s = np.where(allowed[None], s, -np.inf)
        s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
        out = np.einsum("hts,sd->thd", s, v.astype(np.float64)).astype(np.float32).reshape(T, Hq * hd)
        return out @ self.w(p + "attn.o.weight").T

    def indexer_mask(self, p, x):
        T = x.shape[0]
        k = layer_norm(x @ self.w(p + "idx.k.weight").T, self.w(p + "idx.k_norm.weight"), self.w(p + "idx.k_norm.bias"), self.ieps)
        qn = layer_norm(x, self.w(p + "idx.q_norm.weight"), self.w(p + "idx.q_norm.bias"), self.ieps)
        q = (qn @ self.w(p + "idx.q.weight").T).reshape(T, self.ih, self.id)
        wts = (x @ self.w(p + "idx.w.weight").T) * (self.id * self.ih) ** -0.5
        scores = np.einsum("thd,sd->ths", q.astype(np.float64), k.astype(np.float64))
        scores = np.einsum("ths,th->ts", np.maximum(scores, 0), wts)
        scores = np.where(np.tril(np.ones((T, T), bool)), scores, -np.inf)
        keep = np.zeros((T, T), bool)
        top = np.argpartition(scores, -self.topk, axis=-1)[:, -self.topk:]
        np.put_along_axis(keep, top, True, axis=-1)
        return keep

    def ffn(self, b, x):
        p = f"blk.{b}.ffn."
        return sq_relu(x @ self.w(p + "w1.weight").T, self.clamp) @ self.w(p + "w2.weight").T

    def moe(self, p, x_shared, x_short):
        shared = sq_relu(x_shared @ self.w(p + "shared.w1.weight").T, self.clamp) @ self.w(p + "shared.w2.weight").T
        logits = x_short @ self.w(p + "router.weight").T
        probs = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
        sel = (logits if self.bias_logits else probs) + self.w(p + "router.bias")
        top = np.argsort(-sel, axis=-1, kind="stable")[:, :self.used]
        wts = np.take_along_axis(probs, top, -1)
        if self.norm_w:
            wts = wts / (wts.sum(-1, keepdims=True) + 1e-20)
        wts = (wts * self.scale).astype(np.float32)
        lat = x_short @ self.w(p + "latent.down.weight").T     # [T, L]
        acc = np.zeros_like(lat)
        for e in np.unique(top):
            rows, slot = np.nonzero(top == e)
            h = sq_relu(lat[rows] @ self.g.expert(p + "experts.w1.weight", e).T, self.clamp)
            acc[rows] += (h @ self.g.expert(p + "experts.w2.weight", e).T) * wts[rows, slot][:, None]
        routed = rms(acc, self.w(p + "latent.norm.weight"), self.eps) @ self.w(p + "latent.up.weight").T
        return shared + routed, top

    def block(self, b, streams):
        spec, p = self.specs[b], f"blk.{b}"
        cur = self.read(streams, p + ".attention_conn", p + ".attn_norm.weight")
        short = self.read(streams, p + ".shortcut", p + ".shortcut_norm.weight") if "E" in spec else None
        out = self.gdp(b, cur) if spec[0] == "M" else self.attention(b, cur)
        streams = self.write(streams, p + ".attention_conn", out)
        top = None
        if len(spec) > 1:
            x = self.read(streams, p + ".ffn_conn", p + ".ffn_norm.weight")
            y, top = self.moe(p + ".", x, short) if "E" in spec else (self.ffn(b, x), None)
            streams = self.write(streams, p + ".ffn_conn", y)
        return streams, top

    def forward(self, tokens, dump: Path | None = None, last: int = 0):
        t, dims, _ = self.g.tensors["token_embd.weight"]
        per = dims[0] // 32 * 34
        h = np.stack([decode(t, self.g.bytes("token_embd.weight", i * per, per), dims[0]) for i in tokens])
        streams = np.repeat(h[:, None, :], self.S, axis=1)
        routes = {}
        for b in range(len(self.specs)):
            streams, top = self.block(b, streams)
            if top is not None:
                routes[b] = top
            if dump:
                np.save(dump / f"block{b:02d}.npy", streams)
            print(f"block {b} {self.specs[b]} |streams| {np.abs(streams).max():.4g}", flush=True)
        hidden = rms(np.einsum("tsd,s->td", streams, self.w("output_read")), self.w("output_norm.weight"), self.eps)
        rows = hidden[-last:] if last else hidden
        head = self.g.get("output.weight")
        return hidden, rows @ head.T, routes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf", type=Path)
    ap.add_argument("--tokens", required=True, help="comma-separated ids, or a .npy row")
    ap.add_argument("--dump", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--last", type=int, default=0, help="logits of the last N positions only")
    a = ap.parse_args()
    tokens = (np.load(a.tokens).reshape(-1) if a.tokens.endswith(".npy") else
              np.array([int(x) for x in a.tokens.split(",")]))
    a.out.mkdir(parents=True, exist_ok=True)
    if a.dump:
        a.dump.mkdir(parents=True, exist_ok=True)
    m = Model(a.gguf)
    hidden, logits, routes = m.forward(tokens.tolist(), a.dump, a.last)
    np.save(a.out / "hidden.npy", hidden)
    np.save(a.out / "logits.npy", logits)
    np.save(a.out / "tokens.npy", tokens)
    json.dump({str(b): r.tolist() for b, r in routes.items()}, open(a.out / "routes.json", "w"))
    print("top-5 of the last position:", np.argsort(-logits[-1])[:5].tolist(), flush=True)


if __name__ == "__main__":
    main()
