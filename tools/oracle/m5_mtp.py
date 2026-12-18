"""FP32 reference of Mistral 5 Nano's MTP layer (the draft head of speculative decoding).

The layer predicts the token after next. At position i it reads the trunk's final hidden h_i (after
output_norm) and the embedding of the next token t_{i+1}:
    x = linear(concat(rms(embed(t_{i+1})) * norm_e, rms(h_i) * norm_h))
    x += attention(rms(x) * attn_norm)          its own keys/values: index i holds pair (h_i, t_{i+1})
    x += moe(rms(x) * ffn_norm, shortcut = rms(x before the attention) * shortcut_norm)
    logits = output(rms(x) * norm)
(the order of antirez/ds4 PR #1421 at aca9133, written by Mistral). The checkpoint trains it to depth
3: a second draft feeds the layer's own output back in place of h. This script measures both on a
sequence the trunk reference already ran (m5_reference.py --out DIR saves hidden, logits, tokens):
acc1 = the draft equals the trunk's greedy next-next token; acc2 = the second draft, given the first
was right, for the fed-back hidden taken before or after the final norm.

    tools/venv/bin/python tools/oracle/m5_mtp.py GGUF --run build/m5/oracle64 --out DIR
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from m5_reference import Model, decode, rms


def embed(m: Model, tokens) -> np.ndarray:
    t, dims, _ = m.g.tensors["token_embd.weight"]
    per = dims[0] // 32 * 34
    return np.stack([decode(t, m.g.bytes("token_embd.weight", int(i) * per, per), dims[0]) for i in tokens])


def pair_input(m: Model, h: np.ndarray, nxt) -> np.ndarray:
    e = rms(embed(m, nxt), m.w("mtp.norm_e.weight"), m.eps)
    return np.concatenate([e, rms(h, m.w("mtp.norm_h.weight"), m.eps)], 1) @ m.w("mtp.linear.weight").T


def attend(m: Model, q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """One query row [Hq*hd] over keys/values [n, hd] (all allowed)."""
    q = q.reshape(m.Hq, m.hd).astype(np.float64)
    s = q @ k.astype(np.float64).T * m.hd ** -0.5
    s = np.exp(s - s.max(-1, keepdims=True))
    s /= s.sum(-1, keepdims=True)
    return (s @ v.astype(np.float64)).astype(np.float32).reshape(-1)


def layer(m: Model, x: np.ndarray, k_past: np.ndarray | None = None, v_past: np.ndarray | None = None):
    """The layer on rows x [T, D], causal among them after k_past/v_past. Returns x out, keys, values."""
    short = rms(x, m.w("mtp.shortcut_norm.weight"), m.eps)
    cur = rms(x, m.w("mtp.attn_norm.weight"), m.eps)
    q = cur @ m.w("mtp.attn.q.weight").T
    k = cur @ m.w("mtp.attn.k.weight").T
    v = cur @ m.w("mtp.attn.v.weight").T
    K = k if k_past is None else np.concatenate([k_past, k])
    V = v if v_past is None else np.concatenate([v_past, v])
    base = 0 if k_past is None else len(k_past)
    o = np.stack([attend(m, q[t], K[:base + t + 1], V[:base + t + 1]) for t in range(len(x))])
    x = x + o @ m.w("mtp.attn.o.weight").T
    y, top = m.moe("mtp.", rms(x, m.w("mtp.ffn_norm.weight"), m.eps), short)
    return x + y, k, v, top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf", type=Path)
    ap.add_argument("--run", type=Path, required=True, help="an m5_reference.py --out directory")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    m = Model(a.gguf)
    hidden, logits, tokens = (np.load(a.run / n) for n in ("hidden.npy", "logits.npy", "tokens.npy"))
    assert len(logits) == len(tokens), "the trunk run must keep every position's logits (--last 0)"
    T = len(tokens)
    greedy = logits.argmax(-1)                       # greedy[i] = the trunk's pick for t_{i+1}
    head = m.g.get("output.weight")
    norm = m.w("mtp.norm.weight")
    # depth 1, teacher-forced: pair i = (h_i, t_{i+1}) predicts t_{i+2}
    x1, k1, v1, _ = layer(m, pair_input(m, hidden[:-1], tokens[1:]))
    l1 = rms(x1, norm, m.eps) @ head.T
    d1 = l1.argmax(-1)
    n = T - 2
    hit1 = d1[:n] == greedy[1:T - 1]
    res = {"positions": int(n), "acc1": float(hit1.mean())}
    # depth 2 at each cycle start p: the second row is (feed(x1_p), d1_p) at index p+1, after the trunk
    # pairs 0..p; it predicts t_{p+3}
    for feed in ("pre_norm", "post_norm"):
        hits = []
        for p in range(n - 1):
            if not hit1[p]:
                continue
            h2 = x1[p:p + 1] if feed == "pre_norm" else rms(x1[p:p + 1], norm, m.eps)
            x2, _, _, _ = layer(m, pair_input(m, h2, d1[p:p + 1]), k1[:p + 1], v1[:p + 1])
            d2 = int((rms(x2, norm, m.eps) @ head.T).argmax(-1)[0])
            hits.append(d2 == int(greedy[p + 2]))
        res[f"acc2_{feed}"] = float(np.mean(hits)) if hits else None
        res[f"acc2_{feed}_n"] = len(hits)
    # a draft head over the first V' rows of the vocabulary only (cheaper): agreement with the full head
    for vp in (16384, 32768, 65536, 131072):
        res[f"acc1_prefix{vp}"] = float((l1[:n, :vp].argmax(-1) == greedy[1:T - 1]).mean())
    a.out.mkdir(parents=True, exist_ok=True)
    np.save(a.out / "mtp_logits.npy", l1)
    json.dump(res, open(a.out / "mtp.json", "w"), indent=1)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
