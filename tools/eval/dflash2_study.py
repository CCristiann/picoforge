"""dflash2_study.py: how many tokens would a DFlash2 draft get accepted on Qwen4-35B, offline.

  dflash2_study.py prompt TEXT_FILE OUT.json                 chat ids (thinking off) for pf --tokens
  dflash2_study.py features IDS.json OUT.npz                 target taps from the FP32 oracle
  dflash2_study.py simulate IDS.json FEATURES.npz DRAFT_DIR [--tap NAME ...]

The draft (RadixArk/Qwen4-35B-A3B-Dflash2, `DFlash2DraftModel`) is reimplemented here in FP32
from the SGLang reference (models/dflash.py at c19e9c7d): context K/V from the target's hidden
states at layers 19, 23, 27, 31 and 35 (fc + norm, then each layer's K/V projection, K norm and
RoPE); a block [anchor, MASK x 7] through 5 layers with grouped dynamic convolutions inside the
block; the target LM head's top 16 per slot; a greedy walk over the candidate lattice. Which
2048-wide vector of Qwen4's four hyper-connection streams the draft was trained on is not
public (the capture lives in a private SGLang fork), so `features` stores several candidates and
`simulate --tap` tries them: the right one shows in the acceptance.

The simulation walks a greedy sequence produced by the engine: at each step the anchor is the
last emitted token, the draft proposes 7 tokens, the accepted ones are the prefix equal to the
sequence, and the step emits them plus the target's bonus token. Research tool, CPU only.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
GGUF = ROOT / "models/Qwen4-35B-A3B-Q4/Qwen4-35B-A3B-Q4.gguf"
HF_CONFIG = ROOT / "models/Qwen4-35B-A3B-BF16/config.json"
TOKENIZER = ROOT / "models/Qwen4-35B-A3B-BF16/tokenizer-compat/tokenizer.json"
TAP_LAYERS = (19, 23, 27, 31, 35)
BIDIRECTIONAL = False   # config is_causal: true; --bidirectional tries the other reading
# <|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n ... (fixture
# "thinking-off" of tests/fixtures/qwen4/text/chat_qwen4.json)
CHAT_HEAD = [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198]
CHAT_TAIL = [248046, 198, 248045, 74455, 198, 248068, 248069]   # <|im_end|>\n<|im_start|>assistant\n<think></think>


def prompt(text_file, out):
    from tokenizers import Tokenizer
    ids = Tokenizer.from_file(str(TOKENIZER)).encode(Path(text_file).read_text(), add_special_tokens=False).ids
    Path(out).write_text(json.dumps({"prompt": CHAT_HEAD + ids + CHAT_TAIL}))


def features(ids_file, out):
    """Run the oracle on prompt + generated ids and keep the candidate taps."""
    sys.path[:0] = [str(ROOT / "tools/oracle")]
    import qwen4_forward_real as real
    d = json.loads(Path(ids_file).read_text())
    tokens = d["prompt"] + d["generated"]
    last = max(TAP_LAYERS) + 1
    with torch.no_grad():
        trace = real.forward(GGUF, HF_CONFIG, tokens, layers=last + 1)
    keep = {}
    for layer in TAP_LAYERS:
        t, n = trace["layers"][layer], trace["layers"][layer + 1]
        keep[f"next_attn_mixed.{layer}"] = n["attn_mixed"]          # the next layer's attention read
        keep[f"attn_mixed.{layer}"] = t["attn_mixed"]
        keep[f"ffn_mixed.{layer}"] = t["ffn_mixed"]                 # this layer's FFN read
        keep[f"moe.{layer}"] = t["moe"]
        keep[f"stream_mean.{layer}"] = t["output"].mean(dim=1)      # the four streams, averaged
        keep[f"stream_sum.{layer}"] = t["output"].sum(dim=1)
    np.savez(out, tokens=np.asarray(tokens, np.int32), **{k: v.numpy().astype(np.float32) for k, v in keep.items()})
    print(out)


class Draft:
    """The DFlash2 draft in FP32 (SGLang models/dflash.py at c19e9c7d, unfused path)."""

    def __init__(self, folder):
        from safetensors import safe_open
        cfg = json.loads((Path(folder) / "config.json").read_text())
        self.cfg, dc = cfg, cfg["dflash_config"]
        self.block, self.mask = dc["block_size"], dc["mask_token_id"]
        self.taps, self.group, self.top_k = dc["conv_kernel_size"], dc["conv_group_size"], dc["selector_top_k"]
        assert tuple(dc["target_layer_ids"]) == TAP_LAYERS
        self.eps, self.h, self.kv, self.d = cfg["rms_norm_eps"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        self.theta, self.layers = cfg["rope_theta"], cfg["num_hidden_layers"]
        with safe_open(str(Path(folder) / "model.safetensors"), framework="pt") as f:
            self.w = {k: f.get_tensor(k).float() for k in f.keys()}

    def norm(self, x, name):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w[name]

    def rope(self, x, pos):
        """NeoX style over the whole head: x [t, heads, d], pos [t]."""
        half = self.d // 2
        inv = 1.0 / (self.theta ** (torch.arange(0, half, dtype=torch.float64) / half))
        ang = pos.double()[:, None] * inv[None, :]
        cos, sin = ang.cos().float()[:, None, :], ang.sin().float()[:, None, :]
        a, b = x[..., :half], x[..., half:]
        return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)

    def context_kv(self, target_hidden, positions):
        """Per layer (K, V) [t, kv, d] of the context rows from the target taps [t, 5 * 2048]."""
        ctx = self.norm(target_hidden @ self.w["fc.weight"].T, "hidden_norm.weight")
        out = []
        for i in range(self.layers):
            p = f"layers.{i}.self_attn."
            k = (ctx @ self.w[p + "k_proj.weight"].T).view(-1, self.kv, self.d)
            v = (ctx @ self.w[p + "v_proj.weight"].T).view(-1, self.kv, self.d)
            k = self.rope(self.norm(k, p + "k_norm.weight"), positions)
            out.append((k, v))
        return out

    def conv(self, x, coef, side, prefix):
        """Grouped dynamic depthwise conv over the block rows: x [b, H], coef [b, taps, groups]."""
        base = self.w[prefix + "base_kernel"][side]                    # [taps, H]
        groups = x.shape[1] // self.group
        c = base.view(1, self.taps, groups, self.group) + coef.unsqueeze(-1)
        blocks = x.view(x.shape[0], groups, self.group)
        out = c[:, 0] * blocks
        for tap in range(1, self.taps):
            shifted = torch.zeros_like(blocks)
            shifted[tap:] = blocks[:-tap]                              # one block: row j sees j - tap >= 0
            out = out + c[:, tap] * shifted
        return out.reshape(x.shape)

    def coefficients(self, x, prefix):
        groups = x.shape[1] // self.group
        return (x @ self.w[prefix + "kernel_projection.weight"].T).view(x.shape[0], 2, self.taps, groups)

    def attention(self, x, pos, ctx_k, ctx_v, i):
        p = f"layers.{i}.self_attn."
        b = x.shape[0]
        q = self.rope(self.norm((x @ self.w[p + "q_proj.weight"].T).view(b, self.h, self.d), p + "q_norm.weight"), pos)
        k = self.rope(self.norm((x @ self.w[p + "k_proj.weight"].T).view(b, self.kv, self.d), p + "k_norm.weight"), pos)
        v = (x @ self.w[p + "v_proj.weight"].T).view(b, self.kv, self.d)
        keys, values = torch.cat((ctx_k, k)), torch.cat((ctx_v, v))   # context then block
        n_ctx, rep = ctx_k.shape[0], self.h // self.kv
        keys, values = keys.repeat_interleave(rep, dim=1), values.repeat_interleave(rep, dim=1)
        scores = torch.einsum("qhd,khd->hqk", q, keys) / math.sqrt(self.d)
        causal = torch.ones(b, n_ctx + b, dtype=torch.bool)
        if not BIDIRECTIONAL: causal[:, n_ctx:] = torch.tril(torch.ones(b, b, dtype=torch.bool))
        scores = scores.masked_fill(~causal[None], float("-inf"))
        out = torch.einsum("hqk,khd->qhd", scores.softmax(-1), values).reshape(b, self.h * self.d)
        return out @ self.w[p + "o_proj.weight"].T

    def mlp(self, x, i):
        p = f"layers.{i}.mlp."
        g, u = x @ self.w[p + "gate_proj.weight"].T, x @ self.w[p + "up_proj.weight"].T
        return (torch.nn.functional.silu(g) * u) @ self.w[p + "down_proj.weight"].T

    def block_hidden(self, embeds, pos, ctx):
        """Final hidden [block, H] of the block rows."""
        hidden, residual = embeds, None
        for i in range(self.layers):
            p = f"layers.{i}."
            residual = hidden if residual is None else hidden + residual
            h = self.norm(residual, p + "input_layernorm.weight")
            c = self.coefficients(h, p + "attention_conv.")
            h = self.conv(h, c[:, 0], 0, p + "attention_conv.")
            a = self.attention(h, pos, ctx[i][0], ctx[i][1], i)
            residual = self.conv(a, c[:, 1], 1, p + "attention_conv.") + residual
            h = self.norm(residual, p + "post_attention_layernorm.weight")
            c = self.coefficients(h, p + "mlp_conv.")
            hidden = self.conv(self.mlp(self.conv(h, c[:, 0], 0, p + "mlp_conv."), i), c[:, 1], 1, p + "mlp_conv.")
        return self.norm(hidden + residual, "norm.weight")

    def propose(self, hidden, anchor, head):
        """Greedy walk over the top-k lattice: hidden [block - 1, H] of the mask slots."""
        logits = hidden @ head.T                                        # the target LM head
        unary, cand = logits.topk(self.top_k, dim=-1)                   # [slots, k]
        hproj = hidden @ self.w["candidate_selector.hidden_projection.weight"].T      # [slots, r]
        succ = self.w["candidate_selector.successor_codebook"][cand]                  # [slots, k, r]
        pred_ids = torch.cat((torch.full((1, self.top_k), anchor), cand[:-1]))
        pred = self.w["candidate_selector.predecessor_codebook"][pred_ids]           # [slots, k, r]
        scores = unary[:, None, :] + torch.einsum("spr,scr->spc", pred * hproj[:, None, :], succ)
        index = int(scores[0, 0].argmax())
        tokens = [int(cand[0, index])]
        for s in range(1, cand.shape[0]):
            index = int(scores[s, index].argmax())
            tokens.append(int(cand[s, index]))
        return tokens


def target_tables():
    sys.path[:0] = [str(ROOT / "tools/oracle")]
    import qwen4_forward_real as real
    w = real.RealWeights(GGUF, HF_CONFIG)
    return torch.from_numpy(w.matrix("token_embd.weight").astype(np.float32)), torch.from_numpy(w.matrix("output.weight").astype(np.float32))


def simulate(ids_file, features_file, draft_dir, taps):
    d = json.loads(Path(ids_file).read_text())
    seq, start = d["prompt"] + d["generated"], len(d["prompt"])
    f = np.load(features_file)
    assert list(f["tokens"]) == seq, "features were computed on another sequence"
    draft = Draft(draft_dir)
    embed, head = target_tables()
    positions = torch.arange(len(seq))
    report = {}
    for tap in taps:
        target = torch.from_numpy(np.concatenate([f[f"{tap}.{layer}"] for layer in TAP_LAYERS], axis=1))
        ctx = draft.context_kv(target, positions)
        anchor_pos, accepted, steps, at = start, [], 0, [0] * (draft.block - 1)
        while anchor_pos + draft.block < len(seq):
            ids = torch.tensor([seq[anchor_pos]] + [draft.mask] * (draft.block - 1))
            pos = positions[anchor_pos:anchor_pos + draft.block]
            hidden = draft.block_hidden(embed[ids], pos, [(k[:anchor_pos], v[:anchor_pos]) for k, v in ctx])
            proposal = draft.propose(hidden[1:], seq[anchor_pos], head)
            m = 0
            while m < len(proposal) and proposal[m] == seq[anchor_pos + 1 + m]: m += 1
            for j in range(min(m + 1, len(proposal))): at[j] += 1 if j < m else 0
            accepted.append(m); steps += 1
            anchor_pos += m + 1
        tau = (sum(accepted) + steps) / steps
        hist = [accepted.count(i) for i in range(draft.block)]
        report[tap] = dict(steps=steps, tokens_per_verify=round(tau, 3), accepted_histogram=hist)
        print(f"{tap:16s} steps {steps:3d}  tokens per verify {tau:5.2f}  accepted {hist}", flush=True)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompt"); p.add_argument("text"); p.add_argument("out")
    p = sub.add_parser("features"); p.add_argument("ids"); p.add_argument("out")
    p = sub.add_parser("simulate"); p.add_argument("ids"); p.add_argument("features"); p.add_argument("draft")
    p.add_argument("--tap", action="append", default=None)
    p.add_argument("--report", type=Path)
    p.add_argument("--bidirectional", action="store_true")
    a = ap.parse_args()
    global BIDIRECTIONAL
    if getattr(a, "bidirectional", False): BIDIRECTIONAL = True
    if a.cmd == "prompt": prompt(a.text, a.out)
    elif a.cmd == "features": features(a.ids, a.out)
    else:
        taps = a.tap or ["next_attn_mixed", "attn_mixed", "ffn_mixed", "moe", "stream_mean", "stream_sum"]
        with torch.no_grad():
            r = simulate(a.ids, a.features, a.draft, taps)
        if a.report: a.report.write_text(json.dumps(r, indent=1) + "\n")


if __name__ == "__main__":
    main()
