"""tools/ink2/dspark.py (the FP32 reference of the DSpark drafter) on small random weights, offline.
No official module exists to compare with, so these check what its definition implies."""
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/ink2"))

import torch  # noqa: E402

import dspark  # noqa: E402
import dspark_accept  # noqa: E402
import make_tiny  # noqa: E402
import reference  # noqa: E402
from reference import rms_w, softcap  # noqa: E402

H, HEADS, KV, HD, FFN, RANK, VOCAB, BLOCK, WINDOW = 48, 6, 2, 8, 96, 16, 50, 8, 5
MTP = {"hidden_size": H, "num_hidden_layers": 3, "num_attention_heads": HEADS, "num_key_value_heads": KV, "head_dim": HD,
       "rms_norm_eps": 1e-6, "rope_theta": 1e4, "local_layer_ids": [0, 2], "sliding_window_size": WINDOW, "block_size": BLOCK,
       "markov_rank": RANK, "markov_head_type": "rnn_hidden", "q_bias": False, "o_bias": False, "target_layer_ids": [1, 2, 4, 6]}


def drafter(**changes):
    g = torch.Generator().manual_seed(3)
    r = lambda *shape: torch.randn(*shape, generator=g) * 0.5  # noqa: E731
    w = {"fuse_weight": r(4, 4), "mask_embed": r(H), "norm.weight": r(H) + 1, "markov_head.dflare_norm.weight": r(H) + 1,
         "markov_head.markov_w1.weight": r(VOCAB, RANK), "markov_head.rnn_proj.weight": r(3 * RANK, 2 * RANK + 2 * H),
         "markov_head.rnn_proj.bias": r(3 * RANK), "markov_head.hidden_out.weight": r(H, RANK), "markov_head.hidden_out.bias": r(H)}
    for i in range(3):
        b, a = f"layers.{i}.", f"layers.{i}.self_attn."
        w |= {b + n + ".weight": r(H) + 1 for n in ("dflare_norm", "input_layernorm", "post_attention_layernorm")}
        w |= {a + n + ".weight": r(HD) + 1 for n in ("q_norm", "k_norm", "k_norm_ctx")}
        w |= {a + n + ".weight": r(KV * HD, H) for n in ("k_proj", "v_proj", "k_proj_ctx", "v_proj_ctx")}
        w |= {a + "q_proj.weight": r(HEADS * HD, H), a + "o_proj.weight": r(H, HEADS * HD), b + "mlp.gate_proj.weight": r(FFN, H),
              b + "mlp.up_proj.weight": r(FFN, H), b + "mlp.down_proj.weight": r(H, FFN)}
    table = r(VOCAB, H)
    target = dspark.Target(lambda ids: table[torch.tensor(ids)], r(VOCAB, H), 30.0)
    return dspark.Drafter(w, dspark.Config(MTP | changes), target)


class DSparkTests(unittest.TestCase):
    def setUp(self):
        torch.set_grad_enabled(False)
        self.states = torch.randn(20, 4, H, generator=torch.Generator().manual_seed(5))

    def close(self, a, b, tol=1e-5):
        self.assertLess((a - b).abs().max().item(), tol * max(1.0, b.abs().max().item()))

    def test_only_the_tokens_before_the_anchor(self):
        d = drafter()
        whole, later = d.context(self.states), self.states.clone()
        later[12:] += 1.0
        for p in (1, 3, 12):
            self.close(d.hidden(d.context(self.states[:p]), p, 7), d.hidden(whole, p, 7))
            self.assertEqual(d.draft(d.context(self.states[:p]), p, 7, 7), d.draft(whole, p, 7, 7))
        self.assertTrue(torch.equal(d.hidden(d.context(later), 12, 7), d.hidden(whole, 12, 7)))
        earlier = self.states.clone()
        earlier[11] += 1.0                       # the last context token does matter
        self.assertGreater((d.hidden(d.context(earlier), 12, 7) - d.hidden(whole, 12, 7)).abs().max().item(), 1e-3)

    def test_local_layers_see_their_window(self):
        for layers, changes in (([0, 1, 2], False), ([0, 2], True)):
            d, old = drafter(local_layer_ids=layers), self.states.clone()
            old[:12 - WINDOW] += 1.0              # outside the window of the block at 12
            diff = (d.hidden(d.context(old), 12, 7) - d.hidden(d.context(self.states), 12, 7)).abs().max().item()
            self.assertEqual(diff > 1e-3, changes, f"local layers {layers}: {diff}")
            old = self.states.clone()
            old[12 - WINDOW] += 1.0               # the oldest one inside it
            self.assertGreater((d.hidden(d.context(old), 12, 7) - d.hidden(d.context(self.states), 12, 7)).abs().max().item(), 1e-4)

    def test_only_relative_positions_matter(self):
        d = drafter()
        self.close(d.hidden(d.context(self.states, first=1000), 1012, 7), d.hidden(d.context(self.states), 12, 7), 1e-4)

    def test_rope_turns_each_pair_by_its_angle(self):
        x = torch.randn(2, 5, HD, generator=torch.Generator().manual_seed(1))
        pos = torch.arange(3, 8)
        y = dspark.rope(x, pos, 100.0)
        for i in range(HD // 2):
            turn = torch.polar(torch.ones(5), pos * 100.0 ** (-2 * i / HD))
            z = torch.complex(x[..., i], x[..., i + HD // 2]) * turn
            self.close(torch.stack([y[..., i], y[..., i + HD // 2]]), torch.stack([z.real, z.imag]))

    def test_attention_one_query_at_a_time(self):
        """Layer 1 (global) against its definition, query by query, head by head."""
        d = drafter()
        x, (ck, cv) = torch.randn(BLOCK, H, generator=torch.Generator().manual_seed(9)), d.context(self.states)["kv"][1]
        pos, a = torch.arange(20, 20 + BLOCK), "layers.1.self_attn."
        got = d._attention(1, x, pos, ck, cv)
        split = lambda n, heads: (x @ d.w[a + n + ".weight"].T).view(BLOCK, heads, HD)  # noqa: E731
        norm = lambda v, n: rms_w(v, d.w[a + n + ".weight"], 1e-6)  # noqa: E731
        turned = lambda v, t: dspark.rope(v[None, None], pos[t:t + 1], MTP["rope_theta"])[0, 0]  # noqa: E731
        q, k, v = norm(split("q_proj", HEADS), "q_norm"), norm(split("k_proj", KV), "k_norm"), split("v_proj", KV)
        for t in range(BLOCK):
            out = []
            for h in range(HEADS):
                g, query = h // (HEADS // KV), turned(q[t, h], t)
                keys = list(ck[g]) + [turned(k[s, g], s) for s in range(BLOCK)]
                values = list(cv[g]) + [v[s, g] for s in range(BLOCK)]
                p = torch.softmax(torch.stack([query @ key for key in keys]) / math.sqrt(HD), 0)
                out.append(sum(pi * vi for pi, vi in zip(p, values)))
            self.close(got[t], d.w[a + "o_proj.weight"] @ torch.cat(out), 1e-4)

    def test_markov_head_step_by_step(self):
        d = drafter()
        ctx, w = d.context(self.states), d.w
        h, drafts = d.hidden(ctx, 12, 7), d.draft(ctx, 12, 7, 7)
        fold, shift = d.target.unembed @ w["markov_head.hidden_out.weight"], d.target.unembed @ w["markov_head.hidden_out.bias"]
        state, steps, logits = torch.zeros(RANK), d.steps(ctx, 12, 7), None
        for i, token in enumerate([7] + drafts[:-1]):
            logits = next(steps) if i == 0 else steps.send(token)
            raw = w["markov_head.rnn_proj.weight"] @ torch.cat([state, w["markov_head.markov_w1.weight"][token], h[i + 1], ctx["markov"][11]])
            g, c, o = (raw + w["markov_head.rnn_proj.bias"]).split(RANK)
            state = torch.sigmoid(g) * state + (1 - torch.sigmoid(g)) * torch.tanh(c)
            self.close(logits, softcap(d.target.unembed @ h[i + 1] + fold @ torch.tanh(o) + shift, 30.0))
            self.assertEqual(int(logits.argmax()), drafts[i])

    def test_visits(self):
        trace = [(0, 0, torch.full((2, 3), 0.0)), (1, 0, torch.full((2, 3), 1.0)), (1, 1, torch.full((2, 3), 2.0)), (2, 0, torch.full((2, 3), 3.0))]
        got = dspark.target_states(trace, torch.full((2, 3), 9.0), [1, 3, 4])
        self.assertEqual(got[0, :, 0].tolist(), [0.0, 2.0, 9.0])
        for bad in (0, 2, 5):                    # no application before it; a pass starts there; past the end
            with self.assertRaises(ValueError):
                dspark.target_states(trace, torch.zeros(2, 3), [bad])

    def test_accepted_and_rounds(self):
        d = drafter()
        ctx, ids = d.context(self.states), [1] * 12 + [7]
        drafts = d.draft(ctx, 12, 7, 7)
        wrong = (drafts[3] + 1) % VOCAB
        for tail, want in ((drafts, 7), (drafts[:3] + [wrong] + drafts[4:], 3), ([(drafts[0] + 1) % VOCAB], 0), (drafts[:2], 2)):
            n, probs = dspark_accept.accepted(d, ctx, ids + tail, 12, 7)
            self.assertEqual((n, len(probs)), (want, min(want + 1, 7, len(tail))))
        # tokens 1..6 after token 0: a round emits its accepted drafts and one token of the target
        self.assertEqual(dspark_accept.rounds({0: 2, 1: 0, 2: 0, 3: 0, 4: 5, 5: 0}, 0, 6, 7), 3)
        self.assertEqual(dspark_accept.rounds({p: 0 for p in range(6)}, 0, 6, 7), 6)
        self.assertEqual(dspark_accept.rounds({p: 7 for p in range(6)}, 0, 6, 1), 3)


TINY, TINY_DSPARK = ROOT / "build/ink2/tiny.gguf", ROOT / "build/ink2/tiny.dspark"
METALLIB, RUN = ROOT / "build/ink2/ink2.metallib", ROOT / "build/ink2_dspark_asan"


def run_metal(binary, model, drafter_gguf, ids, count, pairs, env=None):
    """The Metal drafter: for each (block, p, skip) of `pairs`, its drafts and their probabilities."""
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "ids").write_text(" ".join(map(str, ids)))
        r = subprocess.run([str(x) for x in (binary, model, drafter_gguf, f"{d}/ids", f"{d}/out", METALLIB, count)]
                           + [f"{b}:{p}:{skip}" for b, p, skip in pairs], capture_output=True, text=True, env=os.environ | (env or {}))
        if r.returncode:
            raise AssertionError(r.stderr[-2000:])
        raw = np.fromfile(f"{d}/out", np.int32).reshape(len(pairs), 2, count)
    return raw[:, 0], raw[:, 1].view(np.float32)


@unittest.skipUnless(all(x.exists() for x in (TINY, TINY_DSPARK, METALLIB, RUN)), "fixture, metallib or driver missing")
class MetalDrafterTests(unittest.TestCase):
    def test_matches_the_reference(self):
        """Drafts and their probabilities, at several positions (the window of the local layers is 8)
        and with the context built in prefill blocks, one token at a time, and from groups with
        rejected tokens, whose states must not stay in it, or without the first tokens. The states of
        up to 64 tokens wait and go in together. Chunks of 8 and 16 wrap the local rings (80 positions)."""
        torch.set_grad_enabled(False)
        torch.manual_seed(4)
        ids, count = torch.randint(0, 250, (200,)).tolist(), 7
        w = reference.Weights(TINY)
        cfg = reference.Config(w.meta)
        target = dspark.Target(lambda t: rms_w(w.rows("token_embd.weight", t), w.get("token_embd_norm.weight"), cfg.eps),
                               w.get("output.weight"), cfg.logit_softcap)
        d = dspark.Drafter(dspark.load(ROOT / "build/ink2/tiny/mtp.safetensors"), dspark.Config(make_tiny.MTP), target)
        trace, final = [], []
        reference.forward(w, ids, trace=trace, final=final)
        states = dspark.target_states(trace, final[0], d.c.visits)
        want = {}
        for p, skip in ((1, 0), (5, 0), (8, 0), (9, 0), (23, 0), (60, 0), (88, 0), (130, 0), (190, 0), (23, 20), (60, 35), (88, 87), (150, 3)):
            steps, out = d.steps(d.context(states[skip:], first=skip), p, ids[p]), []
            logits = next(steps)
            for k in range(count):
                top = torch.topk(logits, 2).values
                out.append((int(logits.argmax()), float(torch.softmax(logits, -1).max()), float(top[0] - top[1])))
                if k + 1 < count:
                    logits = steps.send(out[-1][0])
            want[p, skip] = out
        for chunk in (None, "8", "16"):
            pairs = [(b, p, skip) for p, skip in want for b in (200, 7, 0, -1, -2)]
            drafts, probs = run_metal(RUN, TINY, TINY_DSPARK, ids, count, pairs, {"PICOFORGE_INK2_CHUNK": chunk} if chunk else None)
            for i, (b, p, skip) in enumerate(pairs):
                for k, (token, prob, margin) in enumerate(want[p, skip]):
                    where = f"chunk {chunk}, blocks of {b}, position {p}, first {skip}, draft {k}"
                    self.assertLess(abs(probs[i][k] - prob) / prob, 2e-3, where)      # U A is half
                    if drafts[i][k] != token:
                        self.assertLess(margin, 1e-3, where)                          # a tie in the reference
                        break                                                         # the next ones depend on it


if __name__ == "__main__":
    unittest.main()
