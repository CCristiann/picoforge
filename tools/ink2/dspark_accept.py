"""dspark_accept.py — how many DSpark drafts the target would accept, before any Metal code.

  python -I tools/ink2/dspark_accept.py MODEL_DIR MODEL.gguf TRANSCRIPTS.json OUT.json

TRANSCRIPTS.json is a list of {"name", "prompt": N, "ids": [...]}: token ids that the model
generated after the first N. Each transcript goes once through the FP32 reference, which gives the
target's states. At every generated token the drafter proposes up to 7 tokens greedily, and the
drafts equal to the transcript up to the first difference are the accepted ones: for a greedy
transcript, as plain greedy decoding; for a sampled one, as a verifier that samples the target and
keeps a draft equal to its sample (qwen4_sample.h). Then whole generations are replayed with K = 1
to 7 drafts per round. The model reasons before it answers, and the two are very different texts:
answer_at is where the answer starts among the generated tokens (null: it never does). Real weights: run it under tools/qwen4_gpu_lock.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402

import dspark  # noqa: E402
import reference  # noqa: E402


def accepted(drafter, ctx, ids, p, limit):
    """Drafts equal to ids[p + 1:] for the block at position p, and each compared draft's probability."""
    steps, probs = drafter.steps(ctx, p, ids[p]), []
    logits = next(steps)
    for n in range(min(limit, len(ids) - 1 - p)):
        token = int(logits.argmax())
        probs.append(float(torch.softmax(logits, -1)[token]))
        if token != ids[p + 1 + n]:
            return n, probs
        if n + 1 < limit:
            logits = steps.send(token)
    return len(probs), probs


def rounds(accept, first, last, k):
    """Verify rounds to generate tokens first + 1 .. last, the token at `first` given: a round emits
    its accepted drafts (at most k) and one token of the target."""
    p, n = first, 0
    while p < last:
        p += min(accept[p], k) + 1
        n += 1
    return n


def measure(w, drafter, t, text_id):
    ids, first, trace, final = t["ids"], t["prompt"], [], []
    began = time.time()
    logits = reference.forward(w, ids, trace=trace, final=final)
    states = dspark.target_states(trace, final[0], drafter.c.visits)
    agree = float((logits[first - 1:-1].argmax(-1) == torch.tensor(ids[first:])).float().mean())
    del trace, logits
    ref_s = time.time() - began
    ctx, limit, last = drafter.context(states), drafter.c.block - 1, len(ids) - 1
    accept, probs = {}, {}
    for p in range(first, last):
        accept[p], probs[p] = accepted(drafter, ctx, ids, p, limit)
    whole = [p for p in accept if p + limit <= last]           # positions where all the drafts can be compared
    generated = ids[first:]
    out = {"name": t["name"], "prompt": first, "generated": len(generated), "reference_top1": agree,
           "answer_at": generated.index(text_id) if text_id in generated else None,
           "reference_s": round(ref_s, 1), "total_s": round(time.time() - began, 1),
           "accept_at_least": [sum(accept[p] >= j for p in whole) / max(1, len(whole)) for j in range(1, limit + 1)],
           "mean_accepted": sum(accept[p] for p in whole) / max(1, len(whole)),
           "tokens_per_round": {k: (last - first) / rounds(accept, first, last, k) for k in range(1, limit + 1)},
           "accepted": list(accept.values()), "probs": list(probs.values())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("gguf", type=Path)
    ap.add_argument("transcripts", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    w = reference.Weights(a.gguf)
    cfg = reference.Config(w.meta)
    embed = lambda ids: reference.rms_w(w.rows("token_embd.weight", ids), w.get("token_embd_norm.weight"), cfg.eps)  # noqa: E731
    target = dspark.Target(embed, w.get("output.weight"), cfg.logit_softcap)
    mtp = dspark.Config(json.loads((a.model_dir / "config.json").read_text())["mtp_config"])
    drafter = dspark.Drafter(dspark.load(a.model_dir / "mtp.safetensors"), mtp, target)
    added = json.loads((a.model_dir / "tokenizer.json").read_text())["added_tokens"]
    text_id = next(t["id"] for t in added if t["content"] == "<|content_text|>")
    results = []
    for t in json.loads(a.transcripts.read_text()):
        r = measure(w, drafter, t, text_id)
        results.append(r)
        a.out.write_text(json.dumps(results))
        print(f"{r['name']}: {r['generated']} tokens, reference agrees {100 * r['reference_top1']:.1f}%, accepted per block "
              f"{r['mean_accepted']:.2f}, at least j: {[round(x, 2) for x in r['accept_at_least']]}, tokens per round: "
              f"{ {k: round(v, 2) for k, v in r['tokens_per_round'].items()} }  ({r['reference_s']} s + {r['total_s'] - r['reference_s']:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
