"""golden.py — reference logits of Inkling 2 Mini on a few fixed prompts, for the C and Metal paths.

Each prompt is tokenized by the pinned Transformers tokenizer (chat prompts through the model's own
chat template), run through tools/ink2/reference.py on the converted GGUF, and saved as
OUT/<name>.npz with: ids, argmax at every position, the full logits of the last `keep` positions,
and the hidden state of the last position after every layer application (48 rows), which is what
locates a divergence later. Real weights: run it under tools/qwen4_gpu_lock.py.

  python -I tools/ink2/golden.py MODEL_DIR MODEL.gguf OUT_DIR [--only NAME] [--fp64]

--fp64 computes the reference in double precision and writes <name>_fp64.npz. Past the 1024
window the float32 reference itself drifts (2026-11-26: on `long` its logits are 0.163 from the
float64 ones, while the Metal path is 5e-6 relative from them at the last layer), so long prompts
are gated against the float64 golden.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "build/ink2/hf"), str(Path(__file__).resolve().parent)]
import torch  # noqa: E402

import reference  # noqa: E402

LONG_SOURCE = ROOT / "src/qwen4_bpe.c"          # a fixed file of the repository, > 1024 tokens


def prompts(tok) -> dict:
    chat = tok.apply_chat_template([{"role": "user", "content": "Write a haiku about the sea."}],
                                   tokenize=False, add_generation_prompt=True, reasoning_effort="low")
    code = "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    if n < 2:\n        return n\n"
    long_text = LONG_SOURCE.read_text()
    return {
        "france": tok.encode("The capital of France is", add_special_tokens=False),
        "chat": tok.encode(chat, add_special_tokens=False),
        "code": tok.encode(code, add_special_tokens=False),
        # past the sliding window and the relative extent (1024): cut at 1100 tokens
        "long": tok.encode(long_text, add_special_tokens=False)[:1100],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("gguf", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--only")
    ap.add_argument("--keep", type=int, default=16)
    ap.add_argument("--fp64", action="store_true")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    torch.set_grad_enabled(False)
    a.out.mkdir(parents=True, exist_ok=True)
    weights = reference.Weights(a.gguf, dtype=torch.float64 if a.fp64 else torch.float32)
    header_sha = hashlib.sha256(open(a.gguf, "rb").read(1 << 20)).hexdigest()
    for name, ids in prompts(tok).items():
        if a.only and name != a.only:
            continue
        t0 = time.time()
        trace = []
        logits = reference.forward(weights, ids, trace=trace).numpy()
        steps = np.array([(layer, p) for layer, p, _ in trace], dtype=np.int32)
        hidden = np.stack([h[-1].numpy() for _, _, h in trace])
        np.savez(a.out / f"{name}{'_fp64' if a.fp64 else ''}.npz", ids=np.array(ids, np.int32), argmax=logits.argmax(-1).astype(np.int32),
                 logits_last=logits[-a.keep:], positions_last=np.arange(len(ids))[-a.keep:],
                 steps=steps, hidden_last=hidden, gguf_head_sha256=np.array(header_sha))
        print(f"{name}: {len(ids)} tokens, next {tok.decode([int(logits[-1].argmax())])!r}, {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
