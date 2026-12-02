"""formats.py: which 8-bit format loses least on the real dense weights? (CPU, a few seconds)

Relative squared error, sum (w - w')^2 / sum w^2, of rounding the weights block by block (32 weights).
Besides i8 and mxfp8 (see quality8.py), a family whose values are still exact BF16 numbers, so that
the whole engine can run the rounded model as it runs the original, and an 8-bit kernel is then a
lossless packing of it:

  fMoO   a block stores its largest exponent `top`; a weight is 1 sign bit, O bits of exponent
         distance d and M mantissa bits (1 + O + M = 8): (1 + m / 2^M) 2^(top - d), and at the largest
         d a subnormal m / 2^M 2^(top - d + 1). f7o0 is a signed 7-bit integer with a power-of-two step.
"""
import sys
from pathlib import Path
import numpy as np, torch
R = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R / "tools/ink2"), str(Path(__file__).resolve().parent)]
import reference
from quality8_formats import i8, mxfp8, fmo

w = reference.Weights(R / "models/Inkling-2-Mini/Inkling-2-Mini.gguf")
names = ["blk.0.attn_q.weight", "blk.5.attn_v.weight", "blk.11.attn_output.weight", "blk.17.attn_k.weight",
         "blk.23.ffn_gate_inp.weight", "blk.11.attn_gate.weight"]
kinds = [("i8", i8), ("mxfp8", mxfp8)] + [(f"f{m}o{7 - m}", (lambda t, m=m: fmo(t, m))) for m in (3, 4, 5, 6, 7)]
tot = {k: 0.0 for k, _ in kinds}; den = 0.0
for n in names + ["output.weight"]:
    t = w.get(n)
    if n == "output.weight": t = t[:20000]
    t = t.double(); den += float((t * t).sum())
    row = []
    for k, f in kinds:
        e = float(((f(t.float()).double() - t) ** 2).sum()); tot[k] += e
        row.append(f"{k} {e / float((t * t).sum()):.2e}")
    print(f"{n:28s} " + "  ".join(row), flush=True)
print(f"{'all':28s} " + "  ".join(f"{k} {tot[k] / den:.2e}" for k, _ in kinds))
