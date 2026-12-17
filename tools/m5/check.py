"""Compare two runs of the Mistral 5 Nano forward (logits.f32 / logits.npy, trace.f32 / block dumps).

    tools/venv/bin/python tools/m5/check.py A_DIR B_DIR [--trace]
Prints the largest absolute logit difference scaled by the logits' range, top-5 agreement and the
KL divergence of B from A at the last position; with --trace, the largest stream difference after
every block (both runs must have written trace.f32 for the same tokens).
"""
import argparse
import sys
from pathlib import Path

import numpy as np


def logits(d: Path) -> np.ndarray:
    if (d / "logits.f32").exists():
        return np.fromfile(d / "logits.f32", np.float32)
    return np.load(d / "logits.npy")[-1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--hidden", type=int, default=3072)
    ap.add_argument("--streams", type=int, default=3)
    x = ap.parse_args()
    la, lb = logits(x.a).astype(np.float64), logits(x.b).astype(np.float64)
    scale = np.abs(la).max()
    err = np.abs(la - lb).max() / scale
    pa, pb = np.exp(la - la.max()), np.exp(lb - lb.max())
    pa, pb = pa / pa.sum(), pb / pb.sum()
    kl = float(np.sum(pa * (np.log(pa + 1e-30) - np.log(pb + 1e-30))))
    ta, tb = np.argsort(-la)[:5], np.argsort(-lb)[:5]
    print(f"logits: scaled max error {err:.3e}, KL {kl:.3e}, top-5 A {ta.tolist()} B {tb.tolist()}")
    if x.trace:
        n = x.streams * x.hidden
        a = np.fromfile(x.a / "trace.f32", np.float32).reshape(-1, n)
        b = np.fromfile(x.b / "trace.f32", np.float32).reshape(-1, n)
        for i in range(len(a)):
            d = np.abs(a[i] - b[i]).max() / max(np.abs(a[i]).max(), 1e-30)
            print(f"block {i:2d}: scaled max stream error {d:.3e}")
    return 0 if err < 1e-3 else 1


if __name__ == "__main__":
    sys.exit(main())
