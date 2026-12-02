import os, subprocess, sys, numpy as np, torch
from pathlib import Path
R = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R / "tests"), str(R / "tools/ink2")]
import test_ink2_forward as t, reference
torch.set_grad_enabled(False)
def logp(x):
    x = x.astype(np.float64); x -= x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))
def kl(a, b):
    P, Q = logp(a), logp(b); k = (np.exp(P) * (P - Q)).sum(axis=1)
    return f"KL mean {k.mean():.2e} max {k.max():.2e}, top-1 {np.mean(P.argmax(1) == Q.argmax(1)):.3f}, logits max diff {np.abs(a - b).max():.2e}"
ids = [int(x) for x in subprocess.run([str(R / "build/ink2_tokenize"), "encode", str(t.REAL)], input=(R / "src/ink2_spec.c").read_bytes(),
                                      capture_output=True, check=True).stdout.split()][:256]
w = reference.Weights(t.REAL); r32 = reference.forward(w, ids).numpy()
w.kv16 = True; r16 = reference.forward(w, ids).numpy()
os.environ["PICOFORGE_INK2_KV16"] = "1"
e16 = t.run_driver(R / "build/ink2_forward", t.REAL, ids, len(ids), gpu=True)[1]
print("reference 32 vs reference 16:", kl(r32, r16))
print("reference 16 vs engine 16:   ", kl(r16, e16))
print("reference 32 vs engine 16:   ", kl(r32, e16))
