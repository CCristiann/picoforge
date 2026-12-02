"""quality_gpu.py OUT.json VAR=VALUE[,VAR=VALUE] FILE...: a changed model (PICOFORGE_INK2_DENSE8=1,
PICOFORGE_INK2_KV16=1, or both) against the original, with the engine itself: Metal decode, teacher-forced on the first LENGTH tokens of each FILE, the
logits of every position from both models. Run under the GPU lock and the guarded launcher.
Per position, with P the original model's distribution and Q the changed one's: KL(P||Q), whether
both pick the same token, and each model's NLL of the true next token (PPL = exp(mean NLL))."""
import json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(R / "tests"))
import test_ink2_forward as t
LENGTH = 1024


def logp(x):
    x = x.astype(np.float64)
    x -= x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


CHANGE = dict(v.split("=", 1) for v in sys.argv[2].split(","))


def run(ids, changed):
    for k, v in CHANGE.items():
        if changed: os.environ[k] = v
        else: os.environ.pop(k, None)
    logits = t.run_driver(R / "build/ink2_forward", t.REAL, ids, len(ids), gpu=True)[1]
    time.sleep(3)
    return logits


out, t0 = {}, time.time()
for path in sys.argv[3:]:
    ids = [int(x) for x in subprocess.run([str(R / "build/ink2_tokenize"), "encode", str(t.REAL)], input=(R / path).read_bytes(),
                                          capture_output=True, check=True).stdout.split()][:LENGTH]
    nxt = np.array(ids[1:])
    kl, same, nll_p, nll_q = [], [], [], []
    a, b = run(ids, False), run(ids, True)
    for i in range(0, len(ids) - 1, 128):                         # FP64 in blocks of 128 rows
        P, Q = logp(a[i:i + 128]), logp(b[i:i + 128])
        n = min(128, len(ids) - 1 - i)
        P, Q = P[:n], Q[:n]
        kl += list((np.exp(P) * (P - Q)).sum(axis=1)); same += list(P.argmax(1) == Q.argmax(1))
        nll_p += list(-P[np.arange(n), nxt[i:i + n]]); nll_q += list(-Q[np.arange(n), nxt[i:i + n]])
    kl, nll_p, nll_q = np.array(kl), np.array(nll_p), np.array(nll_q)
    out[path] = {"positions": len(kl), "kl_mean": float(kl.mean()), "kl_p90": float(np.percentile(kl, 90)), "kl_p99": float(np.percentile(kl, 99)),
                 "kl_max": float(kl.max()), "top1": float(np.mean(same)), "ppl_original": float(np.exp(nll_p.mean())),
                 "ppl_changed": float(np.exp(nll_q.mean())), "nll_original_sum": float(nll_p.sum()), "nll_changed_sum": float(nll_q.sum())}
    print(path, json.dumps(out[path]), f"{time.time() - t0:.0f} s", flush=True)
    del a, b
json.dump(out, open(sys.argv[1], "w"), indent=1)
