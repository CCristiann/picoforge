"""floor.py FILE: how far apart are two engines that run the SAME model? The C CPU path against the
Metal decode on the first 256 tokens of FILE: their logits differ only by the order of float32 sums.
The same measures as quality_gpu.py, to read its numbers against."""
import subprocess, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(R / "tests"))
import test_ink2_forward as t


def logp(x):
    x = x.astype(np.float64); x -= x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


ids = [int(x) for x in subprocess.run([str(R / "build/ink2_tokenize"), "encode", str(t.REAL)], input=(R / sys.argv[1]).read_bytes(),
                                      capture_output=True, check=True).stdout.split()][:256]
gpu = t.run_driver(R / "build/ink2_forward", t.REAL, ids, len(ids), gpu=True)[1]
cpu = t.run_driver(R / "build/ink2_forward", t.REAL, ids, len(ids))[1]
P, Q, nxt = logp(gpu)[:-1], logp(cpu)[:-1], np.array(ids[1:])
kl = (np.exp(P) * (P - Q)).sum(axis=1)
n = np.arange(len(nxt))
print(f"{sys.argv[1]}: {len(kl)} positions, logits differ by at most {np.abs(gpu - cpu).max():.2e}; KL mean {kl.mean():.2e}, p99 {np.percentile(kl, 99):.2e}, "
      f"max {kl.max():.2e}; top-1 {np.mean(P.argmax(1) == Q.argmax(1)):.4f}; PPL {np.exp(-P[n, nxt].mean()):.4f} and {np.exp(-Q[n, nxt].mean()):.4f}")
