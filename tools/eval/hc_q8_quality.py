"""hc_q8_quality.py: what the hyper-connection matrices in Q8_0 would cost in quality, before any
engine work.

  hc_q8_quality.py OUT_DIR

The FP32 oracle (tools/oracle/qwen4_forward_real.py) on the Qwen4-35B file, with every F16
hyper-connection down and up matrix (blk.N.hc_{attn,ffn}_{down,up}, output_hc_*, the MTP head's)
rounded to Q8_0 and back (ggml's rule: d = amax / 127 stored as F16, codes round(x / d)), against
the official BF16 logits of the quality corpus (bench/qwen4-35b/quality_20261205: 8 windows of
512 tokens, BF16 reference logits in build/qwen4-35b/quality). The inject vectors and the norms
stay as they are. Same reduction as that study (tools/eval/qwen4_r7_quality.py), so its report
compares with the file's own KL 0.076. CPU only, a few minutes per window.
"""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/oracle")]
import qwen4_forward_real as real  # noqa: E402
import qwen4_forward as fwd  # noqa: E402

GGUF = ROOT / "models/Qwen4-35B-A3B-Q4/Qwen4-35B-A3B-Q4.gguf"
HF_CONFIG = ROOT / "models/Qwen4-35B-A3B-BF16/config.json"
QUALITY = ROOT / "build/qwen4-35b/quality"
HC = re.compile(r"(hc_(attn|ffn)_(down|up)|output_hc_(down|up)|hc_head_(down|up))\.weight$")


def q8_0(x):
    """ggml's Q8_0 round trip along the last axis (blocks of 32)."""
    shape = x.shape
    b = x.astype(np.float32).reshape(-1, shape[-1] // 32, 32)
    d = np.abs(b).max(axis=-1, keepdims=True) / np.float32(127)
    inv = np.where(d != 0, np.float32(1) / np.where(d != 0, d, 1), np.float32(0)).astype(np.float32)
    v = b * inv
    q = np.sign(v) * np.floor(np.abs(v) + np.float32(0.5))                # roundf: half away from zero
    return (d.astype(np.float16).astype(np.float32) * q).reshape(shape).astype(np.float32)


class HcQ8Weights(real.RealWeights):
    def physical(self, name):
        out = super().physical(name)
        if HC.search(name):
            assert self.tensors[name]["type_id"] == 1, name                # F16 in the file
            out = q8_0(out)
        return out


def main(out_dir):
    out = Path(out_dir); (out / "windows").mkdir(parents=True, exist_ok=True)
    corpus = QUALITY / "corpus.json"
    windows = json.loads(corpus.read_text())["streams"]
    real.install()
    for stream in ("prose", "code"):
        for w in range(4):
            name = f"{stream}-{w}"
            if (out / "windows" / f"{name}.npz").exists(): continue
            tokens = windows[stream]["windows"][w]["ids"]
            with torch.no_grad():
                trace = fwd.forward(GGUF, tokens, weights=HcQ8Weights(GGUF, HF_CONFIG))
            logits = out / f"{name}.f32"
            np.asarray(trace["logits"], dtype="<f4").tofile(logits)
            subprocess.run([sys.executable, "-B", str(ROOT / "tools/eval/qwen4_r7_quality.py"), "reduce", str(corpus),
                            stream, str(w), str(QUALITY / f"{name}-bf16.f32"), str(logits),
                            str(out / "windows" / f"{name}.npz")], check=True)
            logits.unlink()
            print(name, "done", flush=True)
    subprocess.run([sys.executable, "-B", str(ROOT / "tools/eval/qwen4_r7_quality.py"), "report", str(corpus),
                    str(out / "windows"), str(out / "report.json")], check=True)


if __name__ == "__main__":
    main(sys.argv[1])
