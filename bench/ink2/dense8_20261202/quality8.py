"""quality8.py OUT.json FILE...: what would the dense BF16 weights in 8 bits cost in quality?

Decode reads every dense BF16 matrix once per token (packed without loss in 12.25 bits). In 8 bits
they would be a third smaller, and the model would be another model. This measures how different, on
the CPU with the FP32 Python reference, teacher-forced on the first LENGTH tokens of each FILE (text
the model cannot have seen: files written after its release). Per position, with P the original
model's distribution and Q the changed one's:

  KL(P||Q)   information lost; 0 only if they are equal
  top-1      argmax P == argmax Q: what greedy decoding sees
  NLL, PPL   -log of the probability of the true next token; PPL = exp(mean NLL)

Two 8-bit formats for the matrices that ink2_pack takes (2-D BF16, columns a multiple of 256, at
least 65536 weights; the embedding is a lookup and stays):
  i8     blocks of 32 weights: a scale and 32 signed bytes (8.5 bits per weight, as GGUF Q8_0)
  mxfp8  blocks of 32: a power-of-two scale and 32 float8 E4M3 (8.25 bits, the format of the
         model's own last expert layers)
"""
import json, subprocess, sys, time
from pathlib import Path
import numpy as np, torch
R = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(R / "tools/ink2"))
import reference
torch.set_grad_enabled(False)
GGUF, LENGTH = R / "models/Inkling-2-Mini/Inkling-2-Mini.gguf", 256


def blocks(t):
    return t.reshape(-1, 32)


def i8(t):
    b = blocks(t)
    s = b.abs().amax(dim=1, keepdim=True).clamp_min(1e-30) / 127
    return (torch.round(b / s) * s).reshape(t.shape)


def mxfp8(t):
    b = blocks(t)
    top = b.abs().amax(dim=1, keepdim=True).clamp_min(1e-30)
    s = torch.exp2(torch.ceil(torch.log2(top / 448)))            # the largest value fits E4M3's 448
    v = b / s
    e = torch.floor(torch.log2(v.abs().clamp_min(1e-30))).clamp(-6, 8)
    step = torch.exp2(e - 3)                                     # 3 mantissa bits; 2^-9 under 2^-6
    return ((torch.round(v / step) * step).clamp(-448, 448) * s).reshape(t.shape)


class Rounded(reference.Weights):
    def __init__(self, path, how):
        super().__init__(path)
        self.how, self.changed = how, 0

    def get(self, name):
        if name in self.cache: return self.cache[name]
        gtype, dims, _ = self.table[name]
        n = int(np.prod(dims))
        t = super().get(name)
        if gtype == 30 and len(dims) == 2 and int(dims[0]) % 256 == 0 and n >= 1 << 16 and name != "token_embd.weight":
            t = self.how(t)
            self.changed += n
            if name in self.cache: self.cache[name] = t
        return t


def logp(logits):
    x = logits.double()
    return x - torch.logsumexp(x, dim=1, keepdim=True)


out, t0 = {}, time.time()
for path in sys.argv[2:]:
    text = (R / path).read_bytes()
    ids = [int(x) for x in subprocess.run([str(R / "build/ink2_tokenize"), "encode", str(GGUF)], input=text, capture_output=True, check=True).stdout.split()][:LENGTH]
    nxt = torch.tensor(ids[1:])
    P = logp(reference.forward(reference.Weights(GGUF), ids))[:-1]
    row = {"tokens": len(ids), "ppl": float(torch.exp(-P.gather(1, nxt[:, None]).mean()))}
    for name, how in (("i8", i8), ("mxfp8", mxfp8)):
        w = Rounded(GGUF, how)
        Q = logp(reference.forward(w, ids))[:-1]
        kl = (P.exp() * (P - Q)).sum(dim=1)
        row[name] = {"kl_mean": float(kl.mean()), "kl_p90": float(kl.quantile(0.9)), "kl_max": float(kl.max()),
                     "top1": float((P.argmax(1) == Q.argmax(1)).double().mean()),
                     "ppl": float(torch.exp(-Q.gather(1, nxt[:, None]).mean())), "weights_changed": w.changed}
    out[path] = row
    print(path, json.dumps(row), f"{time.time() - t0:.0f} s", flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
