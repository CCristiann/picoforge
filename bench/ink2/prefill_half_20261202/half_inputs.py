"""half_inputs.py FILE...: what would float16 operands in the prefill GEMMs cost in quality?

The Neural Accelerators multiply float16 operands faster than float32 ones. The weights would lose
nothing (BF16 and the experts' formats fit in float16), the activations would be rounded to 11
significant bits at every product. This emulates that in the FP32 Python reference, on the CPU: the
left operand of every matrix product (always the activations) is rounded to float16; sums stay
float32. Teacher-forced on the first 256 tokens of each FILE, against the unchanged reference: KL,
the same first token, perplexity. It is a floor for the cost: a real kernel also sums in tiles.
"""
import subprocess, sys
from pathlib import Path
import numpy as np, torch
R = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(R / "tools/ink2"))
import reference
torch.set_grad_enabled(False)
GGUF = R / "models/Inkling-2-Mini/Inkling-2-Mini.gguf"
plain = torch.Tensor.__matmul__


def halved(a, b):
    return plain(a.to(torch.float16).to(a.dtype), b) if a.is_floating_point() else plain(a, b)


def logp(x):
    x = x.double()
    return x - torch.logsumexp(x, dim=1, keepdim=True)


for path in sys.argv[1:]:
    ids = [int(x) for x in subprocess.run([str(R / "build/ink2_tokenize"), "encode", str(GGUF)], input=(R / path).read_bytes(),
                                          capture_output=True, check=True).stdout.split()][:256]
    nxt = torch.tensor(ids[1:])
    P = logp(reference.forward(reference.Weights(GGUF), ids))[:-1]
    torch.Tensor.__matmul__ = halved
    try:
        Q = logp(reference.forward(reference.Weights(GGUF), ids))[:-1]
    finally:
        torch.Tensor.__matmul__ = plain
    kl = (P.exp() * (P - Q)).sum(dim=1)
    print(f"{path}: {len(kl)} positions, KL mean {kl.mean():.4f}, p90 {kl.quantile(0.9):.4f}, max {kl.max():.3f}; the same first token "
          f"{(P.argmax(1) == Q.argmax(1)).double().mean():.1%}; PPL {torch.exp(-P.gather(1, nxt[:, None]).mean()):.3f} -> "
          f"{torch.exp(-Q.gather(1, nxt[:, None]).mean()):.3f}", flush=True)
