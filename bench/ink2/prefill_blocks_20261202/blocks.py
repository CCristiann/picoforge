"""blocks.py TOKENS BLOCK...: prefill TOKENS tokens through the test driver in blocks of each BLOCK,
alternating; GPU time of the blocks (PICOFORGE_INK2_TIMING) and whether the last row's logits are
the same bits as with the first BLOCK."""
import os, re, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(R / "tests"))
import test_ink2_forward as t
n, blocks = int(sys.argv[1]), [int(b) for b in sys.argv[2:]]
src = (R / "src/qwen4_bpe.c").read_bytes()
text = b"Summarize this C file in two sentences:\n" + (src * (n * 3 // len(src) + 1))[:n * 3]
ids = [int(x) for x in subprocess.run([str(R / "build/ink2_tokenize"), "encode", str(t.REAL)], input=text, capture_output=True, check=True).stdout.split()][:n]
def run(block):
    with tempfile.TemporaryDirectory() as d:
        a, o = Path(d) / "ids", Path(d) / "out"
        a.write_text(" ".join(map(str, ids)))
        env = dict(os.environ, PICOFORGE_INK2_CHUNK=str(block), PICOFORGE_INK2_TIMING="1")
        r = subprocess.run([str(R / "build/ink2_forward"), str(t.REAL), str(a), str(o), "1", str(t.METALLIB), "block"], capture_output=True, text=True, env=env)
        assert r.returncode == 0, r.stderr[-500:]
        gpu = [float(x) for x in re.findall(r"timing: T \d+, .*?GPU ([0-9.]+) ms", r.stderr)]
        b = o.read_bytes(); T, V, steps, H, K = np.frombuffer(b[:20], np.int32)
        logits = np.frombuffer(b[20 + 4 * T:20 + 4 * T + 4 * K * V], np.float32)
    return sum(gpu) / 1000, len(gpu), logits
first = None
for rep in range(2):
    for block in (blocks if rep % 2 == 0 else blocks[::-1]):
        s, k, logits = run(block)
        if first is None: first = logits
        print(f"block {block:5d}: {len(ids)} tokens in {k} blocks, GPU {s:6.2f} s, {len(ids) / s:6.1f} tok/s; last logits the bits of the first run: {bool(np.array_equal(first, logits))}, max diff {np.abs(first - logits).max():.2e}", flush=True)
        time.sleep(8)
