"""The C CPU forward of Inkling 2 (tests/ink2_forward.c) against the FP32 reference.

Tiny fixture (offline, ASan/UBSan build): every position's logits and the last position's hidden
state after each of the 12 layer applications. Real weights (INK2_REAL=1, `make test-ink2-model`,
under the GPU lock): the G3 gate on the goldens of tools/ink2/golden.py, logits within 1e-3 of
the FP32 reference and the same argmax at every position (principle 2)."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/ink2"))

TINY = ROOT / "build/ink2/tiny.gguf"
REAL = ROOT / "models/Inkling-2-Mini/Inkling-2-Mini.gguf"
ORACLE = ROOT / "build/ink2/oracle"


METALLIB = ROOT / "build/ink2/ink2.metallib"


def run_driver(binary, gguf, ids, keep, gpu=False):
    with tempfile.TemporaryDirectory() as d:
        ids_path, out = Path(d) / "ids.txt", Path(d) / "out.bin"
        ids_path.write_text(" ".join(map(str, ids)))
        args = [str(binary), str(gguf), str(ids_path), str(out), str(keep)] + ([str(METALLIB)] if gpu else [])
        r = subprocess.run(args, capture_output=True, text=True)
        if r.returncode:
            raise AssertionError(r.stderr[-2000:])
        b = out.read_bytes()
    t, v, steps, h, k = np.frombuffer(b[:20], np.int32)
    at = 20
    argmax = np.frombuffer(b[at:at + 4 * t], np.int32); at += 4 * t
    logits = np.frombuffer(b[at:at + 4 * k * v], np.float32).reshape(k, v); at += 4 * k * v
    trace = np.frombuffer(b[at:at + 4 * steps * h], np.float32).reshape(steps, h)
    return argmax, logits, trace


@unittest.skipUnless(TINY.exists() and (ROOT / "build/ink2_forward_asan").exists(), "tiny fixture or driver missing")
class TinyForwardTests(unittest.TestCase):
    def test_matches_reference(self):
        import torch
        import reference
        torch.set_grad_enabled(False)
        torch.manual_seed(0)
        ids = torch.randint(0, 300, (40,)).tolist()          # past the window (8) and log floor (16)
        trace = []
        ref = reference.forward(reference.Weights(TINY), ids, trace=trace).numpy()
        argmax, logits, c_trace = run_driver(ROOT / "build/ink2_forward_asan", TINY, ids, len(ids))
        err = np.abs(logits - ref).max()
        self.assertLess(err, 1e-4, f"max |C - reference| logits = {err}")   # measured 3.2e-5 (2026-11-25)
        np.testing.assert_array_equal(argmax, ref.argmax(-1))
        ref_trace = np.stack([h[-1].numpy() for _, _, h in trace])
        self.assertEqual(c_trace.shape, ref_trace.shape)
        for k in range(len(ref_trace)):                       # the first diverging application, if any
            e = np.abs(c_trace[k] - ref_trace[k]).max() / max(1.0, np.abs(ref_trace[k]).max())
            self.assertLess(e, 1e-5, f"layer application {k} ({trace[k][0]}, pass {trace[k][1]}): relative {e}")

    @unittest.skipUnless(METALLIB.exists(), "ink2.metallib missing")
    def test_metal_matches_cpu(self):
        """The Metal decode against the C CPU path: measured 2.7e-6 on logits, 4e-7 per application."""
        import torch
        torch.manual_seed(0)
        ids = torch.randint(0, 300, (40,)).tolist()
        cpu = run_driver(ROOT / "build/ink2_forward_asan", TINY, ids, len(ids))
        gpu = run_driver(ROOT / "build/ink2_forward_asan", TINY, ids, len(ids), gpu=True)
        self.assertLess(np.abs(gpu[1] - cpu[1]).max(), 1e-4)
        np.testing.assert_array_equal(gpu[0], cpu[0])
        for k in range(len(cpu[2])):
            e = np.abs(gpu[2][k] - cpu[2][k]).max() / max(1.0, np.abs(cpu[2][k]).max())
            self.assertLess(e, 1e-5, f"layer application {k}: relative {e}")


@unittest.skipUnless(os.environ.get("INK2_REAL") == "1" and REAL.exists() and ORACLE.exists(),
                     "real-weight G3: INK2_REAL=1 under the GPU lock (make test-ink2-model)")
class RealG3Tests(unittest.TestCase):
    def check(self, name, gpu=False):
        z = np.load(ORACLE / f"{name}.npz")       # long prompts: the float64 golden (tools/ink2/golden.py --fp64)
        argmax, logits, trace = run_driver(ROOT / "build/ink2_forward", REAL, z["ids"].tolist(), len(z["logits_last"]), gpu)
        err = float(np.abs(logits - z["logits_last"]).max())
        steps = np.abs(trace - z["hidden_last"]).max(axis=1)
        print(f"{name} ({'Metal' if gpu else 'CPU'}): {len(z['ids'])} tokens, max |engine - reference| logits {err:.2e}, hidden {steps.max():.2e}")
        self.assertLess(err, 1e-3, f"{name}: G3 logits {err}")
        np.testing.assert_array_equal(argmax, z["argmax"], err_msg=f"{name}: argmax")

    def test_france(self):
        self.check("france")

    def test_chat(self):
        self.check("chat")

    def test_code(self):
        self.check("code")

    def test_metal_france(self):
        self.check("france", gpu=True)

    def test_metal_chat(self):
        self.check("chat", gpu=True)

    def test_metal_code(self):
        self.check("code", gpu=True)

    def test_metal_long(self):
        """1100 tokens: past the sliding window and the relative extent, ring buffer wrapped. Gated
        against the float64 golden: the float32 reference drifts 0.163 on these logits."""
        self.check("long_fp64", gpu=True)


if __name__ == "__main__":
    unittest.main()
