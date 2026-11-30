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


def run_driver(binary, gguf, ids, keep, gpu=False, block=0):
    """block > 0: the whole sequence through the prefill path in blocks of `block` tokens."""
    with tempfile.TemporaryDirectory() as d:
        ids_path, out = Path(d) / "ids.txt", Path(d) / "out.bin"
        ids_path.write_text(" ".join(map(str, ids)))
        args = [str(binary), str(gguf), str(ids_path), str(out), str(keep)] + ([str(METALLIB)] if gpu or block else [])
        env = dict(os.environ)
        if block:
            args.append("block")
            env["PICOFORGE_INK2_CHUNK"] = str(block)
        r = subprocess.run(args, capture_output=True, text=True, env=env)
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


    @unittest.skipUnless(METALLIB.exists(), "ink2.metallib missing")
    def test_long_blocks_match_cpu(self):
        """Blocks over 64 tokens (convs in runs of 64, experts in 64-row tiles), and blocks of 2,
        fewer tokens than the convs' history: the next block needs some of the older inputs."""
        import torch
        torch.manual_seed(1)
        ids = torch.randint(0, 300, (150,)).tolist()
        cpu = run_driver(ROOT / "build/ink2_forward_asan", TINY, ids, 1)
        for block in (150, 74, 2):
            argmax, logits, trace = run_driver(ROOT / "build/ink2_forward_asan", TINY, ids, 1, block=block)
            self.assertLess(np.abs(logits[0] - cpu[1][0]).max(), 1e-4, f"block {block}")
            self.assertEqual(argmax[-1], cpu[0][-1])
            for k in range(len(cpu[2])):
                e = np.abs(trace[k] - cpu[2][k]).max() / max(1.0, np.abs(cpu[2][k]).max())
                self.assertLess(e, 1e-5, f"block {block}, application {k}: relative {e}")

    @unittest.skipUnless(METALLIB.exists(), "ink2.metallib missing")
    def test_block_prefill_matches_cpu(self):
        """The prefill path (GEMMs, grouped experts, blocked attention and convs) against the C path,
        with block boundaries in different places: measured 1.7e-6 on logits, 5e-7 per application.
        A first version left keys past head_dim unscored in a 64-key chunk (16-wide heads here)."""
        import torch
        torch.manual_seed(0)
        ids = torch.randint(0, 300, (40,)).tolist()
        cpu = run_driver(ROOT / "build/ink2_forward_asan", TINY, ids, len(ids))
        # the default tiles, then every tile size: a fixture block alone would not reach the long blocks' ones
        tiles = [{}, *({"PICOFORGE_INK2_EXPERT_TILE": r} for r in ("8", "16", "32", "64")), *({"PICOFORGE_INK2_DENSE_TILE": r} for r in ("16", "64")),
                 {"PICOFORGE_INK2_SCORES_MIN": "32"}, {"PICOFORGE_INK2_SCORES_MIN": "1000000"}]   # kept (in two batches), formed twice
        runs = [(b, {}) for b in (7, 16)] + [(40, t) for t in tiles]
        same = []
        for block, env in runs:
            os.environ.update(env)
            try:
                argmax, logits, trace = run_driver(ROOT / "build/ink2_forward_asan", TINY, ids, 1, block=block)
            finally:
                for k in env:
                    os.environ.pop(k)
            if block == 40:
                same.append(logits[0])
            self.assertLess(np.abs(logits[0] - cpu[1][-1]).max(), 1e-4, f"block {block}")
            self.assertEqual(argmax[-1], cpu[0][-1])
            for k in range(len(cpu[2])):
                e = np.abs(trace[k] - cpu[2][k]).max() / max(1.0, np.abs(cpu[2][k]).max())
                self.assertLess(e, 1e-5, f"block {block}, application {k}: relative {e}")
        for other in same[1:]:                       # the tile size never changes a bit
            np.testing.assert_array_equal(other, same[0])


    @unittest.skipUnless(METALLIB.exists(), "ink2.metallib missing")
    def test_saved_state_bits(self):
        """A state saved and loaded into a reopened, dirtied engine gives the bits of a decode that
        never stopped: before the window (8) fills, at its edge, and after the rings have wrapped (12
        rows with blocks of 4), also into rings of another size."""
        import torch
        torch.manual_seed(0)
        ids = torch.randint(0, 300, (40,)).tolist()
        for chunk, other in (("4", "4"), ("4", "16"), ("16", "4")):
            for at in (1, 5, 7, 8, 9, 12, 13, 25, 39):
                env = {"PICOFORGE_INK2_CHUNK": chunk, "INK2_RESTART_CHUNK": other}
                os.environ.update(env)
                try:
                    whole = run_driver(ROOT / "build/ink2_forward_asan", TINY, ids, len(ids), gpu=True)
                    os.environ["INK2_RESTART"] = str(at)
                    again = run_driver(ROOT / "build/ink2_forward_asan", TINY, ids, len(ids), gpu=True)
                finally:
                    for k in (*env, "INK2_RESTART"):
                        os.environ.pop(k, None)
                np.testing.assert_array_equal(again[1], whole[1], f"blocks {chunk} -> {other}, saved after {at}")
                np.testing.assert_array_equal(again[2], whole[2])


@unittest.skipUnless(os.environ.get("INK2_REAL") == "1" and REAL.exists() and ORACLE.exists(),
                     "real-weight G3: INK2_REAL=1 under the GPU lock (make test-ink2-model)")
class RealG3Tests(unittest.TestCase):
    def check(self, name, gpu=False, block=0, back=0):
        """back > 0 (prefill only): the prompt without its last `back` tokens. The model is causal, so
        its last logits are a kept row of the golden (the golden has no trace for that position)."""
        z = np.load(ORACLE / f"{name}.npz")       # long prompts: the float64 golden (tools/ink2/golden.py --fp64)
        keep = 1 if block else len(z["logits_last"])
        ids = z["ids"].tolist()
        argmax, logits, trace = run_driver(ROOT / "build/ink2_forward", REAL, ids[:len(ids) - back], keep, gpu, block)
        if back:
            err = float(np.abs(logits[0] - z["logits_last"][-1 - back]).max())
            print(f"{name} (prefill blocks): first {len(ids) - back} tokens, max |engine - reference| logits {err:.2e}")
            self.assertLess(err, 1e-3, f"{name} without {back} tokens: G3 logits {err}")
            self.assertEqual(argmax[-1], z["argmax"][-1 - back])
            return
        if block:                                  # the prefill path gives the last position only
            argmax, z = argmax[-1:], {**z, "argmax": z["argmax"][-1:], "logits_last": z["logits_last"][-1:]}
        err = float(np.abs(logits - z["logits_last"]).max())
        steps = np.abs(trace - z["hidden_last"]).max(axis=1)
        print(f"{name} ({'prefill blocks' if block else 'Metal' if gpu else 'CPU'}): {len(z['ids'])} tokens, max |engine - reference| logits {err:.2e}, hidden {steps.max():.2e}")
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

    def test_prefill_chat(self):
        self.check("chat", block=16)

    def test_prefill_long(self):
        """1100 tokens in blocks of 512: past the window, ring wrapped across blocks."""
        self.check("long_fp64", block=512)

    def test_prefill_long_prefixes(self):
        """The prefill path gives one row per run, and one row can miss a routing flip: a depth kernel
        that flipped a near tie at token 1041 passed at 1100 (8.7e-4) and failed at the other three
        (1.2e-3, 1.6e-3, 1.2e-3; the kept kernel 6.1e-4, 3.0e-4, 1.3e-4; 2026-11-30)."""
        for back in (5, 13, 15):
            self.check("long_fp64", block=512, back=back)

    def test_metal_long(self):
        """1100 tokens: past the sliding window and the relative extent, ring buffer wrapped. Gated
        against the float64 golden: the float32 reference drifts 0.163 on these logits."""
        self.check("long_fp64", gpu=True)


if __name__ == "__main__":
    unittest.main()
