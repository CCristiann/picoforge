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


def run_driver(binary, gguf, ids, keep, gpu=False, block=0, rows=None, draft=None, chunk=0, visits=None):
    """block > 0: the whole sequence through the prefill path in blocks of `block` tokens. rows: sizes
    of the groups decoded by ink2_gpu_rows, repeated (0: a prefill block of 32 tokens). draft: pairs
    (group size, tokens kept), the others of each group being wrong and taken back; (0, 1) is one
    plain token. chunk: the largest block. A sliding layer's cache holds window + chunk positions, or
    the whole sequence if that is shorter, so only a small chunk makes a short test wrap its ring. visits: also return
    the states [T, 4, H] that the engine keeps for the drafter."""
    with tempfile.TemporaryDirectory() as d:
        ids_path, out = Path(d) / "ids.txt", Path(d) / "out.bin"
        ids_path.write_text(" ".join(map(str, ids)))
        args = [str(binary), str(gguf), str(ids_path), str(out), str(keep)] + ([str(METALLIB)] if gpu or block or rows or draft else [])
        env = dict(os.environ)
        if block:
            args.append("block")
            env["PICOFORGE_INK2_CHUNK"] = str(block)
        if chunk:
            env["PICOFORGE_INK2_CHUNK"] = str(chunk)
        if rows:
            args.append("rows:" + ",".join(map(str, rows)))
        if draft:
            args.append("draft:" + ",".join(f"{n}:{k}" for n, k in draft))
        if visits:
            env["INK2_VISITS"] = ",".join(map(str, visits))
        r = subprocess.run(args, capture_output=True, text=True, env=env)
        if r.returncode:
            raise AssertionError(r.stderr[-2000:])
        b = out.read_bytes()
        states = np.fromfile(f"{out}.visits", np.float32) if visits else None
    t, v, steps, h, k = np.frombuffer(b[:20], np.int32)
    at = 20
    argmax = np.frombuffer(b[at:at + 4 * t], np.int32); at += 4 * t
    logits = np.frombuffer(b[at:at + 4 * k * v], np.float32).reshape(k, v); at += 4 * k * v
    trace = np.frombuffer(b[at:at + 4 * steps * h], np.float32).reshape(steps, h)
    return (argmax, logits, trace, states.reshape(t, len(visits), h)) if visits else (argmax, logits, trace)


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
    def test_rows_are_the_single_token_bits(self):
        """Several tokens at once with the decode kernels: every token's logits, the hidden states and
        the caches (the groups that follow read them) must be the bits of one token at a time, past
        the window (8); with a chunk of 8 its ring (16 positions of 77) wraps too. 0 is a prefill
        block: the groups after it continue from its caches.
        The fixture's matrices are too narrow to be packed (test_ink2_gpu_ops covers that kernel)."""
        import torch
        torch.manual_seed(0)
        ids = torch.randint(0, 300, (77,)).tolist()
        one = run_driver(ROOT / "build/ink2_forward_asan", TINY, ids, len(ids), gpu=True)
        for chunk in (0, 8):
            self.same(run_driver(ROOT / "build/ink2_forward_asan", TINY, ids, len(ids), gpu=True, chunk=chunk), one, f"chunk {chunk}")
            for rows in ((1,), (2,), (3, 1, 4), (5,), (6, 2), (7,), (8,), (8, 1, 1, 5, 3)):
                self.same(run_driver(ROOT / "build/ink2_forward_asan", TINY, ids, len(ids), rows=rows, chunk=chunk), one,
                          f"groups of {rows}, chunk {chunk}")
        # the same prefill block of 32 tokens, then one token at a time or in groups
        after = [run_driver(ROOT / "build/ink2_forward_asan", TINY, ids[:44], 12, rows=r)
                 for r in ((0, *(1,) * 12), (0, 5, 3, 4), (0, 8, 4))]
        for rows, got in zip(("0, 5, 3, 4", "0, 8, 4"), after[1:]):
            self.same(got, after[0], f"groups of {rows}")

    def same(self, got, want, label):
        for what, a, b in zip(("argmax", "logits", "hidden states"), got, want):
            np.testing.assert_array_equal(a, b, err_msg=f"{label}: {what}")

    @unittest.skipUnless(METALLIB.exists(), "ink2.metallib missing")
    def test_visits(self):
        """The states kept for the drafter, of every token, against the FP32 reference: one token at a
        time, prefill blocks, groups, and groups whose last tokens are taken back (their states go
        too). Keeping them does not change a bit of the logits or of the trace."""
        import torch
        import dspark
        import reference
        torch.set_grad_enabled(False)
        torch.manual_seed(2)
        ids, visits = torch.randint(0, 250, (45,)).tolist(), [1, 4, 8, 12]
        trace, final = [], []
        reference.forward(reference.Weights(TINY), ids, trace=trace, final=final)
        want = dspark.target_states(trace, final[0], visits).numpy()
        driver, n = ROOT / "build/ink2_forward_asan", len(ids)
        for label, args in (("single", {"gpu": True}), ("one block", {"block": 45}), ("blocks of 7", {"block": 7}),
                            ("groups", {"rows": (3, 1, 8, 5)}), ("drafts", {"draft": ((4, 2), (8, 1), (5, 5), (0, 1), (3, 1))})):
            keep = 1 if "block" in args else n
            plain = run_driver(driver, TINY, ids, keep, **args)
            *got, states = run_driver(driver, TINY, ids, keep, visits=visits, **args)
            self.same(got, plain, label)
            self.assertEqual(states.shape, want.shape)
            for j, v in enumerate(visits):
                e = np.abs(states[:, j] - want[:, j]).max(-1) / np.maximum(1.0, np.abs(want[:, j]).max(-1))
                self.assertLess(e.max(), 2e-5, f"{label}: visit {v}, token {int(e.argmax())}: relative {e.max()}")

    @unittest.skipUnless(METALLIB.exists(), "ink2.metallib missing")
    def test_taking_tokens_back(self):
        """ink2_gpu_keep after groups that end with wrong tokens: whatever the number kept (0 to all),
        every later logit and the hidden states are the bits of a decode that never saw the wrong
        ones, so the caches and the conv histories are too. With a chunk of 8 the ring wraps."""
        import torch
        torch.manual_seed(1)
        ids = torch.randint(0, 250, (77,)).tolist()
        one = run_driver(ROOT / "build/ink2_forward_asan", TINY, ids, len(ids), gpu=True)
        for chunk in (0, 8):
            for draft in (((4, 2),), ((8, 1),), ((3, 3), (5, 0), (2, 1)), ((6, 5), (0, 1)), ((8, 4), (8, 7), (8, 8)),
                          ((2, 1), (3, 2), (4, 3), (5, 4), (6, 5), (7, 6), (8, 7)), ((1, 0), (0, 1), (8, 2))):
                self.same(run_driver(ROOT / "build/ink2_forward_asan", TINY, ids, len(ids), draft=draft, chunk=chunk), one,
                          f"drafts {draft}, chunk {chunk}")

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
                 {"PICOFORGE_INK2_SCORES_MIN": "32"}]    # scores kept, in two batches (by default they do not fit)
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



@unittest.skipUnless(TINY.exists() and (ROOT / "build/ink2_forward_asan").exists() and METALLIB.exists(), "tiny fixture, driver or library missing")
class TinyDense8Tests(unittest.TestCase):
    """PICOFORGE_INK2_DENSE8: the dense matrices rounded to 8 bits at load (src/ink2_f8.h), another
    model. "all" rounds the fixture's small matrices too ("1" takes only those the packing takes,
    and the fixture has none). Each engine must be as close to the rounded reference as it is to the
    original one without the variable."""
    def setUp(self):
        import torch
        torch.set_grad_enabled(False)
        torch.manual_seed(3)
        self.ids = torch.randint(0, 300, (40,)).tolist()
        os.environ["PICOFORGE_INK2_DENSE8"] = "all"
        self.addCleanup(os.environ.pop, "PICOFORGE_INK2_DENSE8", None)

    def test_engines_match_the_rounded_reference(self):
        import reference
        ref = reference.forward(reference.Weights(TINY, dense8="all"), self.ids).numpy()
        plain = reference.forward(reference.Weights(TINY), self.ids).numpy()
        self.assertGreater(np.abs(ref - plain).max(), 1e-3)                    # the rounding changes the model
        cpu = run_driver(ROOT / "build/ink2_forward_asan", TINY, self.ids, len(self.ids))
        self.assertLess(np.abs(cpu[1] - ref).max(), 1e-4)
        gpu = run_driver(ROOT / "build/ink2_forward_asan", TINY, self.ids, len(self.ids), gpu=True)
        self.assertLess(np.abs(gpu[1] - cpu[1]).max(), 1e-4)
        np.testing.assert_array_equal(gpu[0], cpu[0])
        argmax, logits, _ = run_driver(ROOT / "build/ink2_forward_asan", TINY, self.ids, 1, block=40)
        self.assertLess(np.abs(logits[0] - cpu[1][-1]).max(), 1e-4)            # the prefill path

    def test_only_what_the_packing_takes(self):
        """With "1" nothing of the fixture is rounded: the bits of a run without the variable."""
        os.environ["PICOFORGE_INK2_DENSE8"] = "1"
        one = run_driver(ROOT / "build/ink2_forward_asan", TINY, self.ids, len(self.ids), gpu=True)
        os.environ.pop("PICOFORGE_INK2_DENSE8")
        off = run_driver(ROOT / "build/ink2_forward_asan", TINY, self.ids, len(self.ids), gpu=True)
        for a, b in zip(one, off): self.assertTrue(np.array_equal(a, b))


@unittest.skipUnless(os.environ.get("INK2_REAL") == "1" and REAL.exists() and ORACLE.exists(),
                     "real-weight G3: INK2_REAL=1 under the GPU lock (make test-ink2-model)")
class RealG3Tests(unittest.TestCase):
    def check(self, name, gpu=False, block=0, back=0, chunk=0):
        """back > 0 (prefill only): the prompt without its last `back` tokens. The model is causal, so
        its last logits are a kept row of the golden (the golden has no trace for that position)."""
        z = np.load(ORACLE / f"{name}.npz")       # long prompts: the float64 golden (tools/ink2/golden.py --fp64)
        keep = 1 if block else len(z["logits_last"])
        ids = z["ids"].tolist()
        argmax, logits, trace = run_driver(ROOT / "build/ink2_forward", REAL, ids[:len(ids) - back], keep, gpu, block, chunk=chunk)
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
        """1100 tokens in blocks of 512: past the window. The ring holds the whole prompt here."""
        self.check("long_fp64", block=512)

    def test_prefill_long_prefixes(self):
        """The prefill path gives one row per run, and one row can miss a routing flip: a depth kernel
        that flipped a near tie at token 1041 passed at 1100 (8.7e-4) and failed at the other three
        (1.2e-3, 1.6e-3, 1.2e-3; the kept kernel 6.1e-4, 3.0e-4, 1.3e-4; 2026-11-30)."""
        for back in (5, 13, 15):
            self.check("long_fp64", block=512, back=back)

    def test_rows_bits(self):
        """ink2_gpu_rows on the real weights: logits of every kept position, argmax of every position
        and the last hidden states are the bits of one token at a time, past the window.
        Only the real sizes can show some differences: with the fixture's 64-wide rows a wrong norm
        width gives the same sums."""
        for name, patterns in (("chat", ((2,), (3, 1, 8))), ("code", ((5, 4),)), ("long_fp64", ((4,), (8, 1, 6, 3)))):
            ids = np.load(ORACLE / f"{name}.npz")["ids"].tolist()
            keep = min(16, len(ids))
            one = run_driver(ROOT / "build/ink2_forward", REAL, ids, keep, gpu=True)
            for rows in patterns:
                got = run_driver(ROOT / "build/ink2_forward", REAL, ids, keep, rows=rows)
                for what, x, y in zip(("argmax", "logits", "hidden states"), got, one):
                    np.testing.assert_array_equal(x, y, err_msg=f"{name}, groups of {rows}: {what}")
                print(f"{name}: {len(ids)} tokens in groups of {rows}: the bits of one at a time")

    def test_ring(self):
        """The sliding rings wrap: with a chunk of 16 they hold 1040 positions (1056 for blocks of 32),
        not the 1100 tokens. Decode keeps the bits it has without wrapping; G3 for both. The other
        real-weight tests never wrap them: they hold the window and a whole block (since L5)."""
        self.check("long_fp64", gpu=True, chunk=16)
        self.check("long_fp64", block=32)
        ids = np.load(ORACLE / "long_fp64.npz")["ids"].tolist()
        one = run_driver(ROOT / "build/ink2_forward", REAL, ids, 16, gpu=True)
        for what, kw in (("one token at a time", {"gpu": True}), ("groups of 8, 1, 6, 3", {"rows": (8, 1, 6, 3)}),
                         ("drafts taken back", {"draft": ((4, 2), (8, 5), (0, 1), (6, 6), (3, 0), (2, 1))})):
            got = run_driver(ROOT / "build/ink2_forward", REAL, ids, 16, chunk=16, **kw)
            for field, x, y in zip(("argmax", "logits", "hidden states"), got, one):
                np.testing.assert_array_equal(x, y, err_msg=f"ring wrapped, {what}: {field}")
            print(f"1100 tokens, ring wrapped, {what}: the bits of a decode without wrapping")

    def test_taking_tokens_back_bits(self):
        """ink2_gpu_keep on the real weights (see the fixture's test_taking_tokens_back)."""
        for name, drafts in (("chat", (((4, 1),), ((8, 3), (3, 0), (0, 1)))), ("code", (((5, 4), (2, 0), (8, 2)),))):
            ids = np.load(ORACLE / f"{name}.npz")["ids"].tolist()
            keep = min(16, len(ids))
            one = run_driver(ROOT / "build/ink2_forward", REAL, ids, keep, gpu=True)
            for draft in drafts:
                got = run_driver(ROOT / "build/ink2_forward", REAL, ids, keep, draft=draft)
                for field, x, y in zip(("argmax", "logits", "hidden states"), got, one):
                    np.testing.assert_array_equal(x, y, err_msg=f"{name}, drafts {draft}: {field}")
                print(f"{name}: {len(ids)} tokens, drafts {draft} taken back: the bits of a plain decode")

    def test_metal_long(self):
        """1100 tokens: past the sliding window and the relative extent (test_ring wraps the ring). Gated
        against the float64 golden: the float32 reference drifts 0.163 on these logits."""
        self.check("long_fp64", gpu=True)



@unittest.skipUnless(os.environ.get("INK2_REAL") and REAL.exists() and (ROOT / "build/ink2_forward").exists(), "INK2_REAL=1 and the real checkpoint")
class RealDense8Tests(unittest.TestCase):
    """PICOFORGE_INK2_DENSE8=1 on the real weights: G3 against the reference of the rounded model
    (the FP32 Python reference with dense8="1"), for the Metal decode and the prefill path."""
    def test_g3_of_the_rounded_model(self):
        import torch
        import reference
        torch.set_grad_enabled(False)
        ids = np.load(ORACLE / "code.npz")["ids"].tolist()
        ref = reference.forward(reference.Weights(REAL, dense8="1"), ids).numpy()
        plain = np.load(ORACLE / "code.npz")["logits_last"]
        keep = plain.shape[0]
        self.assertGreater(np.abs(ref[-keep:] - plain).max(), 1e-2)             # another model
        os.environ["PICOFORGE_INK2_DENSE8"] = "1"
        self.addCleanup(os.environ.pop, "PICOFORGE_INK2_DENSE8", None)
        argmax, logits, _ = run_driver(ROOT / "build/ink2_forward", REAL, ids, keep, gpu=True)
        err = np.abs(logits - ref[-keep:]).max()
        self.assertLess(err, 1e-3, f"Metal decode against the rounded reference: {err}")
        np.testing.assert_array_equal(argmax, ref.argmax(-1))
        _, last, _ = run_driver(ROOT / "build/ink2_forward", REAL, ids, 1, block=len(ids))
        err = np.abs(last[0] - ref[-1]).max()
        self.assertLess(err, 1e-3, f"prefill against the rounded reference: {err}")
        # the 8-bit kernel is a lossless packing of the rounded weights: the bits of the BF16 kernel on them
        os.environ["PICOFORGE_INK2_NO_PACK"] = "1"
        self.addCleanup(os.environ.pop, "PICOFORGE_INK2_NO_PACK", None)
        plain_kernel = run_driver(ROOT / "build/ink2_forward", REAL, ids, keep, gpu=True)
        os.environ.pop("PICOFORGE_INK2_NO_PACK")
        again = run_driver(ROOT / "build/ink2_forward", REAL, ids, keep, gpu=True)
        for a, b in zip(again, plain_kernel): self.assertTrue(np.array_equal(a, b))
        rows = run_driver(ROOT / "build/ink2_forward", REAL, ids, keep, rows=(3, 8, 5))
        self.assertTrue(np.array_equal(rows[0], again[0]) and np.array_equal(rows[1], again[1]))
        print(f"dense8 G3: decode {np.abs(logits - ref[-keep:]).max():.2e}, prefill {err:.2e}, "
              f"rounded against original logits {np.abs(ref[-keep:] - plain).max():.2f}", file=sys.stderr)

if __name__ == "__main__":
    unittest.main()
