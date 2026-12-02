"""The f5o2 rounding of dense weights (src/ink2_f8.c): the C code against its numpy twin, bit for
bit, and both against what the format promises: the nearest value a block can hold."""
import subprocess, sys, tempfile, unittest
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/ink2"))
import fp_formats as ff

DRIVER = ROOT / "build/ink2_f8_round"


def bf16(x):
    return (np.asarray(x, np.float32).view(np.uint32) >> 16).astype(np.uint16)       # truncation: any BF16 pattern will do


def f32(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def cases():
    r = np.random.default_rng(5)
    w = r.standard_normal((4000, 32)).astype(np.float32) * np.exp2(r.integers(-12, 3, (4000, 1))).astype(np.float32)
    w[::7, ::5] = 0; w[1::9, 3] = -0.0                               # zeros of both signs
    w[2::11] *= np.exp2(r.integers(-14, 1, (len(w[2::11]), 32))).astype(np.float32)   # wide blocks: the subnormal range
    bits = bf16(w)
    bits[5] = r.integers(0, 1 << 16, 32, dtype=np.uint16) & 0x87FF   # exponent under 16: the block stays
    bits[6, 4] = 0x7F80                                              # an infinity: the block stays
    bits[8] = 0                                                      # all zero: stays
    every = np.arange(1 << 16, dtype=np.uint16)                      # every BF16 pattern, in blocks by exponent
    return np.concatenate([bits.reshape(-1), every])


def run_c(bits):
    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d) / "in", Path(d) / "out"
        bits.tofile(a)
        stay = int(subprocess.run([str(DRIVER), str(a), str(b)], capture_output=True, text=True, check=True).stdout)
        raw, n = b.read_bytes(), bits.size
    return (np.frombuffer(raw[:2 * n], np.uint16), np.frombuffer(raw[2 * n:2 * n + n // 32], np.uint8),
            np.frombuffer(raw[2 * n + n // 32:], np.uint8), stay)


@unittest.skipUnless(DRIVER.exists(), "driver missing")
class F8Tests(unittest.TestCase):
    def test_c_and_numpy_agree(self):
        bits = cases()
        out, head, codes, stay = run_c(bits)
        ref, rhead, rcodes = ff.f8_round(bits)
        self.assertTrue(np.array_equal(out, ref))
        self.assertTrue(np.array_equal(head, rhead))
        packed = np.repeat(head != 0, 32)
        self.assertTrue(np.array_equal(codes[packed], rcodes[packed]))
        self.assertEqual(stay, int((head == 0).sum()))
        self.assertGreater(stay, 2)
        self.assertTrue(np.array_equal(out[~packed], bits[~packed]))                 # a block that stays is untouched

    def test_nearest_value_of_the_block(self):
        bits = cases()
        out, head, _ = ff.f8_round(bits)
        top = np.repeat(head.astype(np.uint32), 32)
        pick = np.flatnonzero(top)[::37]
        grid = f32(ff.f8_value(top[pick, None], np.arange(256, dtype=np.uint32)[None, :]).astype(np.uint16)).astype(np.float64)
        x, y = f32(bits[pick]).astype(np.float64), f32(out[pick]).astype(np.float64)
        best = np.abs(grid - x[:, None]).min(axis=1)
        self.assertTrue(np.array_equal(np.abs(y - x), best))
        self.assertTrue((np.signbit(x) == np.signbit(y)).all())

    def test_rounding_twice_changes_nothing(self):
        once, head, _ = ff.f8_round(cases())
        twice, head2, _ = ff.f8_round(once)
        self.assertTrue(np.array_equal(once, twice))
        self.assertTrue(np.array_equal(head, head2))

    def test_error_is_small(self):
        w = np.random.default_rng(1).standard_normal(32 * 5000).astype(np.float32)
        bits = bf16(w)
        x, y = f32(bits).astype(np.float64), f32(ff.f8_round(bits)[0]).astype(np.float64)
        self.assertLess(((x - y) ** 2).sum() / (x ** 2).sum(), 1e-4)                  # 5.4e-5 on the real weights


if __name__ == "__main__":
    unittest.main()
