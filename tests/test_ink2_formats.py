"""tools/ink2/fp_formats.py: NVFP4 / MXFP8 decoding and the lossless repack to the GGUF layouts."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/ink2"))
import fp_formats as ff  # noqa: E402

# Transformers b62646bb Inkling2LoopDequantizeExperts.E2M1_VALUES
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)


def transformers_nvfp4(codes, scale_codes, amax, denom):
    """The reference formula, written the way Transformers b62646bb writes it."""
    e4m3 = ff.e4m3_table()
    lo, hi = E2M1[codes & 0xF], E2M1[codes >> 4]
    values = np.stack([lo, hi], axis=-1).reshape(*codes.shape[:-1], -1)          # even element = low nibble
    values = values.reshape(*scale_codes.shape, 16) * e4m3[scale_codes][..., None]
    return values.reshape(*codes.shape[:-1], -1) * (amax / denom)[:, None, None]


class FormatTests(unittest.TestCase):
    def test_hand_vectors(self):
        codes = np.array([[[0x71]]], dtype=np.uint8)        # low nibble 1 -> 0.5, high nibble 7 -> 6
        scale = np.array([[[0x38]]], dtype=np.uint8)        # E4M3 1.0
        padded = np.zeros((1, 1, 8), dtype=np.uint8); padded[..., 0] = 0x71
        out = ff.nvfp4_decode(padded, scale, np.array([2.0], dtype=np.float32))
        np.testing.assert_array_equal(out[0, 0, :2], [1.0, 12.0])
        np.testing.assert_array_equal(ff.mxfp8_decode(np.array([[0x38] * 32], dtype=np.uint8),
                                                      np.array([[128]], dtype=np.uint8))[0, :2], [2.0, 2.0])

    def test_nvfp4_matches_transformers(self):
        rng = np.random.default_rng(1)
        codes = rng.integers(0, 256, (2, 3, 32), dtype=np.uint8)               # 2 experts, 3 rows, 64 cols
        scale = rng.integers(0x20, 0x50, (2, 3, 4), dtype=np.uint8)            # positive E4M3
        amax = np.array([3.5, 0.25], dtype=np.float32)
        denom = np.array([2688.0, 2688.0], dtype=np.float32)
        np.testing.assert_array_equal(ff.nvfp4_decode(codes, scale, amax / denom),
                                      transformers_nvfp4(codes, scale, amax, denom))

    def test_ggml_nvfp4_roundtrip_is_exact(self):
        rng = np.random.default_rng(2)
        codes = rng.integers(0, 256, (5, 64), dtype=np.uint8)                  # 5 rows of 128 values
        scale = rng.integers(0x01, 0x7F, (5, 8), dtype=np.uint8)
        blocks = ff.nvfp4_to_ggml(codes, scale)
        self.assertEqual(len(blocks), 5 * 2 * 36)
        np.testing.assert_array_equal(ff.ggml_nvfp4_decode(blocks, 5 * 128).reshape(5, 128),
                                      ff.nvfp4_decode(codes, scale, np.float32(1)))

    def test_ggml_rejects_unrepresentable_scales(self):
        codes = np.zeros((1, 8), dtype=np.uint8)
        for bad in (0xB8, 0x7F):                       # negative scale, NaN: ggml's UE4M3 cannot hold them
            with self.assertRaises(ValueError):
                ff.nvfp4_to_ggml(codes, np.array([[bad]], dtype=np.uint8))

    def test_mxfp8_block_layout_roundtrip(self):
        rng = np.random.default_rng(3)
        vals = rng.integers(0, 256, (4, 64), dtype=np.uint8)
        vals[(vals & 0x7F) == 0x7F] = 0                                         # no NaN codes
        scale = rng.integers(110, 140, (4, 2), dtype=np.uint8)
        blocks = ff.mxfp8_to_blocks(vals, scale)
        self.assertEqual(len(blocks), 4 * 2 * 33)
        np.testing.assert_array_equal(ff.mxfp8_blocks_decode(blocks, 4 * 64).reshape(4, 64),
                                      ff.mxfp8_decode(vals, scale))


if __name__ == "__main__":
    unittest.main()
