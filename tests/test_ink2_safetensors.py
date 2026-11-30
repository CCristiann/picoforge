"""tools/ink2/st_reader.py: the stdlib + numpy reader of the official Inkling 2 checkpoint."""
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/ink2"))
from st_reader import SafeTensors, write_safetensors  # noqa: E402

REAL = ROOT / "models/Inkling-2-Mini"


class SafeTensorsTests(unittest.TestCase):
    def test_roundtrip_small(self):
        f32 = np.arange(6, dtype=np.float32).reshape(2, 3)
        bf16 = np.array([1.0, -2.5, 0.15625], dtype=np.float32)
        u8 = np.array([[0, 255], [7, 8]], dtype=np.uint8)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.safetensors"
            write_safetensors(path, {"a": ("F32", f32), "b": ("BF16", bf16), "c": ("U8", u8)})
            st = SafeTensors(path)
            self.assertEqual(st.names(), ["a", "b", "c"])
            self.assertEqual(st.info("a"), ("F32", (2, 3)))
            self.assertEqual(st.info("b"), ("BF16", (3,)))
            np.testing.assert_array_equal(st.array("a"), f32)
            np.testing.assert_array_equal(st.array("b"), bf16)   # all three exact in BF16
            np.testing.assert_array_equal(st.array("c"), u8)
            self.assertEqual(len(st.raw("b")), 6)

    def test_e4m3_values(self):
        # 0x38 = 1.0, 0x40 = 2.0, 0xb8 = -1.0, 0x7e = 448 (largest finite), 0x01 = 2^-9 (smallest subnormal)
        codes = np.array([0x38, 0x40, 0xB8, 0x7E, 0x01, 0x00], dtype=np.uint8)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.safetensors"
            write_safetensors(path, {"s": ("F8_E4M3", codes)})
            np.testing.assert_array_equal(SafeTensors(path).array("s"),
                                          np.array([1, 2, -1, 448, 2.0 ** -9, 0], dtype=np.float32))

    def test_rejects_overlapping_offsets(self):
        header = json.dumps({"a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
                             "b": {"dtype": "U8", "shape": [4], "data_offsets": [2, 6]}}).encode()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bad.safetensors"
            path.write_bytes(struct.pack("<Q", len(header)) + header + bytes(6))
            with self.assertRaises(ValueError):
                SafeTensors(path)

    @unittest.skipUnless((REAL / "model-00001-of-00001.safetensors").exists(), "official safetensors not on disk")
    def test_real_inventory(self):
        index = json.loads((REAL / "model.safetensors.index.json").read_text())["weight_map"]
        st = SafeTensors(REAL / "model-00001-of-00001.safetensors")
        self.assertEqual(sorted(st.names()), sorted(index))
        self.assertEqual(len(st.names()), 1244)


if __name__ == "__main__":
    unittest.main()
