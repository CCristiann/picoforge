"""tools/ink2/convert.py on the tiny fixture: every tensor verified, layouts and metadata pinned."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/ink2"))
sys.path.insert(0, str(ROOT / "tools/quant"))
import convert  # noqa: E402
import convert_dspark  # noqa: E402
import fp_formats as ff  # noqa: E402
import make_tiny  # noqa: E402
from gguf_header import read_header  # noqa: E402
from st_reader import SafeTensors  # noqa: E402


class ConvertTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.src = Path(cls.tmp.name) / "tiny"
        make_tiny.make_tiny(cls.src, seed=7)
        cls.out = Path(cls.tmp.name) / "tiny.gguf"
        cls.info = convert.convert(cls.src, cls.out, verify_mode="full")
        cls.meta, cls.table = read_header(cls.out)
        cls.st = SafeTensors(cls.src / "model-00001-of-00001.safetensors")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def tensor(self, name):
        gtype, dims, offset = self.table[name]
        with open(self.out, "rb") as f:
            f.seek(offset)
            n = int(np.prod(dims))
            if gtype == ff.GGML_NVFP4:
                return ff.ggml_nvfp4_decode(f.read(n // 64 * 36), n).reshape(list(reversed(dims)))
            if gtype == 30:
                bits = np.frombuffer(f.read(2 * n), np.uint16).astype(np.uint32) << 16
                return bits.view(np.float32).reshape(list(reversed(dims)))
            return np.frombuffer(f.read(4 * n), np.float32).reshape(list(reversed(dims)))

    def test_all_tensors_verified(self):
        self.assertEqual(self.info["verified"], self.info["tensors"])
        self.assertEqual(len(self.table), self.info["tensors"])

    def test_metadata(self):
        m, a = self.meta, "inkling2_loop."
        self.assertEqual(m["general.architecture"], "inkling2_loop")
        self.assertEqual((m[a + "loop.start"], m[a + "loop.end"], m[a + "loop.count"]), (2, 6, 2))
        self.assertEqual(list(m[a + "attention.full_layers"]), [5])
        self.assertEqual(list(m[a + "expert_formats"]), [40] * 6 + [1001] * 2)
        self.assertEqual(m[a + "vocab_size_unpadded"], 300)
        self.assertEqual(len(m["tokenizer.ggml.tokens"]), 300)
        self.assertEqual(m["tokenizer.ggml.tokens"][291], "<|endoftext|>")
        self.assertEqual(m["tokenizer.ggml.eos_token_id"], 298)
        self.assertTrue(m["tokenizer.picoforge.ignore_merges"])
        self.assertAlmostEqual(m[a + "expert_weights_scale"], 8.0)

    def test_gate_up_rows_are_deinterleaved(self):
        """Review focus 2: output row 1 (gate 1) is source row 2; output row FFN (up 0) is source row 1."""
        name = "model.llm.layers.0.mlp.experts.w13_weight_scale"
        scale = np.frombuffer(self.st.raw(name), np.uint8).reshape(self.st.info(name)[1])      # raw E4M3 codes
        src = ff.nvfp4_decode(self.st.array("model.llm.layers.0.mlp.experts.w13_weight")[3], scale[3], 1.0)
        out = self.tensor("blk.0.ffn_gate_up_exps.weight")[3]
        np.testing.assert_array_equal(out[1], src[2])
        np.testing.assert_array_equal(out[make_tiny.FFN], src[1])

    def test_unembedding_is_unpadded(self):
        """Review focus 4."""
        self.assertEqual(list(self.table["output.weight"][1]), [64, 300])
        np.testing.assert_array_equal(self.tensor("output.weight"), self.st.array("model.llm.unembed.weight")[:300])

    def test_message_queries_order(self):
        q = self.st.array("model.llm.middle_cycle_cross_pass_queries")
        kv = self.st.array("model.llm.middle_cycle_cross_pass_kv_queries")
        m = self.tensor("loop_msg_query.weight")                       # [4 loop layers, 4, 64]
        self.assertEqual(m.shape, (4, 4, 64))
        for layer in range(4):
            for slot, ref in enumerate((q[2 * layer], kv[2 * layer], kv[2 * layer + 1], q[2 * layer + 1])):
                np.testing.assert_array_equal(m[layer, slot], ref)

    def test_attention_query_offset(self):
        """attn_queries.i belongs to layer i + 1; the full layer 5 has three (q, k, v)."""
        self.assertNotIn("blk.0.attn_res_query.weight", self.table)
        self.assertEqual(list(self.table["blk.5.attn_res_query.weight"][1]), [64, 3])
        np.testing.assert_array_equal(self.tensor("blk.3.attn_res_query.weight"),
                                      self.st.array("model.llm.attn_res.attn_queries.2"))

    def test_rejects_bad_loop(self):
        """Review focus 5 (converter side): a loop not aligned to the attention-residual blocks."""
        cfg = (self.src / "config.json").read_text().replace('"core_start": 2', '"core_start": 3')
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d)
            for f in self.src.iterdir():
                (bad / f.name).symlink_to(f)
            (bad / "config.json").unlink()
            (bad / "config.json").write_text(cfg)
            with self.assertRaises(SystemExit):
                convert.load_config(bad)


class DsparkConvertTests(unittest.TestCase):
    """tools/ink2/convert_dspark.py: every tensor as stored, the metadata of mtp_config."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.src = Path(cls.tmp.name) / "tiny"
        make_tiny.make_tiny(cls.src, seed=7)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_tensors_and_metadata(self):
        out = Path(self.tmp.name) / "dspark.gguf"
        info = convert_dspark.convert(self.src, out)
        meta, table = read_header(out)
        st = SafeTensors(self.src / "mtp.safetensors")
        self.assertEqual(set(table), set(st.names()))
        self.assertEqual(info["tensors"], 54)                 # as many as the real drafter
        data = out.read_bytes()
        for name in st.names():
            gtype, dims, offset = table[name]
            want = np.ascontiguousarray(st.array(name))
            got = (np.frombuffer(data, "<u2", want.size, offset).astype(np.uint32) << 16).view(np.float32)
            self.assertEqual((gtype, list(dims)), (30, list(reversed(want.shape))), name)
            np.testing.assert_array_equal(got.reshape(want.shape), want, err_msg=name)
        k = "inkling2_dspark."
        self.assertEqual(meta["general.architecture"], "inkling2_dspark")
        self.assertEqual([meta[k + x] for x in ("block_count", "draft.block_size", "draft.markov_rank", "vocab_size")], [3, 8, 16, 320])
        self.assertEqual(list(meta[k + "draft.target_visits"]), [1, 4, 8, 12])
        self.assertEqual(list(meta[k + "attention.local_layers"]), [0, 2])

    def test_refuses_another_kind_of_drafter(self):
        with self.assertRaises(SystemExit):
            convert_dspark.metadata(dict(make_tiny.MTP, markov_head_type="linear"), 320, "x")


if __name__ == "__main__":
    unittest.main()
