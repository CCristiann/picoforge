"""tools/ink2/reference.py (reading the converted GGUF) against the Transformers b62646bb modules
(reading the original-format safetensors) on the tiny fixture: logits at every position, whole
sequence and token-by-token with Transformers' cache. Needs the pinned Transformers in build/ink2/hf
(tools/ink2/hf_env.sh); skipped without it."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
HF = ROOT / "build/ink2/hf"
sys.path[:0] = [str(HF), str(ROOT / "tools/ink2")]

import torch  # noqa: E402

import reference  # noqa: E402

TINY, GGUF = ROOT / "build/ink2/tiny", ROOT / "build/ink2/tiny.gguf"
T = 40                     # past the window (8), the relative extent (8) and the log-scaling floor (16)
# float32 summation order only: measured 1.9e-5 on logits of std 0.8 (2026-11-25)


def hf_model():
    from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig
    cfg = Inkling2LoopTextConfig(**json.loads((TINY / "config.json").read_text())["text_config"])
    model = Inkling2LoopForCausalLM.from_pretrained(TINY, config=cfg, dtype=torch.float32)
    return model.eval()


@unittest.skipUnless((HF / "transformers").exists() and GGUF.exists(), "pinned Transformers or tiny GGUF missing")
class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_grad_enabled(False)
        torch.manual_seed(0)
        cls.ids = torch.randint(0, 300, (T,))
        cls.hf = hf_model()
        cls.ref = reference.forward(reference.Weights(GGUF), cls.ids.tolist())

    def test_whole_sequence(self):
        expected = self.hf(input_ids=self.ids[None], use_cache=False).logits[0]
        err = (self.ref - expected).abs().max().item()
        self.assertLess(err, 5e-5, f"max |reference - Transformers| = {err}")
        self.assertTrue(torch.equal(self.ref.argmax(-1), expected.argmax(-1)))

    def test_token_by_token_with_cache(self):
        """Transformers' cached decode (per-pass KV and conv caches) reaches the same logits."""
        from transformers import DynamicCache
        cache = DynamicCache(config=self.hf.config)
        rows = [self.hf(input_ids=self.ids[None, :12], cache=cache, use_cache=True).logits[0]]
        for t in range(12, T):
            rows.append(self.hf(input_ids=self.ids[None, t:t + 1], cache=cache, use_cache=True).logits[0])
        cached = torch.cat(rows, 0)
        err = (self.ref - cached).abs().max().item()
        self.assertLess(err, 5e-5, f"max |reference - cached Transformers| = {err}")


if __name__ == "__main__":
    unittest.main()
