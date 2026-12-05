"""qwen4_hf_check.py — check qwen4_hf.py's tensors against a GGUF that llama.cpp converted.

  qwen4_hf_check.py SOURCE_DIR MAIN.gguf [MTP.gguf]

Every tensor the GGUF stores as F32 or BF16 must be equal bit for bit (the source is BF16, so
BF16 loses nothing); ssm_a may differ by one unit in the last place (exp). llama.cpp's merged tensors are split back: [down ; inject], [beta ; alpha].
Quantized tensors (Q4_K, Q6_K, ...) are only checked for shape. Tensors whose source shard is
not on disk yet are skipped, so this runs while the checkpoint downloads.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_header import read_header  # noqa: E402
from qwen4_hf import Source, bf16_to_f32, tensors, text_config  # noqa: E402

MERGED = {"hc_attn_down": ("hc_attn_down_inject", 0), "hc_attn_inject": ("hc_attn_down_inject", 1),
          "hc_ffn_down": ("hc_ffn_down_inject", 0), "hc_ffn_inject": ("hc_ffn_down_inject", 1),
          "ssm_beta": ("ssm_beta_alpha", 0), "ssm_alpha": ("ssm_beta_alpha", 1),
          "attn_qkv": ("attn_qkv_gate", 0), "attn_gate": ("attn_qkv_gate", 1)}


class Gguf:
    def __init__(self, path: Path):
        self.path = path
        _, self.tensors = read_header(path)

    def find(self, name: str, rows: int):
        """(type, torch shape, values or None) of `name`, looked up inside a merged tensor if needed."""
        if name in self.tensors:
            return self._read(name, None, rows)
        prefix, _, leaf = name.rpartition(".weight")[0].rpartition(".")
        if leaf not in MERGED:
            return None
        merged, half = MERGED[leaf]
        merged = f"{prefix}.{merged}.weight"
        return self._read(merged, half, rows) if merged in self.tensors else None

    def _read(self, name, half, rows):
        qtype, dims, offset = self.tensors[name]
        shape = tuple(reversed(dims))
        if qtype not in (0, 30):
            return qtype, shape, None, half
        dtype = "<f4" if qtype == 0 else "<u2"
        data = np.memmap(self.path, dtype, "r", offset, shape)
        if half is not None:                       # first half: the leading rows; second: the rest
            data = data[:rows] if half == 0 else data[shape[0] - rows:]
        values = np.array(data) if qtype == 0 else bf16_to_f32(data)
        return qtype, values.shape, values, None


def main(argv) -> int:
    src, cfg = Source(Path(argv[1])), text_config(Path(argv[1]))
    files = [Gguf(Path(p)) for p in argv[2:]]
    exact = shape_only = skipped = missing = bad = 0
    for name, thunk in tensors(src, cfg):
        found = next((f.find(name, 0) for f in files if f.find(name, 0)), None)
        if found is None:
            missing += 1; print(f"MISSING in the GGUF: {name}"); continue
        try:
            mine = thunk()
        except FileNotFoundError:
            skipped += 1; continue
        gguf = next(f for f in files if f.find(name, 0))
        qtype, shape, values, half = gguf.find(name, mine.shape[0])
        if values is None:
            ok = half is not None or shape == mine.shape      # a quantized merged tensor: rows differ
            shape_only += ok; bad += not ok
            if not ok: print(f"SHAPE {name}: mine {mine.shape}, GGUF {shape}")
            continue
        if mine.dtype != np.float32:               # routed experts stay raw BF16 views
            mine = bf16_to_f32(np.asarray(mine))
        # ssm_a = -exp(A_log): NumPy's exp and PyTorch's differ by one unit in the last place
        ulps = 1 if name.endswith("ssm_a") else 0
        if values.shape != mine.shape or np.abs(values.view("<i4").astype(np.int64) - mine.view("<i4")).max() > ulps:
            bad += 1
            close = values.shape == mine.shape and float(np.abs(values - mine).max())
            print(f"DIFFERENT {name}: mine {mine.shape}, GGUF {values.shape}, max abs diff {close}")
        else:
            exact += 1
    print(f"exact {exact}, shape only (quantized) {shape_only}, skipped (shard not on disk) {skipped}, "
          f"missing {missing}, different {bad}")
    return 1 if bad or missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
