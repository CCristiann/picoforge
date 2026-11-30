"""convert_dspark.py — the DSpark drafter of Inkling 2 Mini (mtp.safetensors) as a picoforge GGUF.

  python -I tools/ink2/convert_dspark.py MODEL_DIR [OUT.dspark]

Every tensor is copied as it is (BF16, the checkpoint's names; GGUF dims are innermost first), and
read back from the output and compared. The metadata is the checkpoint's mtp_config. The embedding
and the unembedding are the target model's, so they are not here. Default output: MODEL_DIR/<name of
MODEL_DIR>.dspark, beside the model's .gguf. It is not called .gguf because -m NAME looks among the
.gguf files, and would find two models.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quant"))
from convert import source_sha  # noqa: E402
from gguf_header import read_header  # noqa: E402
from gguf_write import write_gguf  # noqa: E402
from st_reader import SafeTensors  # noqa: E402

ARCH, BF16 = "inkling2_dspark", 30
INTS = {"block_count": "num_hidden_layers", "embedding_length": "hidden_size", "attention.head_count": "num_attention_heads",
        "attention.head_count_kv": "num_key_value_heads", "attention.key_length": "head_dim",
        "feed_forward_length": "intermediate_size", "attention.sliding_window": "sliding_window_size",
        "draft.block_size": "block_size", "draft.markov_rank": "markov_rank"}


def metadata(c: dict, vocab: int, source: str) -> dict:
    if c.get("markov_head_type") != "rnn_hidden" or c.get("q_bias") or c.get("o_bias"):
        raise SystemExit("dspark: unsupported drafter (markov_head_type, q_bias or o_bias)")
    a = ARCH + "."
    return ({"general.architecture": ARCH, "general.name": "Inkling 2 Mini DSpark", "general.source": source}
            | {a + k: int(c[v]) for k, v in INTS.items()}
            | {a + "vocab_size": vocab, a + "attention.layer_norm_rms_epsilon": float(c["rms_norm_eps"]),
               a + "rope.freq_base": float(c["rope_theta"]), a + "attention.local_layers": list(c["local_layer_ids"]),
               a + "draft.target_visits": list(c["target_layer_ids"])})


def raw(st: SafeTensors, name: str) -> bytes:
    """The tensor's BF16 values as stored (array() widens them to float32, exactly)."""
    bits = np.ascontiguousarray(st.array(name)).astype(np.float32).view(np.uint32)
    return (bits >> 16).astype("<u2").tobytes()


def convert(src: Path, out: Path) -> dict:
    weights = src / "mtp.safetensors"
    st = SafeTensors(weights)
    cfg = json.loads((src / "config.json").read_text())
    for name in st.names():
        if st.info(name)[0] != "BF16":
            raise SystemExit(f"dspark: {name} is {st.info(name)[0]}, not BF16")
    vocab = st.info("markov_head.markov_w1.weight")[1][0]
    if vocab != cfg["text_config"]["vocab_size"]:
        raise SystemExit(f"dspark: {vocab} tokens, the target has {cfg['text_config']['vocab_size']}")
    tensors = []
    for name in st.names():
        shape = st.info(name)[1]
        tensors.append((name, BF16, list(reversed(shape)), 2 * int(np.prod(shape)), lambda f, n=name: f.write(raw(st, n))))
    sha = write_gguf(out, metadata(cfg["mtp_config"], vocab, f"{weights.name} sha256 {source_sha(src, weights)}"), tensors)
    _, table = read_header(out)
    with open(out, "rb") as f:
        for name, gtype, dims, size, _ in tensors:
            got_type, got_dims, offset = table[name]
            f.seek(offset)
            if got_type != gtype or list(got_dims) != dims or f.read(size) != raw(st, name):
                raise SystemExit(f"verify: {name} differs")
    return {"sha256": sha, "tensors": len(tensors), "bytes": out.stat().st_size}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path, nargs="?")
    a = ap.parse_args()
    out = a.out or a.src / f"{a.src.resolve().name}.dspark"
    info = convert(a.src, out)
    print(f"{out}: {info['bytes']} bytes, {info['tensors']} tensors, all verified, sha256 {info['sha256']}")


if __name__ == "__main__":
    main()
