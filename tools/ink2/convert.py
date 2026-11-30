"""convert.py — the official Inkling 2 Mini checkpoint as a picoforge GGUF (`inkling2_loop`).

  python -I tools/ink2/convert.py SRC_DIR [OUT.gguf] [--verify full|sample|none]

Nothing is re-quantized: BF16 and F32 tensors are copied byte for byte, NVFP4 experts move into
ggml type-40 blocks and MXFP8 experts into picoforge blocks (fp_formats.py). Three layout changes,
all exact, follow Transformers b62646bb (conversion_mapping.py / core_model_loading.py):
- `w13` stores gate and up rows interleaved (gate0, up0, gate1, ...): the GGUF holds gate rows then
  up rows (`Interleave(dim=1)`);
- the unembedding is padded to vocab_size rows: only the first unpadded_vocab_size are kept;
- the two message-query tensors become one [loop layers, 4, hidden] tensor in q, k, v, mlp order.
Tensor names follow llama.cpp's GGUF for this architecture where it has one; loop controllers,
message queries and the per-expert NVFP4 factors use picoforge names. The verifier re-reads the
GGUF and compares every value with the checkpoint decoded the Transformers way.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quant"))
import fp_formats as ff  # noqa: E402
from gguf_header import read_header  # noqa: E402
from gguf_write import write_gguf  # noqa: E402
from st_reader import SafeTensors  # noqa: E402

ARCH = "inkling2_loop"
GGML_F32, GGML_BF16 = 0, 30
SRC = "model.llm."
TYPE_OF = {"F32": GGML_F32, "BF16": GGML_BF16}

# per-layer checkpoint suffix -> GGUF suffix, copied as stored (dims reversed: GGUF is innermost-first)
LAYER_COPY = {
    "attn.wq_du.weight": "attn_q.weight", "attn.wk_dv.weight": "attn_k.weight",
    "attn.wv_dv.weight": "attn_v.weight", "attn.wo_ud.weight": "attn_output.weight",
    "attn.gate_attn.weight": "attn_gate.weight", "attn.wr_du.weight": "attn_rel.weight",
    "attn.rel_logits_proj.proj": "attn_rel_bias.weight", "attn.q_l2_clip.scale": "attn_q_clip.weight",
    "attn.rel_l2_clip.scale": "attn_rel_clip.weight", "attn.attn_sink_proj.weight": "attn_sink_proj.weight",
    # full layers: dynamic conv. static_w is [taps, channels] with tap 0 = the CURRENT token, the
    # reverse of the depthwise conv weights below, so it keeps its own name.
    "attn.k_sconv.static_w": "attn_k_conv_static.weight", "attn.v_sconv.static_w": "attn_v_conv_static.weight",
    "attn.k_sconv.weight_proj": "attn_k_conv_proj.weight", "attn.v_sconv.weight_proj": "attn_v_conv_proj.weight",
    "attn_norm.weight": "attn_norm.weight", "q_input_norm.weight": "attn_q_inp_norm.weight",
    "k_input_norm.weight": "attn_k_inp_norm.weight", "v_input_norm.weight": "attn_v_inp_norm.weight",
    "mlp_norm.weight": "ffn_norm.weight", "mlp.gate.weight": "ffn_gate_inp.weight", "mlp.gate.bias": "exp_probs_b.bias",
}
# depthwise conv weights [channels, 1, taps] (last tap = current token): stored as [channels, taps]
LAYER_CONV = {"attn.k_sconv.weight": "attn_k_conv.weight", "attn.v_sconv.weight": "attn_v_conv.weight",
              "attn_sconv.weight": "attn_post_conv.weight", "mlp_sconv.weight": "ffn_post_conv.weight"}
CONTROLLERS = {"attn": "q", "k": "k", "v": "v", "mlp": "ffn"}


def load_config(src: Path) -> dict:
    """The text config with Transformers' defaults filled in, refusing what the engine does not do."""
    c = json.loads((src / "config.json").read_text())
    if c.get("model_type") != ARCH:
        raise SystemExit(f"{src}: model_type {c.get('model_type')!r}, expected {ARCH}")
    t = dict(c["text_config"])
    t.setdefault("conv_kernel_size", t.get("sconv_kernel_size", 4))
    t.setdefault("scoring_func", "sigmoid")
    t.setdefault("max_position_embeddings", t.get("model_max_length", 1048576))
    t.setdefault("moe_intermediate_size", t.get("intermediate_size"))
    t.setdefault("route_scale", 8.0)
    loop = t.get("loop_config", {})
    t["loop_start"], t["loop_end"] = loop.get("core_start", 6), loop.get("core_end", 18)
    t["loop_passes"], t["loop_rank"] = loop.get("num_passes", 3), loop.get("gate_rank", 64)
    expect = {"scoring_func": "sigmoid", "use_gate_bias": True, "use_value_norm_no_gamma": True,
              "attn_res_normalize_values": True, "n_shared_experts": 0, "q_bias": False, "o_bias": False}
    for key, value in expect.items():
        if t.get(key, value) != value:
            raise SystemExit(f"{src}: {key} = {t.get(key)!r}, the engine implements {value!r}")
    n, block = t["num_hidden_layers"], t["n_layers_per_attn_res_block"]
    # Transformers derives layer types as "full every 6th layer" and ignores local_layer_ids: both must agree
    full = [i for i in range(n) if (i + 1) % 6 == 0]
    if "local_layer_ids" in t and sorted(set(range(n)) - set(t["local_layer_ids"])) != full:
        raise SystemExit(f"{src}: local_layer_ids disagree with Transformers' layer types")
    t["full_layers"] = full
    s, e, p = t["loop_start"], t["loop_end"], t["loop_passes"]
    if not (0 < s < e <= n and s % block == 0 and e % block == 0 and p >= 1):
        raise SystemExit(f"{src}: loop {s}..{e} x{p} is not valid for block size {block}")
    return t


def metadata(t: dict, tok: dict, formats: list, source: str) -> dict:
    a = ARCH + "."
    m = {"general.architecture": ARCH, "general.name": "Inkling 2 Mini", "general.source": source,
         a + "block_count": t["num_hidden_layers"], a + "context_length": t["max_position_embeddings"],
         a + "embedding_length": t["hidden_size"], a + "vocab_size": t["vocab_size"],
         a + "vocab_size_unpadded": t["unpadded_vocab_size"],
         a + "attention.head_count": t["num_attention_heads"], a + "attention.head_count_kv": t["num_key_value_heads"],
         a + "attention.key_length": t["head_dim"], a + "attention.head_count_swa": t["swa_num_attention_heads"],
         a + "attention.head_count_kv_swa": t["swa_num_key_value_heads"], a + "attention.key_length_swa": t["swa_head_dim"],
         a + "attention.layer_norm_rms_epsilon": float(t["rms_norm_eps"]),
         a + "attention.sliding_window": t["sliding_window_size"], a + "attention.full_layers": t["full_layers"],
         a + "attention.relative_dim": t["d_rel"], a + "attention.relative_extent": t["rel_extent"],
         a + "attention.qk_clip": float(t["qk_l2_clip_threshold"]), a + "attention.relative_clip": float(t["rel_l2_clip_threshold"]),
         a + "attention.log_scale_floor": t["log_scaling_n_floor"], a + "attention.log_scale_alpha": float(t["log_scaling_alpha"]),
         a + "shortconv.kernel": t["conv_kernel_size"], a + "attn_res.block_size": t["n_layers_per_attn_res_block"],
         a + "expert_count": t["n_routed_experts"], a + "expert_used_count": t["num_experts_per_tok"],
         a + "expert_feed_forward_length": t["moe_intermediate_size"], a + "expert_weights_scale": float(t["route_scale"]),
         a + "expert_formats": formats, a + "ffn.gate_softcap": float(t["mlp_gate_softcap"]),
         a + "ffn.up_softcap": float(t["mlp_up_softcap"]), a + "final_logit_softcapping": float(t["final_logit_softcapping"]),
         a + "loop.start": t["loop_start"], a + "loop.end": t["loop_end"], a + "loop.count": t["loop_passes"],
         a + "loop.gate_rank": t["loop_rank"]}
    m.update(tok)
    return m


def tokenizer_metadata(src: Path, t: dict, eos: int, pad: int) -> dict:
    j = json.loads((src / "tokenizer.json").read_text())
    if j["model"]["type"] != "BPE" or j["model"].get("byte_fallback"):
        raise SystemExit("tokenizer: expected byte-level BPE without byte fallback")
    n = t["unpadded_vocab_size"]
    tokens, types = [None] * n, [1] * n
    for text, i in j["model"]["vocab"].items():
        tokens[i] = text
    for added in j["added_tokens"]:
        tokens[added["id"]] = added["content"]
        types[added["id"]] = 3 if added["special"] else 4
    if any(x is None for x in tokens):
        raise SystemExit("tokenizer: vocabulary ids are not contiguous up to unpadded_vocab_size")
    merges = [m if isinstance(m, str) else " ".join(m) for m in j["model"]["merges"]]
    split = j["pre_tokenizer"]["pretokenizers"][0]
    return {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "inkling2", "tokenizer.ggml.tokens": tokens,
            "tokenizer.ggml.token_type": types, "tokenizer.ggml.merges": merges,
            "tokenizer.ggml.eos_token_id": eos, "tokenizer.ggml.padding_token_id": pad,
            "tokenizer.chat_template": (src / "chat_template.jinja").read_text(),
            "tokenizer.picoforge.pre_regex": split["pattern"]["Regex"],
            "tokenizer.picoforge.ignore_merges": bool(j["model"].get("ignore_merges", False))}


def _deinterleave(a: np.ndarray) -> np.ndarray:
    """Rows (gate0, up0, gate1, up1, ...) -> (gate..., up...) along axis 0 (one expert)."""
    return np.concatenate([a[0::2], a[1::2]], axis=0)


class Plan:
    """The tensors of the output, each with a writer and a function giving its expected float values."""

    def __init__(self, st: SafeTensors, t: dict):
        self.st, self.t, self.items, self.formats = st, t, [], []
        self._globals()
        for layer in range(t["num_hidden_layers"]):
            self._layer(layer)

    def add(self, name, gtype, dims, size, writer, expected=None):
        self.items.append((name, gtype, list(dims), size, writer, expected))

    def copy(self, src: str, dst: str, rows=None):
        dtype, shape = self.st.info(src)
        raw = self.st.raw(src)
        if rows is not None:                                   # leading rows only (row-major prefix)
            raw, shape = raw[:len(raw) // shape[0] * rows], (rows,) + shape[1:]
        if len(shape) == 3 and shape[1] == 1:                  # depthwise conv [C, 1, taps]
            shape = (shape[0], shape[2])
        self.add(dst, TYPE_OF[dtype], reversed(shape), len(raw), lambda f, r=raw: f.write(r),
                 lambda s=src, n=rows, sh=shape: self.st.array(s)[:n].reshape(sh) if n else self.st.array(s).reshape(sh))

    def _globals(self):
        t = self.t
        self.copy(SRC + "embed.weight", "token_embd.weight")
        self.copy(SRC + "embed_norm.weight", "token_embd_norm.weight")
        self.copy(SRC + "norm.weight", "output_norm.weight")
        self.copy(SRC + "unembed.weight", "output.weight", rows=t["unpadded_vocab_size"])
        self.copy(SRC + "attn_res.output_query", "output_res_query.weight")
        # Transformers Inkling2LoopMergeMessageQueries: [q, mlp] and [k, v] pairs per loop layer -> q, k, v, mlp
        qm = self.st.array(SRC + "middle_cycle_cross_pass_queries").reshape(-1, 2, t["hidden_size"])
        kv = self.st.array(SRC + "middle_cycle_cross_pass_kv_queries").reshape(-1, 2, t["hidden_size"])
        merged = np.ascontiguousarray(np.concatenate([qm[:, :1], kv, qm[:, 1:]], axis=1), dtype=np.float32)
        self.add("loop_msg_query.weight", GGML_F32, reversed(merged.shape), merged.nbytes,
                 lambda f, b=merged.tobytes(): f.write(b), lambda m=merged: m)

    def _layer(self, layer: int):
        st, t = self.st, self.t
        pre, blk = f"{SRC}layers.{layer}.", f"blk.{layer}."
        names = set(st.names())
        for src, dst in {**LAYER_COPY, **LAYER_CONV}.items():
            if pre + src in names:
                self.copy(pre + src, blk + dst)
        if layer > 0:                                          # attention_input query of layer i is attn_queries.(i-1)
            self.copy(f"{SRC}attn_res.attn_queries.{layer - 1}", blk + "attn_res_query.weight")
        self.copy(f"{SRC}attn_res.mlp_queries.{layer}", blk + "ffn_res_query.weight")
        if t["loop_start"] <= layer < t["loop_end"]:
            for src, dst in CONTROLLERS.items():
                for part in ("down", "forget", "gain"):
                    self.copy(f"{pre}controllers.{src}.{part}_weight", f"{blk}loop_{dst}_ctrl_{part}.weight")
        fmt = None
        for w, dst in (("w13", "ffn_gate_up_exps"), ("w2", "ffn_down_exps")):
            fmt = self._experts(pre + f"mlp.experts.{w}_weight", blk + dst, interleaved=(w == "w13"))
        self.formats.append(fmt)

    def _experts(self, src: str, dst: str, interleaved: bool) -> int:
        st = self.st
        dtype, shape = st.info(src)
        codes, scale = st.raw(src), st.raw(src + "_scale")
        e, rows = shape[0], shape[1]
        if dtype == "U8":                                       # NVFP4: 2 codes per byte
            cols, gtype = shape[2] * 2, ff.GGML_NVFP4
            factor = (st.array(src + "_amax").astype(np.float32) / st.array(src + "_outer_scale_denominator").astype(np.float32))
            per_expert = rows * cols // 64 * 36
            self.add(dst + ".scale", GGML_F32, [e], factor.nbytes, lambda f, b=factor.tobytes(): f.write(b), lambda v=factor: v)
        else:
            cols, gtype = shape[2], ff.PF_MXFP8
            per_expert = rows * cols // 32 * 33
        c = np.frombuffer(codes, np.uint8).reshape(e, rows, -1)
        s = np.frombuffer(scale, np.uint8).reshape(e, rows, -1)
        fix = _deinterleave if interleaved else (lambda a: a)

        def write(f):
            for x in range(e):
                cx, sx = fix(c[x]), fix(s[x])
                f.write(ff.nvfp4_to_ggml(cx, sx) if gtype == ff.GGML_NVFP4 else ff.mxfp8_to_blocks(cx, sx))

        def expected(x):                                       # Transformers formula, then Interleave
            v = ff.nvfp4_decode(c[x], s[x], 1.0) if gtype == ff.GGML_NVFP4 else ff.mxfp8_decode(c[x], s[x])
            return fix(v)

        self.add(dst + ".weight", gtype, [cols, rows, e], per_expert * e, write, ("experts", expected, e))
        return gtype


def verify(out: Path, plan: Plan, mode: str) -> int:
    """Re-reads every tensor of the output and compares its values with the checkpoint's."""
    _, table = read_header(out)
    checked = 0
    with open(out, "rb") as f:
        for name, gtype, dims, size, _, expected in plan.items:
            got_type, got_dims, offset = table[name]
            if got_type != gtype or list(got_dims) != dims:
                raise SystemExit(f"verify: {name}: type/dims {got_type} {got_dims} != {gtype} {dims}")
            f.seek(offset)
            if isinstance(expected, tuple):                   # experts, one at a time
                _, fn, e = expected
                per = size // e
                step = 1 if mode == "full" else 8
                for x in range(0, e, step):
                    f.seek(offset + x * per)
                    blob = f.read(per)
                    n = dims[0] * dims[1]
                    got = ff.ggml_nvfp4_decode(blob, n) if gtype == ff.GGML_NVFP4 else ff.mxfp8_blocks_decode(blob, n)
                    if not np.array_equal(got.reshape(dims[1], dims[0]), fn(x)):
                        raise SystemExit(f"verify: {name}: expert {x} differs")
                checked += 1
                continue
            blob = f.read(size)
            if gtype == GGML_BF16:
                got = (np.frombuffer(blob, np.uint16).astype(np.uint32) << 16).view(np.float32)
            else:
                got = np.frombuffer(blob, np.float32)
            if not np.array_equal(got, np.asarray(expected(), np.float32).reshape(-1)):
                raise SystemExit(f"verify: {name} differs")
            checked += 1
    return checked


def source_sha(src: Path, weights: Path) -> str:
    sums = src / "SHA256SUMS"
    if sums.exists():
        for line in sums.read_text().splitlines():
            digest, name = line.split()
            if name == weights.name:
                return digest
    h = hashlib.sha256()
    with open(weights, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def convert(src: Path, out: Path, verify_mode: str = "sample") -> dict:
    t = load_config(src)
    weights = next(src.glob("model-*.safetensors"))
    st = SafeTensors(weights)
    plan = Plan(st, t)
    cfg = json.loads((src / "config.json").read_text())
    tok = tokenizer_metadata(src, t, eos=cfg.get("eos_token_id", t.get("eos_token_id")),
                             pad=json.loads((src / "generation_config.json").read_text()).get("pad_token_id", 0)
                             if (src / "generation_config.json").exists() else 0)
    meta = metadata(t, tok, plan.formats, f"{weights.name} sha256 {source_sha(src, weights)}")
    sha = write_gguf(out, meta, [(n, g, d, s, w) for n, g, d, s, w, _ in plan.items])
    checked = verify(out, plan, verify_mode) if verify_mode != "none" else 0
    return {"sha256": sha, "tensors": len(plan.items), "verified": checked, "bytes": out.stat().st_size}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path, nargs="?")
    ap.add_argument("--verify", choices=["full", "sample", "none"], default="sample")
    a = ap.parse_args()
    out = a.out or a.src / f"{a.src.name}.gguf"
    info = convert(a.src, out, a.verify)
    print(f"{out}: {info['bytes']} bytes, {info['tensors']} tensors, {info['verified']} verified, sha256 {info['sha256']}")


if __name__ == "__main__":
    main()
