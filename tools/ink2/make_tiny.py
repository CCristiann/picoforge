"""make_tiny.py — a minuscule checkpoint in the exact schema of the official Inkling 2 Mini.

Same tensor names, dtypes and layouts (interleaved w13, NVFP4 experts with per-expert amax, MXFP8
experts in the last layers, padded unembedding, split message queries), random values. Shapes:
hidden 64, 8 layers in attention-residual blocks of 2, loop 2..6 run twice, one full layer (5, by
Transformers' every-6th rule), 4/2 heads of 16, 8 experts top-2 of width 64, vocab 300 padded to 320.
Used by the converter tests now and by the module-level oracle checks later.

  python -I tools/ink2/make_tiny.py OUT_DIR [--seed N]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from st_reader import write_safetensors  # noqa: E402

H, L, BLOCK, HEADS, KV, HD, DREL, EXTENT, WINDOW = 64, 8, 2, 4, 2, 16, 4, 8, 8
E, TOPK, FFN, RANK, VOCAB, PADDED, TAPS = 8, 2, 64, 8, 300, 320, 4
LOOP = (2, 6, 2)
MXFP8_LAYERS = (6, 7)
FULL = [i for i in range(L) if (i + 1) % 6 == 0]
SPECIALS = ["<|content_xml|>", "<|content_invoke_tool_json|>", "<|unused|>", "<|endoftext|>", "<|message_user|>",
            "<|message_model|>", "<|message_system|>", "<|content_text|>", "<|end_message|>",
            "<|content_thinking|>", "<|content_model_end_sampling|>", "<|message_tool|>"]
REGEX = ("[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
         "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
         "|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+")


def bf16(rng, *shape, scale=0.1, center=0.0):
    """Random values around `center` that are exact in BF16 (low 16 bits cleared)."""
    x = (center + rng.standard_normal(shape) * scale).astype(np.float32)
    return (x.view(np.uint32) & 0xFFFF0000).view(np.float32)


def config() -> dict:
    text = {"model_type": "inkling2_loop_text", "model_max_length": 4096, "eos_token_id": VOCAB - 2, "hidden_size": H, "num_hidden_layers": L,
            "vocab_size": PADDED, "unpadded_vocab_size": VOCAB, "num_attention_heads": HEADS,
            "num_key_value_heads": KV, "head_dim": HD, "swa_num_attention_heads": HEADS,
            "swa_num_key_value_heads": KV, "swa_head_dim": HD, "d_rel": DREL, "rel_extent": EXTENT,
            "sliding_window_size": WINDOW, "q_bias": False, "o_bias": False, "log_scaling_n_floor": 16,
            "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-6, "use_value_norm_no_gamma": True,
            "qk_l2_clip_threshold": 4.0, "rel_l2_clip_threshold": 2.0,
            "local_layer_ids": [i for i in range(L) if i not in FULL], "sconv_kernel_size": TAPS,
            "final_logit_softcapping": 30.0, "n_layers_per_attn_res_block": BLOCK,
            "attn_res_normalize_values": True, "n_routed_experts": E, "num_experts_per_tok": TOPK,
            "n_shared_experts": 0, "intermediate_size": FFN, "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0,
            "route_scale": 8.0, "use_gate_bias": True,
            "loop_config": {"core_start": LOOP[0], "core_end": LOOP[1], "num_passes": LOOP[2], "gate_rank": RANK,
                            "is_varloop": False}}
    return {"model_type": "inkling2_loop", "eos_token_id": VOCAB - 2, "text_config": text, "mtp_config": MTP}


# The drafter, with the checkpoint's schema. Its visits: the inputs of applications 1, 4 and 8 of the
# 12 (6 starts the second pass, so it has no such input) and the final state.
MTP = {"hidden_size": H, "num_hidden_layers": 3, "num_attention_heads": HEADS, "num_key_value_heads": KV, "head_dim": HD,
       "intermediate_size": 128, "rms_norm_eps": 1e-6, "rope_theta": 1e4, "local_layer_ids": [0, 2], "sliding_window_size": 8,
       "q_bias": False, "o_bias": False, "block_size": 8, "markov_rank": 16, "markov_head_type": "rnn_hidden",
       "target_layer_ids": [1, 4, 8, 12]}


def drafter(rng) -> dict:
    n, ffn = MTP["markov_rank"], MTP["intermediate_size"]
    w = {"fuse_weight": bf16(rng, 4, 4, scale=0.5), "mask_embed": bf16(rng, H), "norm.weight": bf16(rng, H, center=1.0),
         "markov_head.dflare_norm.weight": bf16(rng, H, center=1.0), "markov_head.markov_w1.weight": bf16(rng, PADDED, n),
         "markov_head.rnn_proj.weight": bf16(rng, 3 * n, 2 * n + 2 * H), "markov_head.rnn_proj.bias": bf16(rng, 3 * n),
         "markov_head.hidden_out.weight": bf16(rng, H, n), "markov_head.hidden_out.bias": bf16(rng, H)}
    for i in range(MTP["num_hidden_layers"]):
        b, a = f"layers.{i}.", f"layers.{i}.self_attn."
        w |= {b + x + ".weight": bf16(rng, H, center=1.0) for x in ("dflare_norm", "input_layernorm", "post_attention_layernorm")}
        w |= {a + x + ".weight": bf16(rng, HD, center=1.0) for x in ("q_norm", "k_norm", "k_norm_ctx")}
        w |= {a + x + ".weight": bf16(rng, KV * HD, H) for x in ("k_proj", "v_proj", "k_proj_ctx", "v_proj_ctx")}
        w |= {a + "q_proj.weight": bf16(rng, HEADS * HD, H), a + "o_proj.weight": bf16(rng, H, HEADS * HD)}
        w |= {b + "mlp." + x + ".weight": bf16(rng, *s) for x, s in (("gate_proj", (ffn, H)), ("up_proj", (ffn, H)), ("down_proj", (H, ffn)))}
    return {k: ("BF16", v) for k, v in w.items()}


def tensors(rng) -> dict:
    t, p = {}, "model.llm."
    t[p + "embed.weight"] = ("BF16", bf16(rng, PADDED, H, scale=1.0))
    t[p + "embed_norm.weight"] = ("BF16", bf16(rng, H, center=1.0))
    t[p + "norm.weight"] = ("BF16", bf16(rng, H, center=1.0))
    t[p + "unembed.weight"] = ("BF16", bf16(rng, PADDED, H))
    t[p + "attn_res.output_query"] = ("F32", rng.standard_normal(H).astype(np.float32))
    n_loop = LOOP[1] - LOOP[0]
    t[p + "middle_cycle_cross_pass_queries"] = ("F32", rng.standard_normal((2 * n_loop, H)).astype(np.float32))
    t[p + "middle_cycle_cross_pass_kv_queries"] = ("F32", rng.standard_normal((2 * n_loop, H)).astype(np.float32))
    for i in range(L):
        full = i in FULL
        q = p + f"layers.{i}."
        if i > 0:
            t[p + f"attn_res.attn_queries.{i - 1}"] = ("F32", rng.standard_normal((3, H) if full else (H,)).astype(np.float32))
        t[p + f"attn_res.mlp_queries.{i}"] = ("F32", rng.standard_normal(H).astype(np.float32))
        a = q + "attn."
        t[a + "wq_du.weight"] = ("BF16", bf16(rng, HEADS * HD, H))
        t[a + "wk_dv.weight"] = ("BF16", bf16(rng, KV * HD, H))
        t[a + "wv_dv.weight"] = ("BF16", bf16(rng, KV * HD, H))
        t[a + "wo_ud.weight"] = ("BF16", bf16(rng, H, HEADS * HD))
        t[a + "gate_attn.weight"] = ("BF16", bf16(rng, HEADS * HD, H))
        t[a + "wr_du.weight"] = ("BF16", bf16(rng, HEADS * DREL, H))
        t[a + "rel_logits_proj.proj"] = ("BF16", bf16(rng, DREL, EXTENT))
        t[a + "q_l2_clip.scale"] = ("BF16", bf16(rng, HEADS, HD, center=1.0))
        t[a + "rel_l2_clip.scale"] = ("BF16", bf16(rng, HEADS, DREL, center=1.0))
        t[a + "attn_sink_proj.weight"] = ("BF16", bf16(rng, HEADS, H))
        if full:
            for kv in "kv":
                t[a + f"{kv}_sconv.static_w"] = ("BF16", bf16(rng, TAPS, KV * HD))
                t[a + f"{kv}_sconv.weight_proj"] = ("BF16", bf16(rng, KV * TAPS, H))
            for x in "qkv":
                t[q + f"{x}_input_norm.weight"] = ("BF16", bf16(rng, H, center=1.0))
        else:
            for kv in "kv":
                t[a + f"{kv}_sconv.weight"] = ("BF16", bf16(rng, KV * HD, 1, TAPS))
            t[q + "attn_norm.weight"] = ("BF16", bf16(rng, H, center=1.0))
        t[q + "attn_sconv.weight"] = ("BF16", bf16(rng, H, 1, TAPS))
        t[q + "mlp_sconv.weight"] = ("BF16", bf16(rng, H, 1, TAPS))
        t[q + "mlp_norm.weight"] = ("BF16", bf16(rng, H, center=1.0))
        t[q + "mlp.gate.weight"] = ("BF16", bf16(rng, E, H))
        t[q + "mlp.gate.bias"] = ("F32", (rng.standard_normal(E) * 0.01).astype(np.float32))
        if LOOP[0] <= i < LOOP[1]:
            for c in ("attn", "k", "v", "mlp"):
                t[q + f"controllers.{c}.down_weight"] = ("BF16", bf16(rng, RANK, 2 * H))
                t[q + f"controllers.{c}.forget_weight"] = ("BF16", bf16(rng, H, RANK))
                t[q + f"controllers.{c}.gain_weight"] = ("BF16", bf16(rng, H, RANK))
        for w, rows, cols in (("w13", 2 * FFN, H), ("w2", H, FFN)):
            m = q + f"mlp.experts.{w}_weight"
            if i in MXFP8_LAYERS:
                vals = rng.integers(0, 256, (E, rows, cols), dtype=np.uint8)
                vals[(vals & 0x7F) == 0x7F] = 0x38                       # no NaN codes
                t[m] = ("F8_E4M3", vals)
                t[m + "_scale"] = ("U8", rng.integers(108, 116, (E, rows, cols // 32), dtype=np.uint8))   # 2^-19..2^-12: weights below ~0.1, like real MXFP8 experts
            else:
                t[m] = ("U8", rng.integers(0, 256, (E, rows, cols // 2), dtype=np.uint8))
                t[m + "_scale"] = ("F8_E4M3", rng.integers(0x20, 0x48, (E, rows, cols // 16), dtype=np.uint8))
                t[m + "_amax"] = ("F32", rng.uniform(0.5, 4.0, E).astype(np.float32))
                t[m + "_outer_scale_denominator"] = ("F32", np.array([2688.0], dtype=np.float32))
    return t


def tokenizer() -> dict:
    # ids 0..255 are the bytes (GPT-2's printable alphabet), so any text encodes; then one word per merge
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    other = [b for b in range(256) if b not in printable]
    chars = {b: chr(b) for b in printable} | {b: chr(256 + k) for k, b in enumerate(other)}
    vocab = {chars[b]: b for b in range(256)} | {"t1": 256, "t10": 257}
    vocab |= {f"w{i}": i for i in range(258, VOCAB - len(SPECIALS))}
    added = [{"id": VOCAB - len(SPECIALS) + k, "content": s, "single_word": False, "lstrip": False, "rstrip": False,
              "normalized": False, "special": True} for k, s in enumerate(SPECIALS)]
    return {"model": {"type": "BPE", "vocab": vocab, "merges": [["t", "1"], ["t1", "0"]], "byte_fallback": False,
                      "ignore_merges": True},
            "added_tokens": added, "normalizer": None,
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": REGEX}, "behavior": "Isolated", "invert": False},
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]},
            "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True}}


def make_tiny(out: Path, seed: int = 0) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    (out / "config.json").write_text(json.dumps(config(), indent=1))
    (out / "generation_config.json").write_text(json.dumps({"eos_token_id": VOCAB - 2, "pad_token_id": VOCAB - 9}))
    (out / "tokenizer.json").write_text(json.dumps(tokenizer()))
    (out / "chat_template.jinja").write_text("{%- for m in messages -%}{{ m.content }}{%- endfor -%}")
    weights = tensors(rng)
    write_safetensors(out / "model-00001-of-00001.safetensors", weights)
    write_safetensors(out / "mtp.safetensors", drafter(np.random.default_rng(seed + 1)))     # the model's own values do not change
    index = {"metadata": {}, "weight_map": {name: "model-00001-of-00001.safetensors" for name in weights}}
    (out / "model.safetensors.index.json").write_text(json.dumps(index))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    make_tiny(a.out, a.seed)
    print(a.out)
