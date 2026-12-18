# Roadmap

Work is divided into stages. A stage has a measurable exit and closes with its evidence under
`bench/` and an entry in the [development log](devlog.md). This page lists each stage with one
result and one link. The reasoning and the intermediate steps are in the log.

Stage names are historical and appear in source comments and in `bench/` folder names, so they are
kept as they are. Qwen3.8 decode figures are for the Q2 file, after a short prompt and at an 8K
context. Figures marked A/B come from alternating pairs, not from the 20-run protocol
([Benchmarks](BENCHMARKS.md)).

## Open

| Item | State |
|:-|:-|
| R8 Closure | Final protocol benchmarks for every model, a per-technique ladder, a readability pass, the writeup. Next. |
| Qwen4 dense 27B | Not started. |
| Cheap long verifies | Kernels that serve a decode row and an 8-row verify on the matrix units, for the experts, the dense and the HC matrices; the Q8_0 prototype alone was slower at 1-3 rows. |
| Inkling in `pf-agent` | Saved sessions and compaction are missing. |
| Inkling protocol benchmarks | Decode and prefill figures of stages L5 to L10 are A/B pairs. The 20-run protocol covers only the comparison with Qwen4. |
| Mistral 5 Nano | Saved `pf-agent` sessions and compaction, fewer expert reads in the prefill (a third of its time), fewer expert gates, each expert read once per multi-row step, next-layer expert prefetch, protocol benchmarks. |

Not goals: image or audio input, batched sessions, GPU backends other than Metal.

## Qwen3.8 Flash Next

| Date | Stage | Content | Result | Evidence |
|:-|:-|:-|:-|:-|
| 2026-10-17 | R0 Measure | Capability probe, per-operation GPU profile, bytes and dispatches per token, paired harness | Baseline established | `bench/qwen38/r0_20261017` |
| 2026-10-19 | R1 Decode | Cooperative quantized matvecs, fused MoE, leaner graph | From about 1 to 20.7 tokens/s short, 11.7 at 8K | `bench/qwen38/r1_20261028` |
| 2026-10-28 | R2 Terminal | Multi-turn chat with state reuse; faster decode | 24.2 tokens/s short, 21.7 at 8K | `bench/qwen38/r2_20261030`, `terminal_20261101` |
| 2026-11-02 | R3 Prefill | GEMM on simdgroup matrices and TensorOps, grouped experts, batched attention | 8K prompt 215 s to 61.0 s (FP32), 37.6 s (half) | `bench/qwen38/r3_20261102` |
| 2026-11-03 | R4 MTP | Adaptive, cost-aware draft depth; multi-row verify | 1.09x to 1.65x over plain decode, same tokens | `bench/qwen38/r4_20261103` |
| 2026-11-05 | Decode II | A token split over 4 command buffers, fused shared-expert activation | 26.0 tokens/s short | `bench/qwen38/d1_20261105` |
| 2026-11-05 | R5 SSD streaming | Expert pool with parallel reads; the Q4 file on 64 GB | Q4 at 18 to 19 tokens/s with a warm pool | `bench/qwen38/r5_20261108` |
| 2026-11-08 | P3 to P5 Long prefill | Chat-path overheads, GDN scan addressing, MoE tiles, split attention | 8K prompt 46.2 s (FP32), 24.9 s (half) | `bench/qwen38/p5_20261109` |
| 2026-11-10 | R7 Quality | Q2 against Q4 on a frozen corpus | KL 0.40, top-1 77%, perplexity +8% | `bench/qwen38/r7_20261110` |
| 2026-11-10 | Decode III | Reordered-sum kernels under measured tolerances; shared expert overlapped | 28.3 tokens/s short, 27.6 at 8K | `bench/qwen38/d3_20261111` |
| 2026-11-11 | Decode IV | Q8_0 matvec lane map, norms folded into neighbouring kernels, one-dispatch GDN convolution | 30.0 tokens/s short, 29.5 at 8K | `bench/qwen38/d4_20261111` |
| 2026-11-11 | Decode V | GDN prepare folded into the scan, router top-k with a per-lane cache | 33.09 to 32.68 ms/token (A/B) | devlog |
| 2026-11-12 | Decode VI | Earlier command-buffer cuts, hyper-connection tail on 16 simdgroups | about 0.8 ms/token less (A/B) | devlog |
| 2026-11-12 | Decode VII | MoE gate and up with two rows per simdgroup, parallel down epilogue | about 0.7 ms/token less (A/B) | devlog |
| 2026-11-15 | Prefill gap | FP32 GEMMs and attention on the Neural Accelerators, grouped MoE occupancy, `--power` | 8K prompt 46.2 s to 26.9 s (FP32); decode 32.2 tokens/s short, 29.0 at 8K | `bench/qwen38/pg_20261115` |
| 2026-11-19 | Qwen4 preparation | Engine renamed after the architecture (`qwen4_*`); variants without n-gram table, with SiLU gate, with any layer order | Variants pass the reference on synthetic checkpoints; G3 on Q2 unchanged | devlog |
| 2026-11-24 | M1 to M4 Own quantization | Byte-identical IQ2_XXS and Q2_K encoders, an output-error lab, code-ranked 4-bit experts inside the Q2 | KL to Q4 on unseen code 0.288 to 0.217 (Code5), 0.167 (Code10); decode 4% to 8% slower | `bench/quant/m4_20261123` |
| 2026-12-10 | Protocol benchmark on the two-model prompts | Story, C code and a 22 KB prompt, with and without MTP drafts | Decode 32.0 tokens/s, 40.5 on code with drafts; 22 KB prompt in 24.9 s | `bench/compare/q2_20261210` |
| 2026-12-10 | Decode VIII (shared with Qwen4) | Cheaper MTP drafts and verifies | With drafts 33.9 to 36.7 tokens/s on a story, 40.5 to 43.5 on code; same tokens | `bench/compare/decode8_20261210` |
| 2026-12-10 | HC matrices in Q8_0, the default for Q2 | The Qwen4 HC pass and kernels; default for the Q2 file (decided after the quality measurement) | KL to Q4 0.4005 to 0.4007; decode 31.7 to 33.3 tokens/s, 43.5 to 48.0 on code with drafts | `bench/compare/q2hcq8_20261210` |

## Commands

| Date | Stage | Content | Result | Evidence |
|:-|:-|:-|:-|:-|
| 2026-11-19 | `pf-agent` | Coding agent in the terminal, saved sessions, file, shell and web tools | Works on Q2, Code5 and Qwen4 35B | devlog |
| 2026-11-25 | `pf-server` | OpenAI and Anthropic APIs, prompt cache, checkpoints on disk | Exact replay of the model's reply; real opencode sessions on Q2 and Inkling | `bench/ink2/server_20261130`, [Server](SERVER.md) |
| 2026-12-08 | `pf-server` | Qwen checkpoints written against an earlier one of the same conversation | Same tokens after a reload; 8 real checkpoints: about 13.1 GiB to 5.8 GiB (estimate) | `bench/pf-server/kv_delta_20261208` |

## Qwen4 35B A3B

Stage R6. The engine runs the model without model-specific code.

| Date | Step | Result | Evidence |
|:-|:-|:-|:-|
| 2026-12-04 | Own GGUF from the official BF16 checkpoint (`tools/quant/qwen4_build.py`) | Converter equal bit for bit to llama.cpp's on 668 unquantized tensors; 59 GiB file | `weights.lock` |
| 2026-12-04 | Tokenizer and chat template | Equal to `tokenizers` on 619 texts; equal to the Jinja template on 79 cases | `make test-qwen4-chat` |
| 2026-12-04 | G3 on the real weights | Within 1.9e-6 of the FP32 reference | `bench/qwen4-35b/g3_20261204` |
| 2026-12-05 | Quality against the official BF16 weights, 4088 positions | KL 0.076, same top-1 87.7%, perplexity 10.30 to 10.46 | `bench/qwen4-35b/quality_20261205` |
| 2026-12-05 | Decode profile | No operator slowed by the new shapes; 169 GB/s | `bench/qwen4-35b/profile_20261205` |
| 2026-12-05 | Half-precision prefill by default; 4-bit dense matrices rejected | 1.3x at 8K, neutral on quality | `bench/qwen4-35b/dense4_half_20261205` |
| 2026-12-06 | Protocol benchmark with Inkling on the same prompts | Decode 48.1 tokens/s, 63.2 on code with MTP; 1.020 bits per byte | `bench/compare/qwen4_inkling_20261206` |
| 2026-12-06 | N-gram rows read ahead | 22 KB prompt 16.6 s to 11.8 s | `bench/compare/qwen4_inkling_ngram_20261206` |
| 2026-12-10 | Decode VIII: drafts on a prefix of the LM head, policy costs measured again, batched verify attention, greedy ids from the GPU | With drafts 48.7 to 57.9 tokens/s on a story, 63.2 to 70.5 on code (plain 51.8; part of the change since 2026-12-06 is the n-gram read-ahead); same tokens | `bench/compare/decode8_20261210` |
| 2026-12-10 | HC matrices in Q8_0, the default | Rewritten at load into an overlay; fused Q8_0 HC kernels; default for this model (decided after the quality measurement) | KL to BF16 0.0760 to 0.0767; decode 51.8 to 54.0 tokens/s, 70.5 to 74.2 on code with drafts | `bench/compare/hcq8_20261210` |

## Inkling 2 Mini

Experimental. Stages L0 to L11.

| Date | Stage | Content | Result | Evidence |
|:-|:-|:-|:-|:-|
| 2026-11-25 | L0, L1 | Byte-exact converter, loop schedule, configuration, tokenizer, FP32 reference | Reference within 1.9e-5 of Transformers on a tiny fixture; tokenizer identical to `tokenizers` | devlog |
| 2026-11-26 | L2 | C forward on the CPU | G3 on the real weights: 9.3e-5 | devlog |
| 2026-11-26 | L3 | Metal decode | G3: 4e-5 to 9e-5 on short goldens, 6.5e-4 on 1100 tokens against an FP64 golden | devlog |
| 2026-11-26 | L4 | `pf`, `pf-agent`, `pf-server` | Prompts equal to the Transformers template; 17.5 tokens/s before optimization | devlog |
| 2026-11-29 | L5 | Block prefill, decode | Prefill 353 tokens/s on 3.7K tokens (from about 16); decode 34.8 tokens/s | `bench/ink2/l5_20261129`, `l5_decode_20261130` |
| 2026-11-30 | L6 | GPU kept ready, lossless 12.25-bit packing of BF16 weights | 14-token message 499 ms to 172 ms; decode 36.7 to 42.2 tokens/s, same bits (A/B) | `bench/ink2/l6_stages_20261130`, `l6_prefill_20261130` |
| 2026-11-30 | L7 | Prefill: scores formed once, operands read in place, mixed tile sizes | 365 to 509 tokens/s on 3.7K tokens, same bits (A/B) | `bench/ink2/prefill_20261130` |
| 2026-11-30 | L8 | Long contexts | 408 to 487 tokens/s at 24K, same bits (A/B) | `bench/ink2/long_context_20261130` |
| 2026-12-01 | L9 | DSpark on Metal, speculation inside the decode step | 1.10x to 1.56x on code and reasoning, 0.97x to 1.02x in chat, same tokens; default since 2026-12-03 | `bench/ink2/dspark_metal_20261130` |
| 2026-12-02 | L10 | Long-context decode: each key read once, wider merge | 24.1 to 30.2 tokens/s after 31K tokens, same bits | `bench/ink2/long_decode_20261202`, `merge_20261202` |
| 2026-12-02 | L11 | 8-bit dense weights, opt-in, a model change | Decode 43.0 to 49.1 tokens/s; KL 0.0075, same top-1 97.1%, perplexity +0.25% | `bench/ink2/dense8_20261202` |

## Mistral 5 Nano

Experimental. Stages N0 to N8, all on 2026-12-18; single runs, evidence in `bench/m5/bringup_20261218`
(N0-N5), `bench/m5/mtp_20261218` (N6), `bench/m5/server_20261218` (N7) and `bench/m5/prefill_20261218` (N8).

| Stage | Content | Result |
|:-|:-|:-|
| N0 | Converter by HTTP ranges, tokenizer, FP32 reference | MXFP4 experts bit-exact; tokenizer equal to Transformers on 10 texts; GGUF against the original weights: KL 0.0014, same top-1 98.4% |
| N1 | C forward on the CPU | G3: 1.8e-6 against the reference |
| N2 | Metal decode with the experts in an SSD pool | 1.7e-6 against the CPU path; 27 tokens/s with a 2048-expert pool |
| N3 | Prefill in commands of 128 tokens | 96 tokens/s on 1000 tokens (cold pool), 2.2e-6 against the CPU path |
| N4 | Sparse attention past 2048 positions on the GPU | 1.5e-6 against the CPU path at top_k 16; 3000-token prompt at 107 tokens/s |
| N5 | Expert kernels that share their inputs, pool filled at start | Experts 169 to 240 GB/s; decode 35.8 to 38.7 tokens/s; 26 GiB pool at normal memory pressure |
| N6 | MTP drafts: decode steps of 1-4 rows, the draft head, drafts per step chosen from measured costs | Same output, greedy and sampled; 600 tokens of code 36.5 to 49.8 tokens/s, a story 37.3 to 42.9 |
| N7 | `pf-server` and `pf-agent`: the v15 template with tools, checkpoints | 14 of 14 server checks (`bench/m5/server_20261218`); an agent task with three tools at 51 tokens/s |
| N8 | Prefill: the experts as grouped GEMMs, commands of 1024 tokens, a cyclic pool order | 4096 tokens 106 to 272 tokens/s, 12K 103 to 266; G3 1.6e-6; decode after a long prompt unchanged |

## Negative results

A negative result is committed with its measurement before the code is removed. The list is not
complete; the log has the others.

| Date | What was tried | Outcome | Evidence |
|:-|:-|:-|:-|
| 2026-11-15 | Qwen3.8: expert deduplication in the MTP verify | No gain; reverted | commit `0487d99`, devlog Prefill gap III |
| 2026-12-02 | Inkling: float16 keys and values | Rejected | `bench/ink2/kv16_20261202` |
| 2026-12-02 | Inkling: drafts copied from the context | Little over DSpark | `bench/ink2/lookup_20261202` |
| 2026-12-02 | Inkling: half-precision prefill operands | Measured before building; not built | `bench/ink2/prefill_half_20261202` |
| 2026-12-05 | Qwen4 35B: 4-bit dense matrices | Not kept | `bench/qwen4-35b/dense4_half_20261205` |
| 2026-12-10 | HC down with 2 or 4 rows per threadgroup sharing x and gain | Same bits, slower (52.8 to 51.9 and 51.0 tokens/s); reverted | commit `eb4ad55e` |
| 2026-12-10 | MTP policy: cautious prior for later drafts, exploration every 16 cycles | Lost on code (65.5 against 68.1 tokens/s) | `bench/qwen4-35b/mtp_policy_20261210` |
| 2026-12-10 | Qwen4 35B: DFlash2 block draft (RadixArk), offline | Estimated x1.21 on code against MTP's x1.37; not built | `bench/qwen4-35b/dflash2_study_20261210` |
| 2026-12-10 | Matvecs with 8 rows of x per threadgroup | Slower at every row count | commit `04324464` |
| 2026-12-10 | Q8_0 on simdgroup matrices for 1-8 rows (MMA prototype) | 8-row append -17%, decode -10%; removed | commits `e59e7c81`, `a43ddd71` |
| 2026-12-10 | One decode token's attention preparation in one dispatch | Same bits, speed within noise | commit `53129223` |
| 2026-12-10 | Qwen4 35B: HC matrices in 4 bits (MLX affine, groups of 64), measured only | KL to BF16 0.076 to 0.153, top-1 87.7 to 83.1%; not built | `bench/qwen4-35b/hc_q4_20261210` |
| 2026-12-10 | Q8_0 HC down kernel with 2 to 8 rows per threadgroup | Same bits, no gain (x and gain rereads hit the cache) | commit `e032aebd` |
| 2026-12-10 | Q8_0 HC down kernel with the dense Q8_0 lane map | G3 2.477e-6, no gain: a dispatch and its barrier cost about 6 us whatever they read | commit `98b2a9c4` |
| 2026-12-18 | Mistral 5 experts: MXFP4 decoded with integer arithmetic instead of a table | 105-131 GB/s against 169 GB/s; not kept | `bench/m5/bringup_20261218` |
| 2026-12-18 | Mistral 5: expert pool of 30-36 GiB | Memory pressure warn once full; default 26 GiB | `bench/m5/bringup_20261218` |
| 2026-12-18 | Mistral 5: multi-row matvec reading each token's input once per weight row; 4 weight rows per simdgroup | 4 rows 29.2 and 22.5 ms against 17.9 ms for one token's dense reads | `bench/m5/mtp_20261218` |
| 2026-12-18 | Mistral 5: 26 GiB pool with the MTP layer, filled at start | Once a 32 GiB footprint, pressure warn and a GPU stall; default 24 GiB | `bench/m5/mtp_20261218` |
| 2026-12-18 | Mistral 5: prefill commands of 256-1024 tokens with the LRU pool and the old expert kernels | 85-92 against 106 tokens/s: more misses, the experts still one row per simdgroup | `bench/m5/prefill_20261218` |
| 2026-12-18 | Mistral 5: the whole prompt in the cyclic pool order | Decode after it 26.5-29.3 against 33 tokens/s; the last 128 tokens now keep their experts | `bench/m5/prefill_20261218` |
| 2026-12-18 | Mistral 5: next-layer expert prefetch (the next router on the current streams, 66% right) | 31.9 against 33.9 tokens/s: wrong reads, an extra router read, the pool's lock held while reading | `bench/m5/prefetch_20261218`, commit `d96bc4f4` |
| 2026-12-18 | Mistral 5: other eviction orders for the decode (LFU, a hybrid), simulated on logged routes | 5.07-5.16% misses against LRU's 5.16% (the optimum 3.85%); not built | `bench/m5/prefetch_20261218` |
| 2026-12-18 | Mistral 5: expert reads split in 4-16 parallel parts | 0.50-0.55 ms per expert against 0.43 in one part per matrix | `bench/m5/prefetch_20261218` |
| 2026-12-18 | Mistral 5: prefill GEMMs on the Neural Accelerators (FP32 TensorOps; half operands; larger tiles) | FP32 10-12% faster per GEMM, about 6% of the prefill; half 21% on the dense part, a model change; not built | `bench/m5/prefill_nax_20261218`, commit `992176b9` |

## Before Qwen3.8

The Qwen3-0.6B and Qwen3-30B-A3B engine (Phases 0 to 4, July to October 2026) was removed from the
tree on 2026-11-05. It is at the git tag `archive/pre-qwen38-focus` and described in
[History](history.md).
