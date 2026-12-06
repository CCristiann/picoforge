# Design

picoforge is a single-model LLM inference engine for Apple Silicon, written in
C11 and Metal. It is deliberately narrow, one model family at a time with no ML
framework inside the engine, and small enough to be read end to end. Its
target is **Qwen3.8-Flash-Next** (a 48-layer mixture-of-experts model with a
Gated DeltaNet / gated-attention layout and multi-token prediction), run from
its quantised GGUF file.

The stages, with what is done and what is next, are listed below. An earlier
Qwen3 dense/MoE engine (Qwen3-0.6B and Qwen3-30B-A3B) was removed from the
tree and lives at the git tag `archive/pre-qwen38-focus`; its story is in
[`history.md`](history.md).

## Principles

Code comments refer to these by number.

1. **Correctness before speed.** A faster path with unexplained drift in
   attention, the K/V cache or the logits is not accepted. Every numerical
   component is validated against a reference before it is optimised.
2. **Chain of oracles.** An independent FP32 reference (`tools/oracle/`) is
   the reference for the C CPU path; the CPU path is the reference for the
   Metal kernels. A divergence is a bug until it is explained and documented.
   Fast kernels change the order of floating-point sums, so each gets a
   tolerance fixed from the measured error distribution.
3. **Small and readable.** Plain C11, Metal Shading Language for kernels,
   Objective-C only where Metal requires it. Few files, short functions,
   comments that explain why. No external dependencies in the engine; Python
   (NumPy, PyTorch, transformers) is used only under `tools/` and `tests/`.
4. **Every number is measured, never guessed.** Benchmarks follow
   [`BENCHMARKS.md`](BENCHMARKS.md): warm-up by time, 25 repetitions, median
   with p10/p90, thermal state recorded, raw CSV and plotting script committed
   under `bench/`. Test tolerances are calibrated on measured values.
5. **Read the model's metadata, never hardcode.** Every model dimension is
   parsed from the GGUF metadata at load time and printed as an architecture
   summary. A kernel specialised for today's shapes takes them as parameters
   and asserts them at load, so a sibling model with the same architecture
   needs a new configuration, not a rewrite.

## Stages

Each stage has a measurable exit and closes with its evidence under
`bench/qwen38/` and an entry in [`devlog.md`](devlog.md). The speed reference
is DwarfStar `fc80bd6` on the same file and machine.

| Stage | Content | State |
|---|---|---|
| R0 Measure | Capability probe, per-op GPU profile, bytes and dispatches per token, paired harness with DwarfStar | Done |
| R1 Decode | Cooperative quantised matvecs, fused MoE, leaner graph | Done: 0.62x short, 0.37x at 8K |
| R2 Terminal | `./picoforge` as a daily multi-turn chat with KV reuse; decode closer to DwarfStar | Done: 0.75x short, 0.72x at 8K |
| R3 Prefill | GEMM on simdgroup matrices and TensorOps, grouped experts, batched QSA | Done: 8K prompt 215 s -> 61.0 s (FP32), 37.6 s (half) |
| R4 MTP | Adaptive, cost-aware draft depth; multi-row verify | Done: 1.09-1.65x over plain decode, exact greedy |
| Decode II | Token split over 4 command buffers, fused shared-expert activation | Done: 0.78x (target 0.95x not met) |
| Decode III | Reordered-sum kernels under measured tolerances (router, HC tail, IQ2 gate+up, Q2_K down), shared expert overlapped | Done: 0.86x short, 0.86x at 8K |
| Decode IV | Q8_0 matvec lane map, RMS and HC_ADD folded into neighbouring kernels, one-dispatch GDN conv | Done: 0.92x short, 0.92x at 8K |
| Decode V | GDN prepare folded into the scan, router top-k with per-lane cache | Done: 33.09 -> 32.68 ms/token (A/B) |
| Decode VI | Doubling command-buffer cuts, HC tail with 16 simdgroups | Done: ~-0.8 ms/token (A/B); paired bench pending |
| Decode VII | MoE gate+up two rows per simdgroup, parallel down epilogue | Done: ~-0.7 ms/token (A/B) |
| R5 SSD streaming | Expert pool with parallel reads and event gates; the Q4 file on 64 GiB | Done: Q4 at ~18-19 tok/s with a warm pool |
| P3-P5 Long prefill | Chat-path overheads, GDN scan addressing, MoE tiles, split attention | Done: 8K prompt 46.2 s (FP32), 24.9 s (half) |
| R7 Quality | Q2 against Q4 on a frozen corpus | Done: KL 0.40, top-1 77%, PPL +8% |
| R6 Next generation | Qwen4 open weights (a 27B dense and smaller MoE models announced) | Prepared: the engine is named after the architecture (`qwen4_*`); no PLE, SiLU GDN gate and any layer order pass the oracle on synthetic checkpoints (CPU, GPU, CLI) and G3 on Q2 is unchanged. Qwen4-35B-A3B (2026-12-04; 40 layers, 256 experts top-8, `qwen4exp`): picoforge's own GGUF built from the official BF16 checkpoint in the layout the engine already runs (`tools/quant/qwen4_build.py`; converter equal bit for bit to llama.cpp's on 668 unquantized tensors; Q4 experts weighted by an imatrix, 63 GB), tokenizer profile (whole pre-tokens first, no NFC) equal to `tokenizers` on 619 texts, chat template rendered as Jinja does on 79 cases. The engine runs the file unchanged and passes G3 against an FP32 reference on the real weights (1.9e-6; `bench/qwen4-35b/g3_20261204`). First quick numbers (3 runs, not the protocol): decode 45 tok/s, 53 with MTP (same tokens), 8K prefill 16.2 s. Against the official BF16 weights (4088 positions): KL 0.076, same top-1 87.7%, perplexity 10.30 -> 10.46 (`bench/qwen4-35b/quality_20261205`). Chat, `pf-agent` and `pf-server` checked on the real file; the decode profile shows no operator slowed by the new shapes (169 GB/s, `bench/qwen4-35b/profile_20261205`). Protocol bench with Inkling 2 Mini on the same prompts (2026-12-06, `bench/compare/qwen4_inkling_20261206`): decode 48.1 tok/s, 63.2 on code with MTP, a 22 KB prompt read in 16.6 s, then 11.8 s with the n-gram rows read ahead (`bench/compare/qwen4_inkling_ngram_20261206`), 1.020 bits per byte against Inkling's 0.916. Dense 27B not started |
| Prefill gap | GDN prefill kernels restored, vector staging, FP32 GEMMs and attention on the Neural Accelerators (FP32 operands), grouped MoE occupancy, `--power` | Done: 8K prompt FP32 46.2 -> 26.9 s; decode 0.969x short, 0.935x at 8K |
| Agent and server | `pf-agent` in the terminal; `pf-server` with the OpenAI and Anthropic APIs for opencode, Claude Code, Pi ([SERVER.md](SERVER.md)) | Done on synthetic checkpoints: exact replay of the model's reply, graph checkpoints on disk; real opencode sessions on Q2 and on Inkling (2026-11-30, `bench/ink2/server_20261130`) |
| M1-M4 Own quants | Byte-identical IQ2_XXS/Q2_K encoders, an output-error lab, then code-ranked Q4 experts inside the Q2 (picoforge-only mixed layout, fast decode and grouped prefill paths, `tools/quant/build_mixed.py`) | Done: KL to Q4 on unseen code 0.288 -> 0.217 (5% of experts) / 0.167 (10%); decode -4% / -5..-8%; published as a patch on Hugging Face |
| R8 Closure | Final protocol benchmarks, the per-technique ladder, writeup | Next |
| L0-L1 Looped models (experimental) | Inkling 2 Mini (`inkling2_loop`: 24 layers, 6-17 run three times): byte-exact converter of the official NVFP4/MXFP8/BF16 weights, `loop_schedule` (layer applications, passes, cache slots), config, tokenizer, FP32 reference checked against Transformers | Done: reference within 1.9e-5 of Transformers on a tiny fixture (whole and cached); on the real weights "The capital of France is" -> " Paris", 81% next-token top-1 on a source file; tokenizer identical to tokenizers. L2 C CPU forward (token by token, a cache per layer application) matches the reference within 3.2e-5 on the fixture and passes G3 on the real weights (9.3e-5). L3 Metal decode passes G3 on the real weights (short goldens 4-9e-5; 1100 tokens 6.5e-4 against an FP64 golden, the FP32 reference drifts past the window). L4: pf, pf-agent and pf-server run Inkling (prompts equal to Transformers' template, tool calls, cache reuse; 17.5 tok/s decode before optimization). L5 prefill: 353 tok/s on 3.7K tokens (protocol bench), from ~16. L5 decode: 34.8 tok/s short, 32.2 after 3.7K tokens (bound from bandwidth: ~56 / ~51); the prefill G3 checks four positions. L6: a 14-token chat message after a pause prefills in 172 ms instead of 499 (GPU kept ready, smaller tiles); decode 36.7 -> 42.2 tok/s short in alternating A/B pairs, with the same bits (BF16 weights packed in 12.25 bits without loss, fewer stages in sequence), 20-run bench to do. L7 prefill: 365 -> 509 tok/s on 3.7K tokens, 1.36x at 24K, in alternating runs and with the same bits (attention scores formed once, operands read in place, expert tiles of mixed sizes, parallel convs; `bench/ink2/prefill_20261130`). L8 long contexts: 408 -> 487 tok/s at 24K, 519 -> 553 at 3.7K, with the same bits (values read in place, scores kept for as many keys as fit; `bench/ink2/long_context_20261130`). L9 DSpark on Metal: as many accepted drafts as the FP32 reference at all 4510 saved positions; speculation inside the decode step, with the same tokens: 1.10-1.56x decode on code, corrections, reasoning and an 11K-token prompt, 0.97-1.02x in chat and a story (greedy, 2 alternating pairs, the long prompt 1; the default since 2026-12-03 when the draft model is installed; `bench/ink2/dspark_metal_20261130`). L10 long-context decode: each key read once for the heads that share it and a wider merge, with the same bits: 24.1 -> 30.2 tok/s after 31K tokens, 16.9 -> 21.5 after 61K (`bench/ink2/long_decode_20261202`, `merge_20261202`). L11 8-bit dense weights, opt-in and another model (`PICOFORGE_INK2_DENSE8=1`): a rounding whose values stay BF16, so every engine runs the rounded model and G3 holds against its reference (4.4e-5); KL 0.0075, the same first token 97.1%, perplexity +0.25% on 6138 positions; decode 43.0 -> 49.1 tok/s (`bench/ink2/dense8_20261202`). Negative: drafts copied from the context (little over DSpark), a two-stage unembedding, float16 keys and values. Next: comparison with Qwen3.8 |

**Not goals:** vision, batched sessions, other
GPU backends. **Failures even if fast:** output outside the correctness gate,
unexplained drift, kernels copied from DwarfStar (it is the speed reference;
an adapted idea is cited with its pinned commit), numbers without the
protocol.

## Fresh APIs

The M5 Neural Accelerators are reached through Metal 4 tensor operations
(`MetalPerformancePrimitives`, TensorOps), which require an M5-family GPU and
macOS 26.2 or later. The API is young and its headers have been wrong in
detail; every assumption about it is compiled into a probe
(`tools/probe/`) and checked on the device before code depends on it. The
findings are recorded in the kernel comments and in [`devlog.md`](devlog.md).

## Reference machine

All published numbers come from one machine: MacBook Pro 14", Apple M5 Pro,
18-core CPU, 20-core GPU with a Neural Accelerator per core, 64 GB unified
memory, 307 GB/s memory bandwidth. Decode throughput is reported against that
bandwidth ceiling. Metal caps a single buffer at 41.75 GB on this machine,
which is why checkpoints larger than that run quantised.

## Repository layout

| path | contents |
|---|---|
| `src/` | the engine: `qwen4_*` (the model: CPU ops, Metal glue and `.metal` kernels, the run driver `qwen4_run.m` and its terminal chat `qwen4_repl.c`), `gguf*` and `gpu_weights.m` (the file and its GPU mapping), `common.c` |
| `src/pf*` | the commands around it: `pf.c` (pf, pf-bench), `pf_agent.c`, `pf_server.c`, and the modules they share (`pf_models`, `pf_session`, `pf_tools`, `pf_api`, ...) |
| `tools/oracle/` | independent reference implementations of the Qwen3.8 operators |
| `tools/synth/` | synthetic GGUF checkpoints for tests |
| `tools/eval/` | benchmark runners, grading and reports |
| `tools/probe/` | standalone Metal 4 API probes |
| `tools/microbench/` | the model-agnostic matmul and dispatch-cost benchmark |
| `tests/` | correctness harnesses (`make test-all`, `make test-qwen4`) |
| `bench/` | measured data by stage (`qwen38/`), microbenchmark CSVs, the Qwen3 archive |
| `docs/` | this file, the benchmark protocol, the development log, the project history, weight and corpus locks |

### Engine components

Comments in `src/` name the parts of the engine by letter. Each part has one owner; the graphs
compose them and never re-implement an operator.

| letter | part | files |
|---|---|---|
| A | text: tokenizer, chat template, GGUF config and weight roles | `qwen4_text.h`, `qwen4_tokenizer.c`, `qwen4_bpe.c`, `qwen4_chat.c`, `qwen4_config.c`, `qwen4_weights.c` |
| B | packed (quantized) matrix products, CPU and GPU | `qwen4_packed.h`, `qwen4_packed*.c/.m/.metal`, `qwen4_matvec.metal` |
| C | CPU primitives: norms, activations, conv, Gated DeltaNet, hyper-connections | `qwen4_ops.h`, `qwen4_base.c`, `qwen4_conv.c`, `qwen4_gdn.c`, `qwen4_recurrent*` |
| D | sparse attention with its indexer and K/V cache | `qwen4_attention*` |
| E | the n-gram (PLE) table read from the SSD | `qwen4_ngram*`, `qwen4_ple*` |
| F | MoE: routing, routed and shared experts | `qwen4_moe*` |
| G0 | the GPU session: one command, one completion, the ledger | `qwen4_gpu.h`, `qwen4_gpu.m` |
| G1 | the whole graph on the CPU (the reference path) | `qwen4_forward.h`, `qwen4_forward.c` |
| G2 | the whole graph on the GPU | `qwen4_forward_gpu.h`, `qwen4_forward_gpu.m` |

## Conventions

- Small commits, imperative subject lines, one logical change each.
- Model weights are never committed; their SHA256 sums are recorded in
  [`weights.lock`](weights.lock).
- Specs, plans and handoff notes live in the gitignored `notes/` folder and are
  not published; the public record is the devlog, this file and `bench/`.
- A negative result is committed with its measurement before the code is
  removed, so the comparison stays reproducible from history.
