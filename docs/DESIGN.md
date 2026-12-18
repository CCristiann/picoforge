# Design

picoforge is an LLM inference engine for Apple Silicon in C11 and Metal. It has one implementation
per model architecture and no machine learning framework. This page describes the current structure
and the decisions behind it. Completed and open work is in the [Roadmap](ROADMAP.md); terms are in
the [Glossary](GLOSSARY.md).

## Scope

* Three engines: `qwen4` for the `qwen4exp` architecture (Qwen3.8 Flash Next, Qwen4 35B A3B),
  `ink2` for `inkling2_loop` (Inkling 2 Mini) and `m5` for `nemochonk` (Mistral 5 Nano).
  [Models](MODELS.md) describes each model.
* One process loads one model and serves one conversation at a time.
* One target machine family: Apple M5 with 64 GB.
* Not goals: image or audio input, batched sessions, GPU backends other than Metal, arbitrary GGUF
  files.

## Principles

Source comments cite these by number.

1. **Correctness before speed.** A faster path with unexplained drift in attention, the K/V cache,
   the recurrent state or the logits is not accepted. Every numerical component is validated against
   a reference before it is optimized.
2. **Chain of references.** An independent FP32 reference in Python checks the C path on the CPU,
   and the CPU path checks the Metal kernels. A difference is a bug until it is explained. A fast
   kernel may reorder FP32 sums within a tolerance measured on real logits. The end-to-end gate
   (logits within 1e-3 of the reference) is never widened. Speculative paths emit exactly the
   tokens of greedy decoding. A change to the weights is a model change and is measured as one.
   [Testing](TESTING.md) has the details.
3. **Small and readable.** C11, Metal Shading Language for kernels, Objective-C only where Metal
   requires it. Short functions, comments that say why. No external dependency in the engine.
   Python is used only under `tools/` and `tests/`.
4. **Every number is measured.** Benchmarks follow [the protocol](BENCHMARKS.md): warm-up, at least
   20 measured runs, median with p10 and p90, power and thermal state recorded, raw data under
   `bench/`. A negative result is committed with its measurement before the code is removed.
5. **Read the metadata, never hardcode.** Every model dimension is read from the GGUF file at load.
   A kernel specialized for a shape takes the shape as a parameter and asserts it at load.

## Layers

```text
pf   pf-bench   pf-agent   pf-server        commands            src/pf*.c
        |           |          |
      chat      pf_session, pf_tools,       conversation,       src/chat*, src/pf_*
                pf_api, pf_cache            tools, API, cache
        |           |          |
     qwen4 engine          ink2 engine      one per             src/qwen4_*, src/ink2_*
                                            architecture
        |                      |
   gguf reader, gpu_weights, common         file and GPU        src/gguf*, src/gpu_weights.m
                                            mapping
```

A command never calls a kernel. An engine never parses a command line or an HTTP request. `pf.c`
reads the architecture name from the GGUF header and starts the matching engine.

## Pipeline

1. **Load.** The configuration and the tokenizer are read from the GGUF metadata. The weights are
   mapped into memory and wrapped as Metal buffers without a copy. Metal limits one buffer to
   38.9 GiB on the reference machine, so larger files are mapped in several buffers.
2. **Format.** The conversation and any tool definitions are rendered with the model's chat
   template and tokenized.
3. **Prefill.** The prompt is processed in blocks (1024 tokens for Qwen, 2048 for Inkling). The
   large matrix products run on the Neural Accelerators through Metal 4 TensorOps.
4. **Decode.** One token per step. Kernels specialized for each weight format read the packed
   weights directly.
5. **Speculate.** A draft layer (Qwen's MTP) or a draft model (Inkling's DSpark) proposes several
   tokens. The main model verifies them in one pass.
6. **Reuse.** K/V caches and recurrent states stay in memory between turns. The agent saves
   sessions to disk. The server saves checkpoints, found again by token prefix.

Data read from the SSD during inference: Qwen's n-gram table always, and the routed experts of the
Qwen Q4 file and of Mistral 5 Nano, which are kept in a pool of recently used experts.

## Qwen4 engine

Source comments name the parts by letter. Each part has one owner. The graphs compose the parts and
never implement an operator again.

| Part | Content | Files |
|:-|:-|:-|
| A | Text: tokenizer, chat template, configuration, weight roles | `qwen4_text.h`, `qwen4_tokenizer.c`, `qwen4_bpe.c`, `qwen4_chat.c`, `qwen4_config.c`, `qwen4_weights.c` |
| B | Packed (quantized) matrix products, CPU and GPU | `qwen4_packed*`, `qwen4_matvec.metal` |
| C | CPU primitives: norms, activations, convolution, Gated DeltaNet, hyper-connections | `qwen4_ops.h`, `qwen4_base.c`, `qwen4_conv.c`, `qwen4_gdn.c`, `qwen4_recurrent*` |
| D | Sparse attention with its indexer and K/V cache | `qwen4_attention*` |
| E | N-gram table read from the SSD | `qwen4_ngram*`, `qwen4_ple*` |
| F | Mixture of experts: router, routed and shared experts, the streamed expert pool | `qwen4_moe*`, `qwen4_expert_pool*` |
| G0 | GPU session: one command, one completion | `qwen4_gpu.h`, `qwen4_gpu.m` |
| G1 | The whole graph on the CPU, the reference path | `qwen4_forward.c` |
| G2 | The whole graph on the GPU | `qwen4_forward_gpu.m` |
| Run | Driver, sampling, benchmark loop, terminal chat backend | `qwen4_run.m`, `qwen4_sample.c`, `qwen4_bench.c`, `qwen4_repl.c` |

## Ink2 engine

| Content | Files |
|:-|:-|
| Configuration read from the GGUF | `ink2_config.*` |
| Tokenizer | `ink2_tokenizer.*`, `ink2_unicode.*` |
| Order of layer applications in a looped model | `loop_schedule.*` |
| CPU math and CPU forward, the reference path | `ink2_ops.*`, `ink2_cpu.c`, `ink2_model.h` |
| Metal prefill and decode | `ink2_gpu.*`, `ink2_gpu_internal.h`, `ink2.metal` |
| Lossless 12.25-bit packing of BF16 weights | `ink2_pack.*` |
| 8-bit dense weights (opt-in model change) | `ink2_f8.*` |
| DSpark draft model, CPU and Metal | `ink2_dspark.*`, `ink2_dspark_gpu.*` |
| Speculation inside the decode step | `ink2_spec.*` |
| `pf` entry and terminal chat backend | `ink2_run.*` |

## M5 engine

| Content | Files |
|:-|:-|
| Configuration and weights from the GGUF | `m5_model.*` |
| Tokenizer (Tekken) | `m5_tokenizer.*`, with `ink2_unicode.*` and the BPE tables of `qwen4_bpe.c` |
| CPU forward, the reference path | `m5_cpu.c` |
| Metal decode and prefill, sparse attention, the expert gates | `m5_gpu.*`, `m5.metal` |
| Routed experts read from the SSD into a pool | `m5_pool.*` |
| Decoding with MTP drafts and the choice of how many | `m5_decode.*` |
| `pf` entry and terminal chat backend | `m5_run.*` |
| `pf-agent` and `pf-server` backend | `pf_m5.*` (`pf_backend.h`) |

A decode command stops once per MoE block on a shared event: the host reads the experts the GPU
chose, makes them resident in the pool and lets the command go on. The model's router reads the
streams of before the block's mixer, so the mixer and the shared expert run while the host works.

`pf-agent` and `pf-server` reach the engine through `pf_m5.c`, an implementation of
`pf_backend.h` (as `pf_ink.c` is for Inkling): it renders conversations in Mistral's v15 format,
turns the generated text into the canonical form the parsers read, and saves the state for
checkpoints (`m5_gpu_state_write`). Decoding with drafts is shared with `pf` (`m5_decode.*`).

The prefill runs commands of 1024 tokens. The routed experts of a command run as grouped GEMMs: the
host sorts the command's token-expert pairs by expert, and each threadgroup multiplies 32 rows of
one expert by up to 32 of its pairs on simdgroup matrices, decoding the MXFP4 weights once per
block. A command uses most of the 14,336 experts, more than the pool holds, and runs the layers in
order: so while more of the prompt follows, the experts of the layer just finished are evicted
first (with LRU, every command evicted what the next one needed first). The prompt's last 128
tokens run as a command of their own that keeps its experts, which leaves the pool with those of
the last tokens in every layer for the decode.

A decode step takes 1 to 4 token rows. Every kernel computes each row exactly as a one-row step does,
so a row's logits do not depend on the rows beside it: a token and its drafts decoded together give
the logits of decoding them one by one, bit for bit (`tests/m5_spec.c`). The recurrent state of each
Gated DeltaProduct block has four slots: a step leaves the state after each of its rows in a spare
slot, and dropping rejected drafts makes the slot of the last kept row the current one, with no copy.
The MTP layer drafts in a command of its own: it first adds to its key cache the pairs of the rows
kept since the last draft, then drafts up to three tokens, each from the one before. The step's
command is queued right behind it and reads the drafts where the draft command wrote them, so the GPU
does not wait for the host between the two (`m5_gpu_spec`).

## Shared modules

| Content | Files |
|:-|:-|
| GGUF decoding and load plan | `gguf.*`, `gguf_reader.c`, `gguf_plan.c` |
| Weights as Metal buffers | `gpu_weights.m` |
| Terminal chat, the same for every engine | `chat.h`, `chat_loop.c`, `chat_ui.c` |
| Model lookup by name | `pf_models.*` |
| One model and one conversation for the agent and the server | `pf_session.*`, `pf_ink.*` |
| Tools, web backend, terminal layout of the agent | `pf_tools.*`, `pf_web.*`, `pf_term.*` |
| HTTP, JSON, API formats, checkpoints of the server | `pf_http.*`, `pf_json.*`, `pf_api.*`, `pf_cache.*` |

## Decisions

| Decision | Reason |
|:-|:-|
| One implementation per architecture | Kernels are specialized for the weight formats and shapes of one model. A general runtime would hide the cost of each operation. |
| No framework in the engine | The purpose is to control and understand every operation. A framework is used only in the Python references. |
| Weights mapped, not copied | The model files are larger than memory. Mapping lets the system page in only what is read. |
| FP32 prefill by default for Qwen3.8 | Half precision changes the logits. It is the default only where it was measured neutral (Qwen4 35B). |
| Speculation must be exact | A draft changes the speed, never the tokens. This makes speculation safe to enable by default. |
| The server keeps one graph and saves checkpoints | Recurrent states cannot be rewound. A request that does not extend the current tokens restarts from the nearest saved state. |
| Saved states are keyed by a hash of the GGUF header | A state is valid only for the exact model file that produced it. |
| Run-time switches for exact kernels | A logit difference must be attributable to one kernel without rebuilding. |

## Metal 4 TensorOps

The Neural Accelerators are reached through Metal 4 tensor operations
(`MetalPerformancePrimitives`), which require an M5-family GPU and macOS 26.2 or later. The API is
recent and its headers have been wrong in detail. Every assumption about it is compiled into a
standalone probe (`tools/probe/`) and checked on the device before engine code depends on it. The
findings are recorded in the kernel comments and in the [development log](devlog.md).

## Reference machine

MacBook Pro 14", Apple M5 Pro: 18-core CPU, 20-core GPU with one Neural Accelerator per core,
64 GB of unified memory, 307 GB/s of memory bandwidth. Decode speed is reported against that
bandwidth. All published numbers come from this machine.

## Repository layout

| Path | Content |
|:-|:-|
| `src/` | Engines, shared modules and commands, as listed above |
| `tools/oracle/`, `tools/ink2/` | Reference implementations and the Inkling converters |
| `tools/quant/` | Quantization encoders and model builders |
| `tools/synth/` | Synthetic GGUF checkpoints for tests |
| `tools/eval/` | Benchmark runners and reports |
| `tools/probe/`, `tools/microbench/` | Metal API probes and the kernel microbenchmark |
| `tests/` | Test harnesses and fixtures |
| `bench/` | Measured data, one folder per model and run ([index](../bench/README.md)) |
| `docs/` | Documentation and the lock files for weights and corpus |

## Conventions

* Small commits with imperative subjects, one logical change each.
* Model weights are never committed. Their SHA-256 sums are in [`weights.lock`](weights.lock).
* Benchmark evidence is committed under `bench/` with the script that reduces it.
