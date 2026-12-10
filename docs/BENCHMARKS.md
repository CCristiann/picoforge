# Benchmarks

Every number in this repository is measured on one machine. This file defines
how, and its [Results](#results) section is the reference for the current figures:
other documents copy from it. Terms are in the [Glossary](GLOSSARY.md). Kernel timings and complete generation runs answer different questions,
so their timing boundaries are kept separate. Where the files live is
described in [`bench/README.md`](../bench/README.md). The protocols of the
removed Qwen3 engine are in [`history.md`](history.md).

## The machine

MacBook Pro 14", Apple **M5 Pro**: 18-core CPU, 20-core GPU with one Neural
Accelerator per core, 64 GB unified memory, **307 GB/s** memory bandwidth.
Metal reports a recommended working set of ~51.8 GiB and a single-buffer cap
of ~38.9 GiB. Each run records its OS, toolchain and power state.

Decode is memory-bound, so it is reported against the 307 GB/s ceiling. That
figure is the theoretical peak, not an achievable one: treat 80% of it as
excellent, and anything above it as a bug in the measurement. Prefill is
compute-bound and is reported in tokens/s and effective TFLOPS.

## Rules common to every measurement

- **Warm-up first, discarded.** The first dispatch of a pipeline pays for
  shader caches, page faults on fresh buffers and a GPU at idle clocks.
- **At least 20 measured repetitions**, reduced to the **median with p10 and
  p90**, never the mean. A mean lets one descheduled run dominate; the p10–p90
  spread says whether to trust the median. A baseline too slow for 20
  repetitions is measured with fewer, and the run is labelled a pilot.
- **Raw data committed** under `bench/`, with the script that reduces or plots
  it, so a reader can recheck every claim.
- **One GPU workload at a time**, on AC power, with the thermal state recorded
  (`pmset -g therm` before and after; `powermetrics` needs root and is optional).
- **Memory is not RSS.** `ru_maxrss` misses GPU-mapped weights. Runs record the
  physical footprint, Metal allocations, system memory pressure and swap growth.

## GPU kernels: the microbenchmark

`tools/microbench` measures the machine, not a model. Its CSVs are in
`bench/microbench/`.

- **0.5 s of warm-up per cell, by time, not count.** Five warm-up runs of a
  0.1 ms kernel are half a millisecond of work. A sweep warmed by count once
  measured M=1 at 154 µs for every kernel, with cells getting faster in the
  order they were measured: the GPU was leaving a low-power state. Warmed by
  time, the same cells read 33 µs.
- **25 measured runs**, median with p10/p90.
- **Buffers allocated and uploaded once**, outside the timed region.
  Otherwise the measurement is of the driver.
- **GPU timestamps, not wall clock.** `GPUStartTime` / `GPUEndTime` of the
  command buffer. Wall time around a submit also measures queueing and
  scheduling.
- **The dispatch floor is printed** with every run (an empty kernel, best of
  45, ~6 µs). Anything within a small multiple of it measures the command
  queue, not the work.

The same kernel and shape, measured two ways, shows why this matters:

| naive, M=1, N=1024, K=1024 | |
|---|---|
| single shot, fresh buffers | 8.0 GB/s |
| protocol above | 36.2 GB/s |

The first number is not a pessimistic version of the second: it measures
something else.

**What the sweeps cover.** All on `C[M,N] = A[M,K] · B[N,K]ᵀ`, A in FP32, B in
BF16 (or quantised), C in FP32:

- *batch-sweep*: M from 1 to 512 at N=3072, K=1024. This axis separates
  decode (M=1) from prefill.
- *width-at-M1*: N from 256 to 16384 at M=1, to tell bandwidth limits from
  too little work to fill the GPU.
- *square*: 128³ to 2048³, comparable with published numbers.
- *quant*: the same batch sweep for Q8/Q4 per-row and blocked kernels, with
  the BF16 TensorOps kernel as the baseline in the same file.
- *dispatch*: each command buffer holds `count` copies of one matmul, so GPU
  time / `count` is the cost of one more dispatch. Every tile-shape variant
  is checked against the reference first, with C poisoned with NaN so that a
  kernel that writes nothing cannot pass.

Each row reports median/p10/p90 seconds, GFLOP/s at `2·M·N·K` and effective
GB/s over the minimum traffic (`M·K·4 + N·K·2 + M·N·4`).

```sh
make microbench
./build/microbench --check                                   # kernels against a CPU reference
./build/microbench --matmul   bench/microbench/matmul_m5pro.csv
./build/microbench --quant    bench/microbench/matmul_quant_m5pro.csv
./build/microbench --dispatch bench/microbench/dispatch_m5pro.csv
./tools/venv/bin/python tools/plot_bench.py bench/microbench/matmul_m5pro.csv
```

## Generation

**Settings for Qwen3.8.** The Q2 GGUF file, 8,192 tokens of context,
1,024-token prefill chunks, greedy decoding, FP32 activations unless a
reduced-precision mode is named explicitly.

**Two frontiers.** A *short* prompt, and a *long* one of 8,063 prompt tokens.
Both are followed by 128 teacher-forced decode tokens. Forcing the IDs
removes any dependence on which tokens a build would choose, so two runs
measure the same work. One process per sample: ≥ 3 warm-ups, then 20
measured samples. Decode throughput is `(generated − 1) / decode_s`,
because the first token comes from prefill.

**`pf-bench`** (also `pf bench`). Runs 3 warm-ups and 20 repetitions of an ordinary run
inside one process and prints prefill tok/s, decode tok/s and TTFT as median
and p10/p90. `--bench-csv FILE` keeps the raw rows.

**Two models on the same prompts.** `tools/eval/compare_models.py` runs `pf` once per sample for
each model, 3 warm-ups and 20 measured samples per cell. The models alternate and the first one
changes every round. Their tokenizers differ, so every speed is also reported per character.
`tools/eval/compare_bits.py` scores the same text with both models in bits per byte, a quality
number that does not depend on the tokenizer.

**Profiles.** `--profile FILE.csv` splits the command buffer into one encoder per
operation. That changes the cost, so per-operation rows locate the bottleneck,
and the unsplit total remains the baseline.
`tools/eval/qwen4_profile_summary.py` reduces a profile.

**Quality.** Teacher-forced FP32 logits of two files on a frozen corpus, reduced
in FP64 by `tools/eval/qwen4_r7_quality.py`: KL, top-1 agreement and ΔNLL with
confidence intervals. The corpus window IDs are pinned in
[`corpus.lock`](corpus.lock).

**Safety.** Real runs go through `tools/qwen4_gpu_lock.py`: one process at a
time, waiting for the previous process's wired pages to be released. A
memory-pressure guard stops a child that pushes the system into swap. Mapping
the file again within ~1.5 s of an exit froze this Mac twice.

**Speculative paths** (MTP) must emit exactly the tokens of plain greedy
decoding, warm-ups included. A mismatch aborts the run and keeps the evidence.

## Results

All on the machine described above, on AC power. Each table names its method. A figure from
alternating pairs is not a protocol figure and is labelled.

| Model | Decode | Prefill | Method |
|:-|-:|-:|:-|
| Qwen3.8 Flash Next Q2 | 33.3 tok/s, 48.0 on code with drafts | 7,394 tokens in 25.0 s (FP32) | protocol, HC in Q8_0 |
| Qwen4 35B A3B Q4 | 54.0 tok/s, 74.2 on code with drafts | 7,405 tokens in 11.5 s | protocol, HC in Q8_0 |
| Inkling 2 Mini | 40.8 tok/s, 43.7 on code with drafts | 7,992 tokens in 15.6 s | protocol |

### Qwen3.8-Flash-Next

The Q2 file, 3 warm-ups and 20 measured runs, one process per sample
([`pg_20261115`](../bench/qwen38/pg_20261115/README.md)). Median [p10, p90].

| | |
|---|---:|
| Decode, short prompt | 32.2 [31.8, 32.2] tok/s |
| Decode, 8K context | 29.0 [28.9, 31.3] tok/s |
| Prefill, 8K prompt (FP32) | 26.9 s |

- The FP32 prefill runs its GEMMs and attention on the Neural Accelerators with FP32 operands; the
  GEMMs are bit-identical to the simdgroup path.
- Multi-token prediction: 1.09–1.65x over plain decode at R4, 1.12–1.38x after Decode VIII (the table below), token-identical.
- Q4 with experts streamed from the SSD: ~18–19 tok/s (it does not fit in 64 GB otherwise).
- Q2 against Q4 on an unseen corpus: KL 0.40, top-1 agreement 77%, perplexity +8%.

### Qwen3.8 and Qwen4-35B after Decode VIII

The prompts of the two-model benchmark below, one process per sample, 3 warm-ups and 20 measured
runs, the two models alternating ([`decode8_20261210`](../bench/compare/decode8_20261210/README.md)).
Median [p10, p90].

| | Qwen4-35B-A3B Q4 | Qwen3.8 Flash Next Q2 |
|---|---:|---:|
| Decode, a story | 51.8 [51.7, 51.8] tok/s | 31.7 [31.7, 31.7] tok/s |
| Decode, a story, with drafts | 57.9 [57.8, 57.9] tok/s | 36.7 [36.7, 36.7] tok/s |
| Decode, C code | 51.5 [51.5, 51.6] tok/s | 31.6 [31.5, 31.6] tok/s |
| Decode, C code, with drafts | 70.5 [70.4, 70.5] tok/s | 43.5 [43.4, 43.5] tok/s |
| Decode, after a 22 KB prompt | 50.1 [50.1, 50.1] tok/s | 30.8 [30.8, 30.9] tok/s |
| Prefill, the 22 KB prompt | 11.78 s [11.75, 11.83], 7,405 tokens | 25.28 s [25.22, 25.35], 7,394 tokens (FP32) |

Since the same day Qwen4-35B reads its hyper-connection matrices in Q8_0 by default (a model change
decided after its quality measurement, KL to BF16 0.0760 -> 0.0767): story 54.0 [52.8, 54.5], with
drafts 60.4; C code 53.7, with drafts 74.2 [73.0, 74.6]; after the 22 KB prompt 52.0; the prompt in
11.50 s ([`hcq8_20261210`](../bench/compare/hcq8_20261210/README.md)). Qwen3.8 Q2 followed the same
evening (KL to Q4 0.4005 -> 0.4007): story 33.3 [33.1, 33.3], with drafts 37.5; C code 33.1, with
drafts 48.0 [47.0, 48.3]; after the 22 KB prompt 32.3; the prompt in 25.03 s
([`q2hcq8_20261210`](../bench/compare/q2hcq8_20261210/README.md)).

Before the work, with drafts: Qwen3.8 33.9 on the story and 40.5 on code earlier the same night
([`q2_20261210`](../bench/compare/q2_20261210/README.md)), Qwen4 48.7 and 63.2 on 2026-12-06
(below; Qwen4's plain decode has gained since from the n-gram read-ahead). The text was identical
with and without drafts in every run.

### Qwen4-35B-A3B and Inkling 2 Mini on the same prompts

One process per sample, 3 warm-ups and 20 measured per cell, the two models alternating, greedy
decoding, 16,384 tokens of context
([`qwen4_inkling_20261206`](../bench/compare/qwen4_inkling_20261206/README.md)). Median [p10, p90].
The rows of the 22 KB prompt are a second measurement of the same evening, after Qwen4's n-gram rows
began to be read ahead ([`qwen4_inkling_ngram_20261206`](../bench/compare/qwen4_inkling_ngram_20261206/README.md)).

| | Qwen4-35B-A3B Q4 | Inkling 2 Mini |
|---|---:|---:|
| Decode, a story | 48.1 [47.7, 48.2] tok/s, 214 chars/s | 40.8 [40.8, 40.8] tok/s, 161 chars/s |
| Decode, a story, with drafts | 48.7 [46.2, 48.9] tok/s | 40.0 [39.7, 40.6] tok/s |
| Decode, C code | 48.2 [48.2, 48.4] tok/s, 142 chars/s | 40.3 [40.3, 40.4] tok/s, 138 chars/s |
| Decode, C code, with drafts | 63.2 [58.9, 63.4] tok/s | 43.7 [42.2, 44.4] tok/s |
| Decode, after a 22 KB prompt | 49.4 [43.6, 50.2] tok/s, 193 chars/s | 35.9 [32.1, 36.2] tok/s, 154 chars/s |
| Prefill, the 22 KB prompt | 11.8 s [11.5, 12.3], 7,405 tokens, 628 tok/s | 15.6 s [14.7, 18.3], 7,992 tokens, 512 tok/s |
| Bits per byte, 13.6 KB of prose and code | 1.020 | 0.916 |

- In the first measurement the prefill took 16.6 s [16.5, 16.6] for Qwen4 and 14.7 s [14.5, 14.9]
  for Inkling. 5.2 s of Qwen4's were n-gram rows read from the SSD one after the other; read ahead
  (`F_RDADVISE`), they take 0.35 s. The second session was noisier, and Inkling's code did not
  change between the two.
- The text was identical with and without drafts in every run.

### Inkling 2 Mini

Alternating pairs from the optimization steps, not the 20-run protocol; the section above has the
protocol figures. The rows below are without DSpark drafts (`PICOFORGE_INK2_DRAFT=0`).

| | | how it was measured |
|---|---:|---|
| Prefill, 3668 tokens | 553 tok/s | 6 pairs ([`long_context_20261130`](../bench/ink2/long_context_20261130/README.md)); 365 before [`prefill_20261130`](../bench/ink2/prefill_20261130/README.md) |
| Prefill, 24576 tokens | 487 tok/s | GPU time, 3 pairs, was 408 (the same evidence) |
| Decode, after 3668 tokens | 38.3 tok/s | the same 6 pairs |
| Decode, short prompt | 42.2 tok/s | 6 pairs ([`l6_stages_20261130`](../bench/ink2/l6_stages_20261130/README.md)) |
| Decode, after 15K / 31K / 61K tokens | 33.3 / 29.0 / 21.5 tok/s | one run each ([`long_decode_20261202`](../bench/ink2/long_decode_20261202/README.md)); they were 31.7 / 24.1 / 16.9 |
| Decode, after 31K tokens, wider merge | 30.2 tok/s | 3 pairs ([`merge_20261202`](../bench/ink2/merge_20261202/README.md)); it was 29.2 |
| Decode with 8-bit dense weights (`PICOFORGE_INK2_DENSE8=1`, another model) | 49.1 tok/s short, 33.7 after 31K tokens | 5 and 1 pairs ([`dense8_20261202`](../bench/ink2/dense8_20261202/README.md)); the original in the same runs: 43.0 and 30.7 |
| Prefill of a 14-token message, 3 s after the last | 171 ms | 5 pairs ([`prefill_20261130`](../bench/ink2/prefill_20261130/README.md)); it was 499 ms before [`l6_prefill_20261130`](../bench/ink2/l6_prefill_20261130/README.md) |

With DSpark at `auto`, the default since 2026-12-03 when `MODEL.dspark` is installed, greedy decode
is 1.1–1.6x faster on code, corrections, reasoning and a long prompt, and about the same in chat
and a story (0.97–1.02x): 2 pairs
([`dspark_metal_20261130`](../bench/ink2/dspark_metal_20261130/README.md)).
