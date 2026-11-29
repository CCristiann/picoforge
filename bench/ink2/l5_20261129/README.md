# Inkling 2 Mini — L5 prefill on Metal (2026-11-29)

MacBook Pro 14" M5 Pro (20-core GPU, 64 GB), macOS 26, AC power, no other engine running.
Build: branch feat/loop-inkling2 at the commit of this directory. Weights: the picoforge GGUF of the
official checkpoint (docs/weights.lock, `733beceb…`). Command per run (tools/ink2/bench_prefill.py):
`pf -m inkling -p PROMPT -n 32 --effort 0 --no-think --seed 1` under tools/qwen4_gpu_lock.py; the
prompt is a one-line instruction plus the first 9000 bytes of src/qwen4_bpe.c (3668 tokens).
3 warm-up + 20 measured runs, `runs.csv`.

| | median | p10 | p90 |
|---|---:|---:|---:|
| prefill, 3668 tokens | 353.3 tok/s | 349.4 | 355.8 |
| decode after that prompt (32 tokens) | 10.5 tok/s | 10.5 | 10.5 |

## The steps (single A/B runs on the same prompt, alternating, AC unless noted)

| step | prefill tok/s |
|---|---:|
| one token at a time (decode kernels) | ~16 |
| blocks of 512: GEMMs and grouped experts on the Neural Accelerators, simple blocked attention (battery) | 147.6 |
| attention on the Neural Accelerators (two passes) | 146 -> 197 |
| dense GEMM in 64-token tiles, 4-wide loads | 199 -> 246.5 |
| blocks of 2048 tokens | 246 -> 306 |
| grouped experts stage x 4-wide (64-row expert tiles measured slower: 340) | 306 -> 354 |

Every step kept the real-weight G3 of the prefill (chat 5.6e-5; 1100 tokens 6.3e-4 against the FP64
golden) and the fixture test against the C path. All FP32 operands: the products are exact, the
dense GEMMs equal the CPU path bit for bit.

## Where the time goes now (skip one kernel family, single runs; 10.4 s per prompt)

Routed experts ~45% (about 60% of the FP32 matmul2d peak), attention ~25%, dense GEMMs ~23%
(about 50% of peak), depth/RMS/conv a few % each. The remaining large lever is half operands on the
Neural Accelerators, which changes rounding (opt-in in qwen4, with its own tolerance gate).
