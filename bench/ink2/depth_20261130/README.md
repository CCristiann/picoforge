# Inkling 2: the parallel depth kernel, decode only (2026-11-30)

`ink2_depth1` scores the depth-attention states in parallel, one simdgroup per state, in one pass
over each state; `ink2_depth_t` scores them in series. M5 Pro, AC power, one process at a time under
the GPU lock. `ab.csv` has every run of the two speed tests: short prompt, 200 greedy-seeded tokens,
order reversed at every pair, 18-20 s between runs, no separate warm-up. They are 5 and 3 pairs,
not the 20-repetition protocol. The generated text is the same in every run.

| test | serial | parallel |
|---|---:|---:|
| 5 pairs (parallel kernel also in the blocks) | 35.3 tok/s, GPU 27.94 ms | 36.2 tok/s, GPU 27.23 ms |
| 3 pairs (committed code, 512 threads) | 35.1, 28.12 ms | 36.0, 27.39 ms |

Threadgroup width of the parallel kernel (3 pairs): 256 35.8, **512 36.0**, 1024 35.9 tok/s. The
first round (34.6-35.7 tok/s) is slower than the other two and is kept in the medians.

## Why not in the prefill blocks

With the parallel kernel in the blocks the 1100-token G3 still passed (8.72e-4, serial 6.31e-4), but
that test checks only the last position. The golden keeps 16 positions; the model is causal, so each
is the last one of a prefix of the prompt (|engine - FP64| of the logits, blocks of 512):

| prefix | serial | parallel |
|---:|---:|---:|
| 1100 | 6.31e-4 | 8.72e-4 |
| 1095 | 6.05e-4 | **1.19e-3** |
| 1087 | 2.95e-4 | **1.57e-3** |
| 1085 | 1.33e-4 | **1.15e-3** |

Ten prefixes were run and the parallel kernel was worse in all ten, but they share their first 1085
tokens, so they are not ten independent samples. Block sizes from 128 to 1100 and the GEMM32 and
EXPERT64 knobs do not change a bit; SIMPLE_ATTN gives a second rounding, with the same result.

Cause: the router's top-8 choice is discrete. Router logits dumped after all 48 applications for
all 1100 tokens, against the same values of the FP64 reference (which reproduces the golden exactly):

| kernel | top-8 sets != FP64 (of 52800) | router logits error, median / p90 |
|---|---:|---:|
| serial | 0 | 8.17e-6 / 1.55e-5 |
| parallel | 3 | 8.24e-6 / 1.62e-5 |
| parallel, serial kernel's output formula (A) | 3 | 8.12e-6 / 1.49e-5 |
| parallel, per-component sums (B) | 16 | 8.15e-6 / 1.77e-5 |
| parallel, B + query dot on the scaled state (C) | 3 | 8.17e-6 / 1.54e-5 |
| parallel, A + B (D) | 3 | 8.15e-6 / 1.52e-5 |

The first flip of the parallel kernel is application 42 (layer 18), token 1041: FP64 picks expert 84
over 53 by 9.4e-5. The serial kernel keeps 84 by 2.7e-5; the parallel kernel and all four variants
pick 53, and two more flips at the same token follow. B also flips application 32, token 893, and its
logits error at 1100 is 3.1e-2 (8.5e-2 at 1095). The typical error is the same for all of them, so
this is sensitivity at a near tie rather than a general loss of precision. All five parallel versions
land on the same wrong side, so a small common bias at that token is not ruled out.

Decode uses the parallel kernel: its G3 checks all 16 kept positions, maximum 4.33e-4 (serial
6.12e-4). The blocks keep the serial kernel, and `test_prefill_long_prefixes` now gates the other
three positions of the table (6.06e-4, 2.95e-4, 1.32e-4 with the committed code).
