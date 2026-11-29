# Inkling 2 decode experts (2026-11-30)

Short prompt, 200 tokens, M5 Pro on AC power, order reversed at every pair, 15-18 s between runs, no
separate warm-up; 3, 4 and 7 pairs, not the 20-repetition protocol. `ab.csv` has every run. The base
is commit 5a1b6fa6, and the generated text is the same in every run. The base varied by about 5%
between runs (34.1-36.0 tok/s). macOS reported no thermal or performance warning. WindowServer and
renderer processes were using CPU at the time; that they caused the spread was not tested, so
differences are read pair by pair.

Skipping one kernel at a time before this work put the gate/up kernel at 5.0 ms and the down kernel
at 3.9 ms of a 27.4 ms token. Down reads a third of the expert bytes: about 157 GB/s, against 246.

| variant | result |
|---|---|
| **W, kept**: the k experts of a down row end to end over the 32 lanes | median of the paired GPU differences -0.54 ms, faster in 7 of 7 pairs; 35.9 vs 35.2 tok/s |
| W1: W plus V1 (round 2) | faster than the base in 4 of 4 pairs, GPU medians 27.27 vs 27.68 ms |
| V1, dropped: E4M3 and MXFP8 scales from the exponent bits instead of `exp2` | within noise: -0.40, -0.19, -0.17 ms in round 1, then -0.02, +0.11, +0.05, -0.01 ms in round 2 |
| V2, dropped: V1 plus E2M1 codes from a packed constant instead of the table | slower than V1 in 3 of 3 pairs (+0.83, +0.73, +0.70 ms GPU) |

V1 and V2 are in `V1.patch` and `V2.patch` (against 5a1b6fa6). They were written to keep the same
bits, but only the generated text was compared.

W changes the order of the sums. Decode of the 1100-token golden, one token at a time, with all the
router logits (48 applications, 1100 tokens) compared with the FP64 reference:

| decode kernels | logits, max of 16 positions | top-8 sets != FP64 | router logits error, median / p90 / p99 |
|---|---:|---:|---:|
| serial depth, old down | 6.12e-4 | 0 of 52800 | 1.05e-6 / 3.65e-6 / 2.89e-5 |
| parallel depth, old down (5a1b6fa6) | 4.33e-4 | 0 | 1.02e-6 / 2.83e-6 / 2.21e-5 |
| parallel depth, W | 3.49e-4 | 0 | 1.02e-6 / 3.02e-6 / 2.63e-5 |
