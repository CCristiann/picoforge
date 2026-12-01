# Inkling 2: reading each distinct expert once for a group of tokens (2026-11-30, dropped)

`ink2_gpu_rows` (`../rows_20261130`) decodes 1 to 8 tokens at once. Each one adds about 8 ms, close
to its experts' cost, and consecutive tokens choose many of the same experts (4 tokens use about 19
distinct ones per layer application, not 32). Reading each distinct expert once was expected to cut
4 tokens from 48.9 to 35.5 ms of wall time (-27%). **It gives 0 to 4%**, for about 250 more lines, so
it was dropped. `shared_experts.patch` has the kernels, the host code and the tests (against
16c84269; `git apply --check` passes). MacBook Pro M5 Pro, one engine at a time under the GPU lock.
The first measurements ran on battery. By 14:49 the Mac was charging and Chrome was busy (CPU 63%
of a core), so times vary by up to about 1 ms between runs, sometimes more, and these are not
benchmark figures.

## What was built

- **Sorted slots.** In decode the router writes each token's experts in increasing id. The weights
  are still normalized in the order of the picks. Tokens decoded together then visit their experts
  in one common order, which the sums need.
- **`ink2_share`** lists the distinct experts of the group and who chose each one.
- **Shared kernels** unpack an expert's weights once and multiply them by the inputs of the tokens
  that chose it, with the single-token bits. In the down kernel, lane L takes the sub-blocks
  (k * units + j) % 32 = L of a token's slot k; a shuffle hands each product to that lane.

## Correctness: the same bits

Two kernel designs were tried. Random experts with the real row widths (NVFP4 and MXFP8, groups of
2 to 8 tokens) give the bits of one token at a time with both. The first design also passed the
fixture's tests of the whole forward pass, and its random-expert test caught four mistakes made on
purpose (no shuffle, the wrong direction, a different product order, wrong starts). Neither was
repeated with the second design.

With the first design, on the real weights:

- The groups give the bits of one token at a time, up to 1100 tokens. G3 passes (decode 2.44e-4 on
  the 1100-token golden, against 3.49e-4; prefill unchanged).
- Sorting the slots changes the order of the down sums, so the decode was compared with the FP64
  reference: **0 of 52800** top-8 sets differ, and the router logits error is 1.01e-6 / 2.72e-6 /
  2.21e-5 (median / p90 / p99). The smallest FP64 margin was 1.7e-7.

The second design, which the patch contains, has the same arithmetic but was not run through these
real-weight checks.

## Speed

**First design: slower.** N and the format were run-time values. GPU medians, two alternating
rounds, per-token against shared: 2 tokens 31.2 / 35.6 ms, 4 tokens 46.9 / 52.0, 8 tokens 85.9 /
87.0. Skipping one kernel at a time for 4 tokens gives this GPU time for the expert kernels:

| 4 tokens | per token | first design | second design |
|---|---:|---:|---:|
| gate/up | 18.5-19.1 ms | 17.9 | 14.9 |
| down | 11.1-12.1 ms | 18.8 | 16.5 |

(the per-token figures were measured twice). Reading only the distinct experts' bytes at ~255 GB/s
would take about 11.5 ms for gate/up and 6 for down, so the shared kernels spend their time
computing and not reading. The second design has a version of each kernel for every number of
tokens (1 to 8) and each format, chosen when it runs. It removes the integer divisions of the inner
loops and most of the run-time indexing.

**Second design: 0 to 4% faster than per token** (`cost.csv`: GPU 10th percentile of each run, then
the median of 3 alternating runs, on AC with Chrome busy):

| tokens | per token | shared | |
|---:|---:|---:|---:|
| 2 | 31.15 ms | 31.24 | 0% |
| 3 | 39.09 | 38.62 | -1% |
| 4 | 47.58 | 46.63 | -2% |
| 5 | 54.73 | 53.29 | -3% |
| 6 | 62.85 | 61.13 | -3% |
| 7 | 72.74 | 70.49 | -3% |
| 8 | 83.31 | 80.04 | -4% |

Paired differences (per token minus shared, 3 runs each) are positive for 5 to 8 tokens in every
run, but not for 2 and 4, where the sign changes. The runs at 7 and 8 tokens contain outliers.

## Why the projection was wrong

It assumed the experts' time follows the bytes they read. For one token that is close (255 GB/s in
gate/up, near the 279 of a synthetic matvec), and the shared kernels save most of those bytes. But
each choice still needs its own products (sharing 19 of 32 reads does not change them), and the
shared down kernel also moves results between lanes. Two changes that break the bits, timed on the
second design with 4 tokens (two runs each; the base was 47.03 ms):

| | GPU, 4 tokens |
|---|---:|
| no shuffle | 44.23 ms (-2.8) |
| the third turn of the lanes dropped (it holds 8 of 72 sub-blocks) | 44.25 ms (-2.8) |
| rotating instead of shuffling (right bits) | 47.50 ms (no gain) |

## Not tried: lanes by expert id

If the lane that takes a sub-block depended on the expert's id, with the same rule for one token
and for groups, there would be no shuffle, and the short third turn would spread over the lanes.
That changes the single-token kernel and its bits again. An A/B of that kernel on single-token decode
(`pf`, 200 tokens) does not settle it. By GPU medians, 5 pairs were +0.28 ms, from -0.30 to
+2.01. By the 10th percentile, 8 pairs were +0.21 ms, from -0.51 to +1.36. The old running-index
version of this kernel was 0.40 ms slower in all 5 pairs (`../l6_stages_20261130`). It needs a
quiet machine and many pairs. Plain decode must not pay for a gain that the text may never use.
