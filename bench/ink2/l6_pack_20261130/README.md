# Inkling 2 decode: BF16 weights in 12.25 bits, without loss (2026-11-30)

Decode reads ~5.5 GB per token and 3.65 GB of them are BF16 matrices (the loop layers count three
times). `src/ink2_pack.c` packs them at load, `ink2_matvec12` reads them; `src/ink2_pack.h` has the
layout. That exponents carry little information is DFloat11's observation (arXiv 2504.11651: ~30%
smaller, with Huffman codes). Here the codes have a fixed width, so that the GPU can load them
directly. MacBook Pro M5 Pro, AC power, one engine at a time under the GPU lock.

## The real weights

1.140 G dense weights (2.28 GB on disk), distance of a weight's exponent from the largest of its
block of 32:

| distance bits (largest code kept for exceptions) | weights that do not fit | blocks with one |
|---|---:|---:|
| 3 | 2.1% | 48.9% |
| 4 | 0.0083% (95147) | 0.27% |
| 5 | 2 weights | 2 blocks |

The format keeps no exception code, so a distance of 15 fits too and the real counts are lower (not
counted over all the weights). No weight is zero. A block with an exception is read from the BF16
weights, which stay in the file mapping for the prefill.

## The kernel alone (synthetic normal weights, 400000 x 2304, 25 alternating runs after 3 warm-ups)

| | GPU time, median (p10-p90) | bytes | GB/s |
|---|---:|---:|---:|
| `ink2_matvec8` | 6.64 ms (6.56-7.05) | 1.84 GB | 278 |
| `ink2_matvec12` | 5.05 ms (4.93-5.16) | 1.41 GB | 279 |

The results are the same bits. 0.13% of these blocks stay in BF16.

## In the engine

Short prompt, 200 tokens, 6 pairs alternating in order, 12 s between runs (`ab.csv`, BF16 from
`PICOFORGE_INK2_NO_PACK=1`): 36.7 -> **40.0 tok/s**, GPU 26.87 -> 24.60 ms per token. The paired
difference is -2.17 to -2.27 ms and the text is the same. 6 pairs, not the 20-repetition protocol.

98% of the dense bytes can be packed, 3.586 of 3.649 GB per token. Reading 0.840 GB less at 279 GB/s
would save 3.0 ms; the engine gains 2.26. Where the rest goes was not measured. Costs: GPU memory in
use 21.5 -> 23.1 GiB, load 0.1 -> 0.3 s with the file in the page cache (a cold load was not timed).
If the copy would take the total over 85% of the GPU budget, decode uses the BF16 weights.

## Same bits

- Real weights, packed against BF16: argmax, the last 16 rows of logits and the last position's
  hidden states after all 48 applications are identical on the chat (23 tokens), code (33) and
  1100-token goldens, decoded one token at a time.
- `tests/test_ink2_gpu_ops.m`: every weight unpacked on the CPU equals its BF16 bits, and
  `ink2_matvec12` gives `ink2_matvec8`'s bits. It checks edge cases (distances of 15 and 16, zeros,
  subnormals, infinities, NaN) and, with the real weights, some matrices of the layers it samples.
- `make test-ink2-model` passes with the errors unchanged.
