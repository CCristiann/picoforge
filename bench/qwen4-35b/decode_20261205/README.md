# Qwen4-35B-A3B decode: a cheaper MXFP4 dot (2026-12-05)

The routed experts' down matrices are MXFP4. Their kernel was limited by arithmetic, not by memory:
it built every weight's FP32 bits (about a dozen integer operations) before the multiply. Every
weight of a block is an E2M1 magnitude times the block's power of two, so the dot is that power of
two times a sum over a 16-entry table: the same products and additions in the same order, and a
power of two commutes with FP32 rounding. Blocks whose exponent is far from the ends of the range
take the new form; the others keep the old one. `make test-qwen4-fast-kernels` (99 tests, bit
comparisons with the oracle) passes unchanged.

Also: two shuffles instead of R in the multi-row dot, and no barrier between independent stages of
the decode attention (30 barriers fewer per token; about 2 µs each, so barriers are not what the
800 dispatches per token cost).

| | before | after |
|---|---|---|
| microbench, MXFP4 down 2048x512, 8 slots (median of 20, three times) | 38.6 µs | 27.3 µs |
| microbench, MXFP4 down 2560x640, 10 slots (Flash-Next's shape) | 74.9 µs | 54.6 µs |
| profile, `moe.down` per token (40 calls) | 1959 µs | 1399 µs |
| profile, GPU time per token | 20.10 ms | 19.57 ms |
| decode, no MTP, tok/s (3 runs after a warm-up, two alternated pairs) | 50.9 50.9 51.0 / 50.6 50.9 50.5 | 52.3 52.5 52.6 / 52.3 52.3 52.3 |
| decode with MTP, tok/s | 60.8 60.7 60.7 | 62.8 62.5 62.7 |

Same 128 token ids before and after, with and without MTP. One prompt (44 tokens, a chat question),
lid shut on AC under caffeinate; not the 20-repetition protocol. "Before" is the parent commit built
in a separate directory. The speed depends on the prompt: the first quick numbers of 2026-12-04
(45 and 53 tok/s) were taken on another one.

## Tried and not kept

- **Eight output rows per threadgroup in the down kernel** (four today): 38.6 -> 38.0 µs on the
  2048x512 MXFP4 shape before the new dot. The kernel was short of arithmetic, not of threads.
- **A factored Q4_K chunk dot** (`dl * sum(q x) - ml * sum(x)`, which changes rounding) for the
  fused gate+up: 41.9 -> 39.6 µs on 512x2048 at 8 slots (median of 20, three times). At 239 GB/s
  that kernel is already near the memory rate; 5% of one operator does not pay for a rounding
  change and its tolerance. Removed.
