# Inkling 2: a few tokens at once, with the decode's bits (2026-11-30)

Verifying a block of drafts (`../dspark_20261130`) needs a pass over several tokens. The prefill
kernels can do it, but 4 tokens cost 5.0 plain ones and their sums differ from the decode's in the
last bits, so speculation could emit other tokens than plain decoding. `ink2_gpu_rows` runs 1 to 8
tokens with the decode kernels: the logits of every token, and the caches, are the bits that
`ink2_gpu_token` gives one token at a time.

- The packed dense weights are read once for all the tokens (`ink2_matvec12_2` to `_8`).
- Small unpacked matrices, the attention and the experts run once per token, together. A token's
  attention reads the keys up to its own position only. The experts are not shared yet.
- Norms and depth attention use the decode's threadgroup width, and the kernels that already treat
  each token alone stay the same.

MacBook Pro M5 Pro **on battery** (56 to 43%, no Low Power Mode), one engine at a time under the GPU
lock. These times compare runs of the same session, and are not benchmark figures.

## Same bits

Argmax, logits and the last token's hidden states after all 48 applications, against one token at a
time:

- Fixture: 77 tokens in groups of 1; 2; 3, 1, 4; 5; 6, 2; 7; 8; and 8, 1, 1, 5, 3. Also groups that
  follow a prefill block of 32 tokens, against single tokens after the same block.
- Real weights: the chat golden (23 tokens; groups of 2 and of 3, 1, 8), code (33; 5, 4) and the
  1100-token golden, past the window and its ring (4; 8, 1, 6, 3). These are part of
  `make test-ink2-model`, which passes. The kernels for 2 to 8 tokens are also checked alone, on
  edge cases and on real matrices.

The tests were checked with three mistakes made on purpose. Every token attending from the first
one's position, and two tokens sharing the memory of their attention parts, fail on the fixture.
Norms with the prefill's threadgroup width do not: the fixture's rows have 64 values, and both widths
give the same sums. On the real weights (chat golden, groups of 3, 1, 8) they change the logits, by
up to 3.1e-5, so that check needs the real sizes.

## Cost (`cost.csv`)

GPU medians over the code transcript of `../dspark_20261130`, after the first 5 groups: 35 groups of
each size, 33 of 7 tokens, 28 of 8. Each size ran twice, once in each order of sizes; the two runs
differ by 0.1 ms at most.

| tokens | prefill kernels | `ink2_gpu_rows` | in single tokens | per token |
|---:|---:|---:|---:|---:|
| 1 | 22.6 ms | 22.73 ms | 1.00 | 22.73 ms |
| 2 | 98.1 | 31.18 | 1.37 | 15.59 |
| 3 | 107.5 | 39.06 | 1.72 | 13.02 |
| 4 | 113.6 | 47.09 | 2.07 | 11.77 |
| 6 | 126.2 | 63.16 | 2.78 | 10.53 |
| 8 | 137.3 | 82.50 | 3.63 | 10.31 |

Up to 6 tokens each one adds 7.9-8.5 ms, which is close to the 8.05 ms one token's experts take (the
skip-a-kernel profile of `../l6_stages_20261130`). The rest adds almost nothing. For 4 tokens, the
dense weights and the other work fit the optimistic side of the cost model of `../dspark_20261130`.

## Single-token decode

`pf`, 200 tokens, 5 alternating pairs (`ab_single_token.csv`) against be8f158d: 41.8 and 41.7 tok/s,
GPU +0.07 ms (median of the pairs, +0.3%, not faster in any pair), same text. The old binary with the
new kernels is +0.03 ms (5 pairs; one pair was +1.3 ms), too little to tell from noise. Where the
rest comes from was not found.

## What it makes of DSpark (`speedup.py`)

The measured costs replace the verify part of the estimate. The drafter is still a guess (4.7 ms +
0.5 per draft, or 6.5 + 1.0). "Shared" is a projection: each distinct expert is read once, and its
cost follows the distinct experts measured in `../dspark_20261130` (T = 4: 48.9 -> 35.5 ms wall).
Speedup over plain decode with a confidence threshold of 0.7; each range covers K = 3 and 5 and both
drafter guesses:

| | as built | shared experts (projection) |
|---|---:|---:|
| code edit and text correction, answers | 1.59-1.93 | 2.06-2.93 |
| new code, answers | 1.34-1.45 | 1.71-2.00 |
| maths problem, reasoning | 1.21-1.34 | 1.55-1.78 |
| chat, reasoning and answers | 0.71-0.95 | 0.86-1.09 |

Each is a geometric mean over the generations of its kind; the script prints more (K = 3 without a
threshold, K = 7, the reasoning before code). **Still an estimate: nothing drafts or verifies yet.**

The rule set before building this was to stop if verifying cost more than the cautious model. That
model shares the experts, so only its other parts compare: for 4 tokens, its dense weights and the
rest of the pass cost 20.4 ms (15.9 in the optimistic model). Here the group takes 47.1 ms, or 14.9
ms without the 32.2 ms of four tokens' experts. Verification is cheap enough to go on.

## Next

1. Expert kernels that read each distinct expert once. The single-token down kernel has to place its
   sums by expert and not by slot, so its bits change: G3 and the FP64 routing check again.
2. Rollback of the caches after a rejected draft, then the drafter in Metal and the rule that turns
   it off.
