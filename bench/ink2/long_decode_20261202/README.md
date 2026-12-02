# Inkling 2: decode in long contexts (2026-12-02)

Decode had been timed up to an 11K-token prompt. Here it is measured up to 61K, where an agent
works, and the attention kernel that the profile points at is changed, with the same bits.

MacBook Pro M5 Pro, 64 GB, AC power, lid closed with an external display (awake), other applications
open. One `pf` at a time under the GPU lock and the guarded launcher (`run.py`). Each run prefills a
prompt of repeated source text and decodes 64 tokens with `PICOFORGE_INK2_TIMING=1`; the figure is
the median GPU time of the 63 single-token passes (`show.py`; `before.txt`, `after.txt`, one `.log`
per run). One run per cell, or two where two figures are given: not the 20-repetition protocol.
"Before" is main at 0a968bec, or the new build with `PICOFORGE_INK2_NO_SHARED_KEYS=1` (the second
figure); "after" is 067dd524.

## Result

GPU ms per decoded token, and pf's tok/s:

| prompt tokens | before | after | |
|---:|---:|---:|---|
| 24 | 23.4 ms (42.0 tok/s) | 23.6 (41.8) | the same |
| 3987 | 26.9, 26.2 (36.1, 37.6) | 26.2 (37.6) | the same |
| 15342 | 32.6, 31.1 (30.4, 31.7) | **29.6 (33.3)** | 1.05x |
| 30726 | 41.9, 40.9 (23.4, 24.1) | **34.0 (29.0)** | 1.20x |
| 61378 | 58.3 (16.9) | **46.2 (21.5)** | 1.27x |

Prefill in the same runs: 544-557 tok/s at 4K, 511-523 at 15K, 446-467 at 31K, 350-367 at 61K (the
first prompts past 24576 tokens through the whole engine).

## What was slow

Before, a token cost about 0.57 ms more for every 1000 tokens of context. A profile at 31K
(`profile_before.txt`, one command buffer per stage) put 16.7 ms of a 42.0 ms token in
`ink2_attend_split` and 1.9 in `ink2_attend_merge`, against 0.7 and 0.3 at a short context: the
attention was 44% of the token, and everything else had not moved.

Only the 8 applications of the full layers (5, 11 and 17 three times each, 23) read the whole
context: their keys and values are 64 KB per token of context in FP32, 1.97 GB at 31K, about 7 ms at
the 279 GB/s a matvec reaches. The kernel took 2.4 times that. It ran one threadgroup per head and
split, and the model's 24 heads share 8 key groups: every key and value row was loaded three times.

## The change

`ink2_attend_split_g` runs one threadgroup per key group and split. A lane loads a row once and runs
the group's three dot products and online softmaxes on it. For each head the operations and their
order are those of the old kernel. The cost per 1000 tokens of context is now about 0.29 ms, 213
GB/s for the bytes that have to be read. Up to 4K tokens nothing changes: there the kernel is not
bound by its reads.

## Same bits

- `compare_builds` (the old `ink2_forward` and library against the new): argmax, logits and the
  hidden states of all 48 applications are identical for decode (5, 23, 33 and 1100 tokens) and
  prefill (2, 14, 139, 600, 1100 tokens).
- A 15342-token prompt and 64 sampled tokens (seed 1, temperature 1): the same token ids with the
  old and the new kernel. The generated text of the other runs was empty (reasoning hidden) and
  proves nothing.
- `make test-ink2` and `make test-ink2-model` pass (G3 13 of 13, server 7, chat 1). With the wrong
  head's query planted in the new kernel, `make test-ink2` fails (the fixture has 4 heads on 2 key
  groups).

## Left

- **Negative: the merge kernel.** `ink2_attend_merge` computed each split's weight again for every
  dimension, and its stage was 1.9 ms of the profiled token at 31K. With the weight computed once
  per split (`merge_weights.patch`, the same bits on the real weights) nothing changes: 33.64 and
  33.52 ms per token before, 34.48 and 33.45 after, in two pairs run in the order old, new, new, old
  (`merge.txt`). The exponentials were not the cost, and where that stage's time goes is not known.
  Dropped.
- The reads are now close to the memory's speed, so what is left is their size. Keys and values in
  16 bits would halve them (about 4.5 ms at 31K, 9 at 61K), and change the results: to measure
  first, and the human's decision.
- No pass of several rows (DSpark) was timed in a long context.
