# Inkling 2 decode: fewer stages in sequence (2026-11-30)

A layer application is a chain of small dispatches with a barrier between stages. These changes run
independent stages together or merge them. MacBook Pro M5 Pro, AC power; short prompt, 200 tokens,
pairs alternating in order, 10 s between runs (`ab.csv`; 5 and 6 pairs, not the 20-repetition
protocol). The base is 0f07a05d and the text is the same in every run.

| | tok/s | GPU per token | paired difference from the base |
|---|---:|---:|---|
| base (round 2) | 40.0 | 24.62 ms | |
| gates: the q, k and v message gates run together | 41.9 | 23.49 | -1.13 ms, faster in 6 of 6 (round 1: -1.15, 5 of 5) |
| full: gates, plus the merged stages below | **42.2** | 23.34 | -1.29 ms, faster in 6 of 6 |
| down: running indices instead of `n / units` in the expert down kernel (round 1) | 39.4 | 25.02 | +0.40 ms, slower in 5 of 5: dropped, `down_indices.patch` |

- **Gates.** A loop layer has four message gates (norms, a down projection, forget and gain
  projections, a mix). q, k and v used 18 stages one after the other; together they use 4, and the
  ffn gate uses 4 instead of 6. A decode step works on one token, so the three gates use three rows
  of the same scratch regions; prefill blocks run one gate at a time.
- **Merged.** A post conv also does the residual sum that follows it, and the layer writes its
  output over its input, so the copy at its end is gone. The copy of a residual source runs with the
  conv. The decode attention's merge also applies the output gate's sigmoid. Full against gates is
  -0.24, +0.29, -0.16, -0.15, -0.18 and -0.23 ms: about 0.17 ms, faster in 5 of 6. The 3 us per
  stage that the gates suggested (1.15 ms / 384 stages) had predicted 0.6, so it does not hold in
  general. The regions `new_h` and `a` are gone.

GPU time per decoded token before these changes (24.2 ms), from skipping one kernel at a time:
packed matvec 10.9, expert gate/up 4.8, expert down 3.2, depth 1.6, norms 1.1, attention 1.0, the
small BF16 matvecs 0.6, convs 0.5, router 0.4, the rest 0.8. The differences add up to 24.95 ms.

The results are the same bits as 0f07a05d on the real weights: argmax, logits and hidden states of
all 48 applications, for decode (5, 23, 33 and 1100 tokens) and for prefill (2, 14, 139, 600 and
1100 tokens, several block sizes). `make test-ink2-model` passes.
