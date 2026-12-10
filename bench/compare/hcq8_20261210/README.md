# Qwen4-35B with the hyper-connection matrices in Q8_0, the new default (2026-12-10)

The protocol figures of Qwen4-35B-A3B after the hyper-connection matrices became Q8_0 by default
(`PICOFORGE_HC_Q8`, quality in [`../../qwen4-35b/hc_q8_20261210`](../../qwen4-35b/hc_q8_20261210/README.md)).
Same prompts and method as [`decode8_20261210`](../decode8_20261210/README.md), the F16 figures of
the same day. MacBook Pro 14" M5 Pro 64 GB, macOS 27.2, AC power. Engine at `0ce3beae`.

Median of 20 runs, with the 10th and 90th percentile in brackets.

| Qwen4-35B-A3B Q4 | F16 HC (`decode8_20261210`) | Q8_0 HC |
|---|---:|---:|
| Decode, a story | 51.8 [51.7, 51.8] tok/s | 54.0 [52.8, 54.5] tok/s |
| Decode, a story, with drafts | 57.9 [57.8, 57.9] | 60.4 [59.4, 61.1] |
| Decode, C code | 51.5 [51.5, 51.6] | 53.7 [52.9, 54.3] |
| Decode, C code, with drafts | 70.5 [70.4, 70.5] | 74.2 [73.0, 74.6] |
| Decode, after a 22 KB prompt | 50.1 [50.1, 50.1] | 52.0 [49.9, 52.5] |
| Prefill, the 22 KB prompt | 11.78 s | 11.50 s [11.36, 11.70], 7,405 tokens |

- The text was identical with and without drafts in every run; it differs from the F16 model's
  text, since the weights differ.
- The spreads are wider than in `decode8_20261210`: part of the runs overlapped a cleanup of
  `build/` (file deletions) and one rebuild of the binaries from the same sources.
- No thermal warning, and swap did not grow.

`tools/eval/compare_models.py run OUT --models qwen4`: 115 processes, 3 warm-ups and 20 measured
runs per cell, greedy, `--no-think`, 16,384 tokens of context. Files: [`runs.csv`](runs.csv),
[`summary.json`](summary.json), [`answers/`](answers/), [`prompts/`](prompts/).
