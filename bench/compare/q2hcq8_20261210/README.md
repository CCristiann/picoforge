# Qwen3.8 Q2 with the hyper-connection matrices in Q8_0, the new default (2026-12-10)

The protocol figures of Qwen3.8 Flash Next Q2 after its hyper-connection matrices became Q8_0 by
default (`PICOFORGE_HC_Q8`, quality in [`../../qwen38/hc_q8_20261210`](../../qwen38/hc_q8_20261210/README.md)).
Same prompts and method as [`decode8_20261210`](../decode8_20261210/README.md), the F16 figures of
the same day. MacBook Pro 14" M5 Pro 64 GB, macOS 27.2, AC power. Engine at `f87361e8`.

Median of 20 runs, with the 10th and 90th percentile in brackets.

| Qwen3.8 Flash Next Q2 | F16 HC (`decode8_20261210`) | Q8_0 HC |
|---|---:|---:|
| Decode, a story | 31.7 tok/s | 33.3 [33.1, 33.3] tok/s |
| Decode, a story, with drafts | 36.7 | 37.5 [37.2, 37.6] |
| Decode, C code | 31.6 | 33.1 [32.6, 33.3] |
| Decode, C code, with drafts | 43.5 | 48.0 [47.0, 48.3] |
| Decode, after a 22 KB prompt | 30.8 | 32.3 [31.8, 32.4] |
| Prefill, the 22 KB prompt (FP32) | 25.28 s | 25.03 s [24.96, 25.34], 7,394 tokens |

- The text was identical with and without drafts in every run; it differs from the F16 model's
  text, since the weights differ. The C code answer with Q8_0 matrices happens to accept more
  drafts, so its gain with drafts (+10%) is larger than the plain one (+5%).
- No thermal warning, and swap did not grow.

`tools/eval/compare_models.py run OUT --models q2`: 115 processes, 3 warm-ups and 20 measured runs
per cell, greedy, `--no-think`, 16,384 tokens of context. Files: [`runs.csv`](runs.csv),
[`summary.json`](summary.json), [`answers/`](answers/), [`prompts/`](prompts/).
