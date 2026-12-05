# Qwen4-35B-A3B: picoforge's Q4 file against the official BF16 weights (2026-12-05)

What the quantization costs. Reference: the official checkpoint, unquantized, through the FP32
graph oracle (`tools/oracle/qwen4_forward_real.py --bf16`, CPU, about 4 minutes per window).
Test: `models/Qwen4-35B-A3B-Q4/Qwen4-35B-A3B-Q4.gguf` (sha256 `0a8d6a6e...5a5493`: Q4_K/MXFP4
experts, Q8_0 dense, F16 hyper-connections) run by the engine, teacher-forced, which matches the
FP32 reference on the same weights within 1.9e-6 (`../g3_20261204`).

Corpus: the R7 windows (`docs/corpus.lock`, commit 33f6d86), the first 512 tokens of each of the
4 prose and 4 code windows: 4088 scored positions. Metrics and confidence intervals as in
`tools/eval/qwen4_r7_quality.py` (in `report.json` the keys `*4` are the BF16 reference and `*2`
the Q4 file; the names come from the Q2-against-Q4 study).

| | positions | KL mean (95% CI) | KL p50 / p90 / p99 | same top-1 | PPL BF16 | PPL Q4 | NLL change (95% CI) |
|---|---|---|---|---|---|---|---|
| prose | 2044 | 0.106 (0.094, 0.126) | 0.054 / 0.23 / 0.91 | 83.8% | 18.63 | 18.68 | +0.003 (-0.019, +0.025) |
| code  | 2044 | 0.046 (0.039, 0.055) | 0.014 / 0.12 / 0.44 | 91.7% | 5.70 | 5.86 | +0.027 (+0.009, +0.049) |
| all   | 4088 | 0.076 (0.064, 0.091) | 0.030 / 0.18 / 0.71 | 87.7% | 10.30 | 10.46 | +0.015 (-0.001, +0.031) |

72% of the positions where the top-1 token changes had the BF16 model's first two candidates
within 0.5 nats: near-ties. For scale, Flash-Next Q2 against its Q4 (`../../qwen38/r7_20261110`,
other model, 2048-token windows) had KL 0.51 / 0.29 and +10% perplexity on prose.

Limits: 512-token contexts only; the corpus is picoforge's own files, public before Qwen4's
release, so the absolute perplexities may flatter both; the differences do not depend on that.
The runs were made with the lid shut (external displays, AC, caffeinate; `QW4_ALLOW_LID_CLOSED=1`).

`ref.sh` and `engine.sh` are the two loops that produced the numbers.
