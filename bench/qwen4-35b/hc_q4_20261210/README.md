# Hyper-connection matrices in 4 bits, measured only (2026-12-10)

What the hyper-connection matrices would cost if they were stored the way the MLX 4-bit files of
Qwen4-35B store them (`mlx-community/Qwen4-35B-A3B-4bit`: mode "affine", 4 bits, groups of 64, the
HC matrices quantized like every other linear layer). The engine has no such format: this is a
measurement, not a change.

The FP32 oracle on the Qwen4-35B file with the F16 hyper-connection down and up matrices rounded as
`mlx.core.quantize` documents the affine mode (per group of 64: scale (max - min) / 15 and bias min,
both in BF16; codes round((x - min) / scale)), against the official BF16 logits of the quality corpus
of `../quality_20261205` (8 windows of 512 tokens, 4088 positions). Everything else is the file as it
is. `tools/eval/hc_q8_quality.py OUT q4-affine`; `report.json`, `windows/`.

| against BF16 | F16 HC (the file) | Q8_0 HC (the default) | 4-bit HC |
|---|---:|---:|---:|
| KL mean (95% CI) | 0.0760 (0.064, 0.091) | 0.0767 (0.065, 0.092) | 0.1527 (0.132, 0.180) |
| same top-1 | 87.72% | 87.57% | 83.10% |
| perplexity (BF16 10.30) | 10.46 | 10.47 | 10.85 |
| KL, prose / code | 0.1061 / 0.0459 | 0.1067 / 0.0466 | 0.2109 / 0.0945 |
| KL p99 / max | 0.71 / 4.23 | 0.77 / 2.61 | 1.33 / 7.60 |

On random weights of the same scale the relative error of the round trip is 0.55% for Q8_0 and
9.6% for 4 bits. In the model, 4-bit HC matrices alone double the KL of the whole file (whose
experts are already 4-bit): these small matrices mix the four residual streams at every layer, and
their error is not averaged away. Q8_0 stays the format for them.
