# Hyper-connection matrices in Q8_0 (2026-12-10)

`PICOFORGE_HC_Q8=1` rewrites the F16 hyper-connection down and up matrices of a `qwen4exp` file in
Q8_0 when it loads (168 matrices on Qwen4-35B: about 680 MB of F16 read per token become about
360 MB), into one shared buffer of the weight store. The inject vectors and the norms stay as they
are. A model change: off by default.

## Quality

The FP32 oracle on the Qwen4-35B file with these matrices rounded to Q8_0 (ggml's rule), against the
official BF16 logits of the quality corpus of `../quality_20261205` (8 windows of 512 tokens, 4088
positions; `tools/eval/hc_q8_quality.py`; `report.json`, `windows/`):

| against BF16 | the file (F16 hyper-connections) | hyper-connections in Q8_0 |
|---|---:|---:|
| KL mean (95% CI) | 0.0760 (0.064, 0.091) | 0.0767 (0.065, 0.092) |
| same top-1 | 87.72% | 87.57% |
| perplexity (BF16 10.30) | 10.46 | 10.47 |
| KL, prose / code | 0.1061 / 0.0459 | 0.1067 / 0.0466 |

**Engine against oracle.** With `PICOFORGE_HC_Q8=1`, the engine's logits on the G3 tokens are within
2.465e-6 (scaled) of the oracle with the same Q8_0 matrices, argmax 9/9.

## Speed

Single runs, 128 tokens, greedy, alternated (`runs.csv`), MacBook Pro M5 Pro 64 GB on AC:

| tok/s | F16 | Q8_0 |
|---|---:|---:|
| story, no drafts | 52.43, 51.41, 52.30, 51.60 | 54.62, 53.83, 53.64, 53.06 |
| C code, drafts | 71.86, 72.42 | 72.99, 74.00 |
| story, drafts | 55.27, 56.57 | 58.95, 59.31 |

Profile of one decode token: 19.43 -> 18.75 ms of GPU. The fused Q8_0 kernels (`qw4_hc_down_rms_q8`,
`qw4_hc_tail8_q8`) halve the bytes but run at 107-134 GB/s against 169-187 for the F16 ones: these
matrices are small, and their cost is more latency than bandwidth. With drafts the tokens equal plain
decoding with the same setting (ids `b116d4131720` story, `857467a44d12` code); they differ from the
F16 model's, as the model does. Not the 20-run protocol.
