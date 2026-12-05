# Qwen4-35B-A3B: 4-bit dense matrices and half-precision prefill (2026-12-05)

Two studies on `Qwen4-35B-A3B-Q4.gguf` (experts Q4_K / MXFP4, dense matrices Q8_0). Neither changes a
default: both are decisions for the human (principle 2).

## 1. Dense matrices in Q4_K instead of Q8_0: not kept

The dense matrices (attention, GDN, shared expert, output head) are 2.1 GB of the 3.4 GB read per token.
Quality was measured with the FP32 oracle on the R7 corpus (8 windows of 512 tokens, 4088 positions),
against the official BF16 weights. Each Q8_0 matrix was quantized again from BF16 to Q4_K (no importance
weights) and decoded. "body" keeps the output head in Q8_0, "all" quantizes it too.

| weights | KL vs BF16 (95% CI) | top-1 agreement | PPL (BF16 10.304) | KL prose / code |
|---|---|---|---|---|
| current file | 0.076 [0.064, 0.091] | 87.7% | 10.461 | 0.106 / 0.046 |
| dense Q4_K, head Q8_0 | 0.125 [0.108, 0.147] | 84.4% | 10.606 | 0.167 / 0.083 |
| everything Q4_K | 0.135 [0.117, 0.159] | 83.2% | 10.727 | 0.181 / 0.090 |

Speed, from the kernel microbench (`test_fast_kernels`, Q8_0 vs Q4_K on the same shapes): 2048x2048
33.6 -> 23.7 us, 10240x2048 57.5 -> 49.2 us, head 248320x2048 1824 -> 1166 us. Estimated on a whole token:
about +6% (head kept) or +10% (head too). No end-to-end run: no such file was built.

Reading: the KL grows by 65-78% for 6-10% of speed. Not pursued. An importance-weighted Q4_K would lose
less; untested.

## 2. Half-precision prefill (`--prefill-precision half`)

Speed, 8,191-token prompt, one process each (`prefill8k-*.runs.jsonl`): FP32 15.8-16.0 s (about 516 tok/s),
half 12.0-12.4 s (about 670 tok/s), 1.3x. The half run was stopped by the memory guard after its prefill
(a CPU oracle was running beside it), so its decode numbers are not valid.

Quality: same ids prefilled in half and in FP32, then teacher-forced FP32 decode in both; the logits of
the forced rows are compared (KL(fp32 || half)). `prosew` / `codew` are the four R7 windows of a stream
concatenated (1537 ids prefilled, 511 forced).

| case | prefill ids | rows | KL mean | KL p99 | KL max | same argmax | NLL FP32 | NLL half |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| prose8k | 8063 | 128 | 0.0186 | 0.145 | 0.229 | 99.2% | 2.380 | 2.382 |
| prose2k | 1920 | 128 | 0.0239 | 0.170 | 0.458 | 93.8% | 3.165 | 3.142 |
| prosew | 1537 | 511 | 0.0167 | 0.162 | 0.345 | 95.7% | 2.652 | 2.654 |
| codew | 1537 | 511 | 0.0087 | 0.123 | 0.312 | 96.3% | 1.259 | 1.269 |
| all | | 1278 | 0.0144 | | 0.458 | 96.1% | 2.119 | 2.122 |

The NLL of the true next token does not move (+0.003 nats over 1278 rows, both signs across cases): the
half prefill perturbs the distribution about a fifth as much as the quantization itself (KL 0.076) without
a measurable loss of accuracy. Argmax changes are near-ties except one (FP32 margin 1.57 in prose2k).
The output is not bit-identical to FP32. The human decided on these numbers (2026-12-05): half is the
default prefill precision for this model only (matched on `general.name`); `--prefill-precision fp32` or
`PICOFORGE_PREFILL_PRECISION=fp32` keeps the reference path, and the other models stay on FP32. With the
new default and no flag (`prefill8k-default.runs.jsonl`): 11.74 s, 698 tok/s, against 15.8-16.0 s.
