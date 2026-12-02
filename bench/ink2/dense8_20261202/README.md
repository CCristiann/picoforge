# Inkling 2: what would 8-bit dense weights cost in quality? (2026-12-02)

A first measurement on the CPU, with no GPU run and nothing changed in the engine. Decode reads every
dense BF16 matrix once per token: 1.127 G weights, 2.69 GB per token as they are packed today (12.25
bits, without loss; the loop layers count three times). In 8 bits they would be about a third
smaller, and the model would be another model: a decision for the human, after numbers like these.

`quality8.py` runs the FP32 Python reference three times on the same tokens (teacher-forced): with
the original weights, and with every matrix that `ink2_pack` takes rounded to one of two 8-bit
formats. The embedding (a lookup) and the experts stay as they are. The text is the first 256 tokens
of two files written after the model's release, so it cannot have seen them: prose
(`bench/ink2/long_decode_20261202/README.md`) and code (`src/ink2_spec.c`), 255 scored positions each.

    tools/venv/bin/python -I bench/ink2/dense8_20261202/quality8.py OUT.json FILE

- **i8**: blocks of 32 weights, a scale and 32 signed bytes (8.5 bits per weight, as GGUF Q8_0).
- **mxfp8**: blocks of 32, a power-of-two scale and 32 float8 E4M3 values (8.25 bits; the format of
  the model's own last expert layers). A float8 has 3 mantissa bits, so it rounds more coarsely.

## Result (`prose.json`, `code.json`)

KL is the information lost between the original model's distribution and the changed one's (0 if
equal); top-1 is how often both would pick the same token; PPL is the perplexity on the true text.

| | | KL mean | KL p90 | KL max | top-1 | PPL (original -> changed) |
|---|---|---:|---:|---:|---:|---:|
| prose | i8 | 0.0065 | 0.016 | 0.12 | 97.3% | 15.45 -> 15.40 |
| prose | mxfp8 | 0.0121 | 0.024 | 0.16 | 94.5% | 15.45 -> 15.59 |
| code | i8 | 0.0078 | 0.020 | 0.14 | 97.6% | 6.53 -> 6.50 |
| code | mxfp8 | 0.0105 | 0.031 | 0.18 | 95.7% | 6.53 -> 6.49 |

For scale: Qwen's Q2 against its Q4 measured KL 0.40, top-1 77% and PPL +8% (`../../qwen38/r7_20261110`).
Here i8 is about fifty times closer in KL, and its perplexity moves by under 0.5% in both directions,
which 255 positions cannot tell from zero. mxfp8 is a little worse on every count but one.

## What it would buy (an estimate, not a measurement)

At 8.5 bits the dense matrices are 1.87 GB per token instead of 2.69: 0.82 GB less. If an 8-bit
matvec reads as fast as today's packed one (about 253 GB/s), that is about 3.3 ms of a 23.3 ms
token: near 50 tok/s at a short context instead of 42. No such kernel exists for Inkling yet.

## Limits

510 positions from two files: enough to see that the change is small, not to give the perplexity
change a sign. Sampled generations, long contexts and the agent's tool calls were not looked at. The
rounding here is to nearest in each block; a real converter would do the same.
