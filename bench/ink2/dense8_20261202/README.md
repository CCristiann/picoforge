# Inkling 2: dense weights in 8 bits, quality and speed (2026-12-02)

First a measurement on the CPU, with no GPU run and nothing changed in the engine; then the opt-in
model that was built from it (below). Decode reads every
dense BF16 matrix once per token: 1.127 G weights, 2.69 GB per token as they are packed today (12.25
bits, without loss; the loop layers count three times). In 8 bits they would be about a third
smaller, and the model would be another model: a decision for the human, after numbers like these.

`quality8.py` runs the FP32 Python reference three times on the same tokens (teacher-forced): with
the original weights, and with every matrix that `ink2_pack` takes rounded to one of two 8-bit
formats. The embedding (a lookup) and the experts stay as they are. The text is the first 256 tokens
of two files written after the model's release, so it cannot have seen them: prose
(`bench/ink2/long_decode_20261202/README.md`) and code (`src/ink2_spec.c`), 255 scored positions each.

    tools/venv/bin/python -I bench/ink2/dense8_20261202/quality8.py OUT.json i8,mxfp8,f5o2 FILE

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

## The format that was built: f5o2

A third format was added after these two, for a reason that is not quality. In `f5o2` a block of 32
weights keeps its largest exponent in a byte, and a weight its sign, 2 bits of exponent distance and
5 mantissa bits (8.25 bits per weight; `src/ink2_f8.h`). Every value it can hold is an exact BF16
number. So the rounded matrices can be written back as BF16 weights, and the reference, the CPU
path, the prefill GEMMs and the decode matvec run the rounded model exactly as they run the
original: the oracle chain stays whole, and a kernel that reads the 8-bit codes is a lossless
packing of that model, checked bit for bit. A scaled int8 would have needed a new weight type in
every engine.

`formats.py`, relative squared error of the rounding on real matrices (6 of the layers' and 20000
rows of the unembedding): i8 3.0e-5, **f5o2 5.4e-5**, f6o1 and f7o0 6.5e-5, f4o3 1.8e-4, mxfp8 7.1e-4.

`f5o2.json`, the same two texts:

| | KL mean | KL p90 | KL max | top-1 | PPL (original -> changed) |
|---|---:|---:|---:|---:|---:|
| prose | 0.0066 | 0.015 | 0.12 | 98.0% | 15.45 -> 15.42 |
| code | 0.0061 | 0.018 | 0.12 | 96.5% | 6.53 -> 6.57 |

The same as i8 within what 255 positions can tell. (A squared error 24 times larger gave mxfp8 only
twice the KL, so KL here is not ruled by the size of the rounding alone. It is not noise either: two
engines on the same model are at KL 8e-11, `../kv16_20261202/floor.txt`.)

## A wider measurement, with the engine (`wide_a.json`, `wide_b.json`)

Once the engine ran both models, `quality_gpu.py` compared them on 6138 positions: the first 1024
tokens of six files written after the model's release, teacher-forced through the Metal decode, the
8-bit model against the original.

| file | KL mean | KL p99 | KL max | top-1 | PPL (original -> 8-bit) |
|---|---:|---:|---:|---:|---:|
| `docs/USAGE.md` (prose) | 0.0047 | 0.043 | 0.33 | 97.3% | 7.174 -> 7.165 |
| `bench/ink2/dspark_metal_20261130/README.md` (prose) | 0.0073 | 0.048 | 1.03 | 96.4% | 10.104 -> 10.035 |
| `src/ink2_spec.c` (C) | 0.0112 | 0.140 | 0.52 | 95.8% | 3.529 -> 3.567 |
| `src/ink2_dspark.c` (C) | 0.0040 | 0.063 | 0.15 | 98.5% | 1.679 -> 1.676 |
| `bench/ink2/lookup_20261202/sim_lookup.py` (Python) | 0.0104 | 0.098 | 0.33 | 97.1% | 4.145 -> 4.200 |
| `tests/test_ink2_f8.py` (Python) | 0.0072 | 0.114 | 0.27 | 97.8% | 2.360 -> 2.361 |
| **all 6138 positions** | **0.0075** | | | **97.1%** | **4.017 -> 4.027 (+0.25%)** |

The perplexity goes up in three files (by up to 1.3%, on code) and down in three. Over all of them
it is 0.25% higher. One position in 6138 has a KL over 1.

## Speed (`speed.txt`, one `.log` per run)

`PICOFORGE_INK2_DENSE8=1` rounds the 1.127 G weights at load; decode then reads their codes
(`ink2_matvec_f8`), prefill the rounded BF16 weights. MacBook Pro M5 Pro, AC power, one `pf` at a time
under the GPU lock and the guarded launcher (`../long_decode_20261202/run.py`); median GPU time of
the 63 single-token passes of each run. Alternating runs, not the 20-repetition protocol.

| | original | 8-bit, first kernel | 8-bit, kept kernel |
|---|---:|---:|---:|
| short prompt, GPU per token | 22.85, 22.82, 22.83 ms | 20.49, 20.47, 20.47, 20.48, 20.48 | **19.96, 19.95** |
| short prompt, pf's decode speed | 43.0-43.1 tok/s | 47.9-48.0 | **49.1** |
| 30726-token prompt | 32.10 ms (30.7 tok/s) | | **29.28 (33.7)** |
| prefill of the 30726 tokens | 486.6 tok/s | | 483.4 |

- About 2.9 ms less per token at a short context, the same after 31K tokens (one pair there).
- The bytes would allow about 3.5 ms: reading the codes costs arithmetic. The first kernel chose
  between two decodings with a `select`; the kept one computes every weight as an integer times a
  power of two, 0.52 ms less in 2 of 2 pairs.
- Memory: the process footprint is 6.1 GiB instead of 4.1, for the rounded BF16 copy that the
  prefill reads.

## Checks

- `tests/test_ink2_f8.py`: the C rounding against its numpy twin on every BF16 pattern, and both
  against the nearest value a block can hold. A planted change of the tie rule is caught.
- On the fixture (`TinyDense8Tests`, with `PICOFORGE_INK2_DENSE8=all`): the CPU path within 1e-4 of
  the rounded reference, Metal decode and prefill within 1e-4 of the CPU path. With the GPU reading
  the original weights instead, planted, the test fails (0.11).
- The kernel: the bits of `ink2_matvec8` on the rounded weights, for 1 to 8 tokens, on edge-case
  blocks and on the real matrices (`build/test_ink2_gpu_ops`). A planted wrong shift is caught.
- On the real weights (`RealDense8Tests`): G3 against the rounded reference 4.4e-5 in decode and
  4.2e-5 in prefill; logits and hidden states of the 8-bit kernel identical to the BF16 kernel on the
  rounded weights, also in groups of rows. The rounded model's logits differ from the original's by
  up to 1.10. `make test-ink2` and `make test-ink2-model` pass.

## Limits

The first measurement has 510 positions from two files; the wider one 6138 from six, all from this
repository (English prose, C, Python): no other language, no conversation. Sampled generations, long contexts and the agent's tool calls were not looked at. The DSpark drafter
reads the original unembedding: with the 8-bit model its drafts are still verified, and the two work
together (one code prompt, 300 greedy tokens, pf's own figures: 40.6 tok/s plain, 41.2 with drafts,
45.8 with the 8-bit weights, 46.2 and 47.2 with both), but how many drafts are accepted was not
counted. Saved states of the 8-bit model are kept apart from the original's.
