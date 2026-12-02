# Inkling 2: keys and values in float16, a negative result (2026-12-02)

In a long context the decode attention reads every key and value of the full layers: 64 KB per
token of context in float32, and after `../long_decode_20261202` it reads them at about the speed of
the memory. Float16 would halve them. `PICOFORGE_INK2_KV16=1` was built to try it
(`kv16.patch`, commit b83c62ef on the branch `perf/ink2-kv16`; not in the engine):

- keys and values are rounded to float16 as they enter the cache, on the CPU path and on Metal. The
  cache stays float32 and holds the rounded values, so the prefill kernels do not change;
- a copy of the cache in 2 bytes a value holds the same numbers, and the decode attention of the
  full layers reads it (`ink2_attend_split_g16`): the bits of decode from the float32 cache;
- the reference rounds its keys and values the same way.

## Result

| | original | float16 keys and values |
|---|---:|---:|
| decode after 30726 tokens, GPU per token (`speed.txt`) | 32.12 ms (30.7 tok/s) | 29.88 (33.0) |
| decode after a short prompt | 22.83 ms | 22.83 |
| quality against the original, 3 files, 3069 positions (`quality.json`) | | KL 0.0016 / 0.0075 / 0.0049, the same first token 98.8% / 96.2% / 97.9%, PPL -0.2% / +0.2% / +0.2% |
| the engine against its own reference (`reference_check.txt`, 256 tokens) | KL 8e-11 (`floor.txt`) | KL 2.4e-4, logits up to 3.9 apart |

It is 7% faster at 31K tokens and nothing at a short context. It is dropped for two reasons.

1. **It moves the model as much as the 8-bit weights do**, for half their gain and only in long
   contexts. Rounding a key by one part in 4000 looked harmless; it is not here. The model clips its
   queries and keys at a norm of 22.6, so the scores are large and the attention sharp: the reference
   with float16 keys and values is at KL 0.0046 from the float32 one on 256 tokens of code, with the
   same first token 96.9% of the time. The engine did not add to that (`reference_check.txt`).
2. **It has no oracle.** Rounding is not continuous. Two engines whose keys differ in the last
   float32 bit round one of them to different float16 values, and from there they drift: the Metal
   decode is at 1.33e-3 from the float16 reference after 33 tokens (the G3 gate is 1e-3) and its
   logits are up to 3.9 away after 256. Without the rounding the CPU path and Metal are at KL 8e-11.
   The 8-bit weights do not have this problem: they are rounded once, the same for every engine.

What was exact: decode from the float16 copy against decode from the float32 cache holding the same
values, on the fixture and on the real weights (1100 tokens), also in groups of rows and through a
saved state; and without the variable the engine gives the bits it gave before.

## What it says about other ideas

- `floor.txt`: two engines that run the same model are at KL 8e-11 on 255 positions. So the KL of the
  8-bit weights (0.0075) is all theirs: this model has no noise floor that would explain it away.
- Any lossy storage of the keys and values will meet the same sharp attention. A format with more
  mantissa bits would cost less and save less.
