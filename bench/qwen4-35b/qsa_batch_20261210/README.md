# Sparse attention: an MTP verify runs the batched stages (2026-12-10)

A verify append (the current token and 1 to 3 drafts) went through the per-token loop of
`qw4d_layer_encode`: about 9 dispatches per row and attention layer, each behind a barrier. The
batched stages of R3.3 (one dispatch per stage for the whole append, the same inline bodies)
were used only from 32 tokens. They now run from 2 rows; the materialized attention, whose sums
differ, still starts at 32. A graph whose scratch is too small for an append (built for prefill
chunks of a few tokens) keeps the loop (`qw4d_layer_batched`).

**Bits.** Qwen4-35B, the C prompt, 128 tokens with drafts, `--logits`: the logits file with the
batched verify is bit-identical to the one with the per-token loop (127 decode rows). Both differ
from plain decoding without drafts by at most 2.7e-5 (argmax equal in every row): that was
already so before this change.

**Speed**, one run per cell in this order, two rounds (`runs.csv`), same tokens in every pair:

| tok/s, with drafts | loop | batched | loop | batched |
|---|---:|---:|---:|---:|
| Qwen4-35B, story | 54.22 | 55.75 | 54.17 | 55.01 |
| Qwen4-35B, C code | 68.11 | 70.26 | 68.05 | 70.62 |
| Qwen3.8 Q2, story | 35.26 | 35.74 | 35.26 | 35.77 |
| Qwen3.8 Q2, C code | 40.66 | 41.44 | 41.01 | 42.49 |

Profile of a 3-row verify before the change (Qwen4, code): 32.2 ms against 19.4 for one token, of
which the sparse attention core 2.79 ms against 1.35.
