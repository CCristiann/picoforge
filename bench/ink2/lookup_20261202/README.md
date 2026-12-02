# Inkling 2: would drafts copied from the context pay? (2026-12-02)

An offline replay, with no GPU run. When the model rewrites a file or quotes code, the next tokens
are often already in its context. A lookup draft takes the longest suffix of the context that
occurred before and proposes what followed it there. It costs nothing to make, and the passes that
verify it are the ones DSpark uses, so the tokens stay the same.

`sim_lookup.py` replays the saved generations of `../dspark_20261130` (12 of 224 tokens, `tNN.json`,
and 4 long ones, `longN.json`, split where the answer starts) with DSpark's acceptance at every
position (`aNN.json`, `alongN.json`). The accepted counts are exact, because the texts are what the
model emits. The times are a model: one token 24.4 ms, passes of 2 to 8 rows 33.0 to 85.0 ms, the
drafter 6.1 + 0.7 ms per draft (measured on 2026-12-01, `../dspark_metal_20261130`). For the six
greedy short texts the simulated DSpark is within 8% of the measured one.

    tools/venv/bin/python -I bench/ink2/lookup_20261202/sim_lookup.py

## Result (`results.txt`, tok/s)

"Gated" is the policy that never loses: a copy starts only after 8 matching tokens, drafts 2, 4 and
then 7 tokens while all are kept, and DSpark drafts the rest.

| | plain | DSpark auto | lookup alone, gated | DSpark + gated lookup | against DSpark |
|---|---:|---:|---:|---:|---:|
| code edit, the answer (491 tokens, greedy) | 41.0 | 77.0 | 88.4 | 88.1 | 1.14x |
| code edit, whole generation (934) | 41.0 | 57.0 | 57.1 | 60.4 | 1.06x |
| code edit sampled, whole (1000) | 41.0 | 55.4 | 61.6 | 62.0 | 1.12x |
| rewrite, the answer (83) | 41.0 | 70.2 | 78.6 | 84.7 | 1.21x |
| rewrite, whole (389) | 41.0 | 57.9 | 47.5 | 58.6 | 1.01x |
| chat, reasoning, new code (short texts) | 41.0 | 39.4-57.8 | 41.0-41.5 | 39.4-57.9 | 0.98-1.04x |

- In a copied answer 84-97% of the tokens come from lookup passes and almost every draft is kept
  (412 of 428). Against plain decoding that is 2.0-2.2x, as expected.
- **DSpark already gets most of it**: it reaches 70-77 tok/s on the same spans. Lookup adds 14-21%
  there and 1-12% over a whole generation, most of which is reasoning.
- **The ceiling is the pass, not the draft.** 8 rows in 85 ms are 94 tok/s, and the answers are at
  88. Each row more costs about 9 ms (its experts), so wider passes would end near 109 tok/s.
- Without the gate, a 3-token suffix drafts too often and takes passes from DSpark: reasoning falls
  from 57.8 to 51.4 tok/s.

## Limits

Four long texts from two tasks, and no real opencode session: tool calls and file rewrites there may
copy more. The pass costs come from a quiet Mac on one day. Nothing was built in the engine.
