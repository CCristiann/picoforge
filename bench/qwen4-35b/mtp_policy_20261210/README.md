# The MTP draft policy, measured again (2026-12-10)

The policy picks how many drafts to propose per cycle from measured costs and the running
acceptance of each draft position (R4, `src/qwen4_run.m`). Its costs dated from 2026-11-03 on
Qwen3.8, when one decode token was slower, and the drafts had just become cheaper (the LM-head
prefix, `../mtp_head_20261210`). One run per cell, 128 tokens, greedy, `--mtp`, the head prefix
on, MacBook Pro M5 Pro 64 GB on AC. Not the 20-run protocol. Every row of one prompt and model has
the same `ids_sha` (the same tokens). All rows: `runs.csv`.

**Costs**, an n-row verify (and the drafts) against one decode token, from the fixed-depth runs:

| | 2 rows | 3 rows | 4 rows | one draft | predictor kept aligned (k = 0) |
|---|---:|---:|---:|---:|---:|
| Qwen4-35B | 1.30 | 1.69 | 2.10 | 0.13 | 0.05 |
| Qwen3.8 Q2 | 1.29 | 1.73 | 2.18 | 0.10 | 0.04 |
| old defaults | 1.27 | 1.56 | 1.91 | 0.095 | 0.03 |

**Second-draft acceptance** (given the first was accepted): Qwen4 0.24 on prose, 0.56 on code;
Qwen3.8 0.86 on code; about 1.0 when counting.

**Policies**, tok/s:

| | old auto | fixed 1 | new (default) | old costs + floor |
|---|---:|---:|---:|---:|
| Qwen4, story | 52.8 | 55.8 | 54.2 | 53.5 |
| Qwen4, C code | 67.9 | 67.7 | 68.1 | 68.0 |
| Qwen4, Italian story | 52.9 | 54.7 | 53.6 | 52.6 |
| Qwen4, counting to 300 | 77.7 | 68.6 | 71.8 | 77.2 |
| Qwen4, Chinese story | 49.0 | 52.7 | 51.6 | 50.8 |
| Qwen3.8, story | 35.0 | 36.5 | 35.3 | 34.5 |
| Qwen3.8, C code | 40.2 | 41.0 | 40.6 | 40.0 |
| Qwen3.8, Italian story | 29.0 | 32.8 | 31.2 | 30.2 |
| Qwen3.8, counting to 300 | 49.6 | 43.6 | 49.9 | 49.5 |
| Qwen3.8, Chinese story | 32.2 | 34.3 | 33.9 | 31.1 |
| mean change against old auto | | +1.5% | +1.7% | +0.3% |

The new default uses the new costs and proposes at least one draft while the first draft is
accepted at least 25% of the time. With k = 0 the predictor is still kept aligned, and the
acceptance is learned only from a probe every 8 tokens, so a dip of the running average used to
stick: on the Qwen4 story the old policy chose k = 0 in 11 of 86 cycles. Fixed 1 is as good on
average but loses 12% when the text is predictable. Two variants were tried and not kept: a
cautious prior for later drafts (0.5) with one exploration cycle in 16 (Qwen4 code 65.5, counting
70.2), and the same without exploration, which never proposed a second draft.

Prompts: `prompt-it.txt`, `prompt-zh.txt`, `prompt-count.txt`, and the story and C prompts of
`../../compare/q2_20261210/prompts/`.
