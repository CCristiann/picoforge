# MTP drafts scored on a prefix of the LM head (2026-12-10)

A draft is only a proposal: the verify pass keeps the main model's tokens. So the predictor does
not need to score the whole vocabulary to propose a token. It now scores the first 131,072 rows of
the LM head instead of all 248,320 (`PICOFORGE_MTP_VOCAB`, 0 = all rows). The low ids of the BPE
vocabulary are the common tokens; a token past the prefix is never proposed, and the output does
not change. On Qwen4-35B the LM head is 540 MB in Q8_0 and was read once per draft.

One run per cell, 128 tokens, greedy (`--temp 0 --no-think --mtp`), MacBook Pro M5 Pro 64 GB on AC,
lid shut with an external display. Not the 20-run protocol: A/B runs alternated by hand. `runs.csv`
has every cell; `ids_sha` is a hash of the generated ids: equal in every row of one prompt and
model, with and without the prefix, and equal to plain decoding without drafts.

| Qwen4-35B Q4, tok/s | all rows | 131,072 | 98,304 | 65,536 | 32,768 |
|---|---:|---:|---:|---:|---:|
| prose (story) | 51.8 | 53.2 | 53.7 | 54.2 | 51.1 |
| code (C) | 66.5 | 69.0 | 69.7 | 69.2 | 68.7 |
| Italian story | 52.3 | 53.5 | 53.8 | | |
| Chinese story | 47.6 | 49.4 | 48.5 | | |

| drafts accepted / proposed | all rows | 131,072 | 98,304 |
|---|---:|---:|---:|
| prose | 41/83 | 41/83 | 41/83 |
| code | 69/79 | 69/79 | 69/79 |
| Italian | 45/86 | 43/87 | 43/87 |
| Chinese | 19/52 | 20/52 | 8/27 |

98,304 rows are slightly faster on English but cut the Chinese drafts by more than half (63% of
the Chinese tokens generated have ids below 98,304, 97% below 131,072). 131,072 is the default.
The draft time per verify cycle on code fell from 4.73 to 3.54 ms.

Qwen3.8 Flash Next Q2, same prompts and settings, two alternated rounds:

| tok/s | all rows | 131,072 |
|---|---:|---:|
| prose | 33.5, 33.7 | 35.4, 35.2 |
| code | 38.5, 40.0 | 41.6, 41.5 |

Same tokens and the same accepted drafts (58/102 prose, 82/109 code).

Italian and Chinese prompts: `prompt-it.txt`, `prompt-zh.txt`; the English ones are those of
`../../compare/q2_20261210/prompts/`.
