# Qwen3.8 Flash Next Q2 with the hyper-connection matrices in Q8_0 (2026-12-10)

`PICOFORGE_HC_Q8=1` on Qwen3.8 rewrites its F16 hyper-connection down and up matrices in Q8_0 at
load, as it does by default on Qwen4-35B (`../../qwen4-35b/hc_q8_20261210`). Measured here before
any decision on the default; Qwen3.8 keeps F16 until then.

## Quality

The BF16 original does not fit in 64 GiB, so the reference is the Q4 file's teacher-forced logits
of R7 (`../r7_20261110`: 8 windows of 2048 tokens of the R7 corpus, 16,376 scored positions; the
logits kept in `build/quant/q4-ref`, the Q4 file since deleted). The Q2 file ran on the same tokens
twice per window, with F16 and with Q8_0 hyper-connections, through the guarded launcher
(`tools/eval/hc_q8_qwen38.py`; `f16/`, `q8/`: `report.json` and per-position `windows/`).

| against Q4 | F16 HC (today) | Q8_0 HC |
|---|---:|---:|
| KL mean (95% CI) | 0.4005 (0.367, 0.441) | 0.4007 (0.366, 0.441) |
| same top-1 | 77.04% | 76.73% |
| perplexity (Q4 6.503) | 7.039 | 7.041 |
| KL, prose / code | 0.5131 / 0.2880 | 0.5128 / 0.2887 |

The F16 run reproduces R7 (KL 0.4006, top-1 77.03%, perplexity 7.038 with the binary of
2026-11-10). The Q2 experts dominate the distance to Q4; Q8_0 hyper-connections add nothing that
the confidence interval can see.

## Speed

Single runs of 128 tokens, greedy (`--temp 0`), the lighthouse prompt, alternated (`speed.csv`),
MacBook Pro M5 Pro 64 GB on AC:

| tok/s | F16 HC | Q8_0 HC |
|---|---:|---:|
| no drafts | 30.22, 30.40 | 31.97, 32.13 |
| drafts (auto) | 39.94, 40.44 | 41.93, 42.20 |

With drafts the tokens equal plain decoding in each setting; the two settings give different
texts, as different weights do. Not the 20-run protocol.
