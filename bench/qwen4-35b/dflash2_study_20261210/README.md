# A DFlash2 draft for Qwen4-35B, measured offline (2026-12-10)

Would a block draft beat Qwen4's own MTP layer in picoforge? The draft is
`RadixArk/Qwen4-35B-A3B-Dflash2` (revision `162f0a55`, Apache 2.0, 395M parameters in BF16,
SHA-256 `50dd263e...dc9d` in `models/Qwen4-35B-A3B-DFlash2-RadixArk`, not committed). Its model card
reports, with thinking on and 8-token verification, 4.9 tokens per verify on HumanEval and 3.0 on
MT-Bench. Nothing was built in the engine: this is a measurement to decide whether to.

## How it was measured

`tools/eval/dflash2_study.py` reimplements the draft in FP32 from the SGLang reference
(`python/sglang/srt/models/dflash.py` at `c19e9c7d`): context keys and values from the target's
hidden states at layers 19, 23, 27, 31 and 35; a block [anchor, mask x 7] through 5 causal layers
with grouped dynamic convolutions; the target LM head's top 16 per slot; a greedy walk over the
candidate lattice. It walks a greedy sequence the engine generated (`code.json`, `prose.json`,
`it.json`: chat ids with thinking off and 200 generated tokens; the story and C prompts of
`../../compare/q2_20261210/prompts/`, the Italian one of `../mtp_policy_20261210/`): at each step
the draft proposes 7 tokens, the accepted ones are the prefix equal to the sequence, and the step
emits them and the bonus token. The target's hidden states come from the FP32 oracle on the same
file.

**Which hidden state.** Qwen4 has four hyper-connection streams of 2048, and the draft reads one
2048-wide vector per layer. The SGLang code that captures it for Qwen4 is in a private fork, so six
candidates were tried on the C sequence. The attention input of the next layer (the hyper-connection
read of layer L + 1) gives 3.98 tokens per verify; the mean of the streams 3.02; this layer's
attention input 2.34; its FFN input 2.29; its FFN output 1.14. Attention inside the block: causal
3.98, bidirectional 3.75 (the config says causal).

## Result

| | tokens per verify, 7 proposals | first proposal accepted, DFlash2 | first proposal accepted, MTP |
|---|---:|---:|---:|
| C code | 3.98 | 72% | 87% (92/106) |
| Story | 1.87 | 54% | 62% (76/123) |
| Italian story | 1.60 | 41% | 50% (66/133) |

Accepted proposals per step, C code: 0 in 14 steps, 1 in 7, 2 in 4, 3 in 4, 4 in 6, 5 in 3, 6 in 1,
all 7 in 11 (`code-sim.json`). MTP: the engine with one draft per cycle on the same ids, the same
tokens as plain decoding (`*-mtp1.json`).

**In picoforge.** An n-row verify costs 1.30 / 1.69 / 2.10 decode tokens for 2 / 3 / 4 rows
(`../mtp_policy_20261210`). From 5 rows the matvecs read every dense matrix twice (two 4-row
tiles), and from 8 rows the GEMM takes over, whose sums differ from decode: a verify of 8 rows would
no longer guarantee the tokens of plain decoding. With at most 3 proposals per verify and one draft
pass at about 0.22 decode tokens, the best estimate over plain decoding is x1.21 on code, x1.02 on
the story and x0.93 in Italian, against x1.37 and x1.12 that MTP reaches today
(`../../compare/decode8_20261210`). Not built.

## Limits

- The hidden-state definition is inferred from the acceptance, not read from the capture code; a
  slightly different read (before or after a norm) could change the figures.
- FP32 reference against a BF16 draft; three sequences of 200 tokens; thinking off (the card's
  figures are with thinking on).
- What would change the answer: verify kernels with 8 rows per tile that keep decode's sums, so a
  long block costs less; or a draft whose first proposal is as good as MTP's.
