# DSpark on Inkling 2 Mini: is it worth a Metal version? (2026-11-30)

DSpark is the checkpoint's drafter (`mtp.safetensors`, 0.64 GB). It proposes a block of tokens; the
model then verifies them in one pass over the block. This measures how many drafts the model accepts
and what a block costs, before writing the drafter in Metal. MacBook Pro M5 Pro **on battery** (82 to
56%, no Low Power Mode), one engine at a time under the GPU lock. Acceptance does not depend on power.
The times are compared only with others of the same session, and are not benchmark figures.

## Acceptance

`dspark_transcripts.py` generated text from six prompts, greedily and at temperature 1: 224 tokens
each, and up to 1000 for the code edit and the text correction (`--new 1000`; they stopped by
themselves at 389-934 tokens, except the sampled code edit). `dspark_accept.py` ran each generation
through the FP32 reference and drafted greedily after every token (`acceptance.json`,
`transcripts.json`). In the six greedy generations the reference picks the engine's token at 100% of
the positions, and at 75-95% in the sampled ones. The first draft is accepted 46-90% of the time, so
the drafter's equations are close to right, though there is nothing official to compare them with.
One or two generations of each kind are a small sample.

**The model reasons before it answers, at effort 0 too**, so the two parts are counted apart. A first
version of the edit and correction generations had 224 tokens. It ended inside the reasoning, so it
measured reasoning about the task and not the edited code or text. Accepted drafts of the 7 proposed,
averaged over all the positions of a part, the end of the generation included:

| part | greedy | sampled |
|---|---:|---:|
| code edit, answer | 6.76 | 6.77 |
| text correction, answer | 6.16 | 6.04 |
| new code, answer | 3.59 | 3.91 |
| maths problem, reasoning | 3.59 | 3.13 |
| text correction, reasoning | 3.75 | 3.49 |
| code edit, reasoning | 2.06 | 4.49 |
| new code, reasoning | 1.27 | 1.94 |
| chat, Italian: reasoning / answer | 1.08 / none | 0.89 / 0.60 |
| chat, English: reasoning / answer | 0.93 / under 40 tokens | 1.34 / 0.76 |

## What verifying a block costs

- **With today's kernels: too much for most text.** Blocks of T > 1 use the prefill kernels. GPU
  medians on real weights (35 blocks each, 28 for T = 8): T = 1 22.6 ms (the decode path), 2: 98.1,
  3: 107.5, 4: 113.6, 5: 120.9, 6: 126.2, 8: 137.3. Verifying 3 drafts costs 5.0 plain tokens, and a
  round emits at most 4. With the drafter costs assumed below, only the answers that copy their
  input would gain, and only with 7 drafts (verifying them costs 6.1 plain tokens): the code edit
  would run at 1.18-1.25x plain decode (7.8-7.9 tokens per round) and the text correction at
  1.04-1.08x (6.8). With 3 drafts, or on any other part, DSpark would be slower than plain decode.
  These kernels also differ from the decode ones in the last bits, and speculation must emit exactly
  the tokens of plain decoding.
- **Dense weights, read once for N tokens** (`probe_rows.*`, 1.84 GB of synthetic weights packed to
  1.41 GB, 15 runs after 2 warm-ups): N = 1 4.79 ms, 2 4.86, 3 4.89, 4 4.91, 6 5.14, 8 6.71. Every
  token gets the same bits as alone. Up to 6 tokens cost at most 7% more than one.
- **Experts.** Consecutive tokens share some of theirs. Over the greedy Italian chat, reasoning and
  new-code generations (reference routing, every third position), one layer application needs 8.0
  distinct experts for 1 token, 12.3-12.4 for 2, 15.6-15.9 for 3, 18.3-19.0 for 4 and 26.0-27.9 for
  8. An expert kernel that reads each distinct expert once has not been written.

## Estimate (`cost_model.py`)

A round costs the dense part as in the probe, the experts in proportion to the distinct ones, and
the rest of the pass (3.7 ms) growing 10% per extra row (optimistic) or 50% (cautious). The drafter
is a guess: 4.7 ms + 0.5 per draft, or 6.5 + 1.0. A plain token takes 23.0 ms. Drafts below a
probability threshold are not verified; where the data do not record a probability (after the first
rejected draft) the model assumes the draft is sure, which costs it a larger block.

Speedup over plain decode with a threshold of 0.7, for parts of at least 40 tokens. Each range
covers K = 3 and 5, greedy and sampled:

| part | cautious | optimistic |
|---|---:|---:|
| code edit, answer | 1.84-2.24 | 2.19-2.78 |
| text correction, answer | 1.83-2.24 | 2.17-2.78 |
| new code, answer | 1.51-1.64 | 1.77-2.01 |
| maths problem, reasoning | 1.32-1.53 | 1.55-1.84 |
| reasoning before the code and the correction | 1.04-1.50 | 1.20-1.77 |
| chat, reasoning | 0.87-0.97 | 0.99-1.10 |
| chat, answer (the two sampled ones) | 0.79-0.95 | 0.91-1.07 |

`cost_model.py` prints every part. The thresholds are scored on the data they were tried on, so the
figures lean optimistic, and **nothing here measures a real speedup**. DSpark looks worth building
for code, corrections and reasoning. In chat it may be slower, so it has to turn itself off when
plain decode is faster.

## Next

1. A decode path for a few tokens at once with exactly the single-token results (multi-token dense
   kernel, the other kernels row by row), measured on the real weights. If verifying a block costs
   more than the cautious model says, stop there.
2. Expert kernels that read each distinct expert once. The single-token down kernel places its sums
   by slot, so it has to change too for the bits to match: G3 and the FP64 routing check again.
3. Rollback of the caches after a rejected draft (the short convolutions keep only their last
   inputs), the drafter in Metal, and the rule that turns it off.
