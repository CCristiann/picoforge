# DSpark on Metal: the first real runs (2026-11-30 and 12-01)

The drafter of Inkling 2 Mini now runs on Metal, and `pf`, `pf-server` and `pf-agent` can use it. **It
is off by default, and its speed still has to be measured on a quiet Mac.** MacBook Pro M5 Pro, 64 GB,
charging, one engine at a time under the GPU lock and the guarded launcher. At the end, other programs
were using the machine (see "Speed").

## How it works

- `tools/ink2/convert_dspark.py` copies `mtp.safetensors` as it is into `MODEL.dspark` (a GGUF; with
  the name `.gguf`, `-m inkling` would find two models).
- The drafter (`src/ink2_dspark_gpu.m`) keeps a context from four target states of every token. A
  draft is one pass of its three layers over 8 rows. Then its Markov head picks the tokens one after
  the other, in the same command buffer.
- `ink2_spec_step` (`src/ink2_spec.c`) takes the place of the decode step. With the caller's token it
  also runs the drafts that may follow. If the caller's next token is a draft, its logits are ready;
  if not, the engine takes the drafts back. The code that samples does not change. With `auto`, the
  number of drafts comes from measured times, how often drafts were right and their probabilities.
  It can be 0, with a try every 32 tokens.

## The drafter against its FP32 reference

`acceptance_metal.json`: at every position of the 12 saved generations (`../dspark_20261130`, real
weights), the Metal drafter proposed 7 tokens. **At all 4510 positions the model would accept as many
drafts as the FP32 reference had.** Their probabilities differ by 1e-5 to 4e-5 (the medians of the
generations); the largest 99th percentile is 7e-4. There is no official implementation to compare
with. On the fixture, drafts and probabilities also match with the context built in blocks, one token
at a time, after rejected drafts, with rings that wrap, and from the middle of a conversation. That
last test found a bug: the start of the context was lost. Six planted bugs are caught.

## Cost of a draft

`draft_cost.txt`, GPU ms, the best of 10 calls, after the block's matrices were packed:

| drafts | 600 tokens of context | 8000 |
|---:|---:|---:|
| 1 | 5.96 | 8.04 |
| 2 | 6.58 | 8.61 |
| 3 | 7.24 | 9.72 |
| 5 | 8.51 | 11.14 |
| 7 | 10.54 | 12.53 |

Before packing, 3 drafts took 9.56 and 12.28 ms. A profile of that version at 8000 tokens (3 drafts,
12.0 ms): the layers' products 4.6, attention 2.9, the unembedding 2.6, picking the tokens 1.5. The
packed matrices (12.25 bits per weight, no loss) are read by the decode kernels. After each decoded
token, the context takes another 0.5 ms.

## The same text

- **Fixture** (`tests/test_ink2_spec.c`): an oracle gives the right drafts, with one wrong every 1 to 5
  drafts or never, for every depth from 0 to 7 and `auto`, greedy and sampled. Every token and every
  logit is that of plain decoding. After each settle the engine's position is right. The model's own
  drafter is also tried. Four planted bugs are caught.
- **Programs:** the chat and server suites pass with drafts off, 3 and `auto`, on the fixture. Whole
  conversations are the same, greedy and sampled.
- **Real weights:** `test_ink2_spec` with 24 tokens per case (`spec_real_weights.txt`): every token and
  every logit is that of plain decoding, greedy and sampled, with the oracle at every depth and with
  the real drafter. The 18 greedy runs below gave the same tokens with drafts and without. The 7
  server tests and the chat test pass with `PICOFORGE_INK2_DRAFT=auto` (the chat test mostly checks
  how the conversation is rendered and the memory limit). With drafts off, after the merge, G3 passes
  13 of 13, with the same prefill errors as before (5.6e-5, and 6.3e-4 at 1100 tokens), and so do the
  84 kernel checks. The agent and long contexts have not been run with drafts on the real weights.

## Speed: first runs only

`first_runs.csv`: greedy, **one run per setting**, so only a sign. Decode tok/s:

| text | off | auto | | 3 drafts, always | |
|---|---:|---:|---:|---:|---:|
| reasoning | 40.4 | 54.9 | 1.36x | 52.1 | 1.29x |
| code edit (it also reasons first) | 38.8 | 50.7 | 1.31x | 39.1 | 1.01x |
| new code | 39.1 | 47.5 | 1.21x | 43.6 | 1.12x |
| text correction | 37.7 | 41.7 | 1.11x | 46.7 | 1.24x |
| chat, English | 36.8 | 38.3 | 1.04x | 32.3 | 0.88x |
| chat, Italian | 40.2 | 39.8 | 0.99x | 29.4 | 0.73x |

**These may be wrong.** Another project's tests (`vitest`) and a system compiler were found running
after the last experiment: the load average was 16 to 19, and the GPU was up to 35% busy with none of
our programs running. It is not known when that began, so any of the timed runs may be affected.

`verify_passes.txt`: in the code edit with 3 drafts, the passes of 4 tokens took 62.1 ms of GPU in
one run and 55.0 in another. Alone they took about 49-50 (47.1 in `../rows_20261130`). In the second
run, drafts, context and CPU work came to about 10 ms a round, for 3.16 tokens a round. What has been checked:

- Keeping the drafter's states costs nothing measurable (49.2 ms with them; 49.2-50.1 without).
- Pauses of 1 to 10 ms between passes do not explain it (50.0-51.2 ms, against 49.9-50.1).
- The experiment that separated the draft and the context is **not valid**: the same "verify only"
  setting gave 63.1 ms at its start and 52.4 at its end. That is how the other load was found.

## Left to do

- Repeat the speed runs on a quiet Mac in alternating pairs, with sampling and long contexts, and
  check there whether passes are still slower inside a round.
- While drafts are off, `auto` still updates the context for every token (0.5 ms, about 2% of one):
  do it for many tokens at once.
- Tune `auto`. It was slower than 3 fixed drafts on the text correction. It also starts too
  optimistic: on the prompt of `spec_real_weights.txt` (arbitrary token ids) it asked for 21 drafts in
  22 steps and ran none of them, and each call takes about 6 ms.
- Then decide the default. A loaded checkpoint has no drafter context, so after it the drafter only
  sees the tokens that follow.
