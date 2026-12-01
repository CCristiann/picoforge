# DSpark on Metal (2026-11-30 and 12-01)

The drafter of Inkling 2 Mini now runs on Metal, and `pf`, `pf-server` and `pf-agent` can use it
(off by default). With `auto`, decode is 1.1-1.6x plain decoding on code, corrections, reasoning and
a long prompt, and 0.97-1.03x in chat and a story, with the same tokens. MacBook Pro M5 Pro, 64 GB, on
the charger, one engine at a time under the GPU lock and the guarded launcher. Alternating pairs, not
the 20-repetition protocol.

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
  It can be 0, with a try every 16 tokens. The states of decoded tokens wait, and up to 64 of them
  update the drafter's context together, with the next draft or when 64 wait.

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
token, the context took another 0.5 ms, until fa1cfba3 made the updates take several tokens at once.
The table is from before that, and has no context update in it. After fa1cfba3, all 4510 positions
were run again: the same accepted drafts, and no probability moved by more than 1e-5, the rounding of
the saved values. Its tests catch three more planted bugs.

## The same text

- **Fixture** (`tests/test_ink2_spec.c`): an oracle gives the right drafts, with one wrong every 1 to 5
  drafts or never, for every depth from 0 to 7 and `auto`, greedy and sampled. Every token and every
  logit is that of plain decoding. After each settle the engine's position is right. The model's own
  drafter is also tried. Four planted bugs are caught.
- **Programs:** the chat and server suites pass with drafts off, 3 and `auto`, on the fixture. Whole
  conversations are the same, greedy and sampled.
- **Real weights, on fa1cfba3:** `test_ink2_spec` with 24 tokens per case (`spec_real_weights.txt`):
  every token and every logit is that of plain decoding, greedy and sampled, with the oracle at every
  depth and with the real drafter. In each block of runs of `runs_20261201` (128 runs, 80 of them
  with drafts), every run of a prompt gave the same tokens as its first run. The 7 server tests pass with `auto` and with drafts
  off, and the chat test with `auto`. `pf-agent` gave the same output, tool calls included, with
  drafts off, `auto` and 3 (one read-only task, greedy; the log shows that drafts were used). With
  drafts off, G3 passes 13 of 13, with the same prefill errors as before (5.6e-5, and 6.3e-4 at 1100
  tokens), and so do the 84 kernel checks. A real opencode session has not been run with drafts.

## Speed

`runs_20261201/`, decode tok/s: medians of 2 alternating pairs, up to 300 new tokens (1000 for code
edit, 500 for text correction, 1400 for adding comments, 700 for the long prompt). Every prompt
but the chats, the story and reasoning has effort 0; the model still reasons first. "Not used" marks
the prompts that played no part in choosing the policy; the long prompt played none either.

| greedy | off | auto | |
|---|---:|---:|---:|
| add comments to a Python file (not used) | 38.3 | 59.6 | **1.56x** |
| long prompt: rewrite one function of a file, 11008 tokens | 34.2 | 53.4 | **1.56x** |
| code edit | 39.1 | 53.2 | **1.36x** |
| text correction | 40.1 | 54.2 | **1.35x** |
| reasoning | 40.6 | 54.0 | **1.33x** |
| new code | 40.5 | 46.9 | **1.16x** |
| a Python class and its tests (not used) | 40.8 | 44.7 | **1.10x** |
| chat, Italian | 40.0 | 40.8 | 1.02x |
| a story (not used) | 41.0 | 40.5 | 0.99x |
| chat, English | 41.0 | 40.3 | 0.98x |
| chat, a new question in Italian (not used) | 40.8 | 39.5 | 0.97x |

| temperature 1, the chat's default (seed 1) | off | auto | |
|---|---:|---:|---:|
| text correction | 40.2 | 54.7 | **1.36x** |
| new code | 41.0 | 54.2 | **1.32x** |
| code edit | 39.5 | 50.2 | **1.27x** |
| reasoning | 40.7 | 49.3 | **1.21x** |
| a story | 41.0 | 42.0 | 1.03x |
| chat, Italian | 40.9 | 41.0 | 1.00x |
| chat, English | 41.3 | 40.8 | 0.99x |

- The long prompt is the first pair only. In the second, plain decoding was 8% slower (31.0 ms a
  pass, not 28.7), under the limit for a slow run, and the median of the two would be 1.61x.
- **Fixed depths** (`base1.csv`, `base2.csv`: one run each, before fa1cfba3). 3 drafts: 1.36x on
  reasoning, 1.28-1.34x on the edits, 0.76-0.79x in chat. 7 drafts: 0.47-1.07x.
- **The new `auto` is not faster overall than the one before fa1cfba3** (`auto@old`): over the 10
  greedy prompts run with both, their geometric mean ratio is 1.002. It is 0.5-2.0% faster in the
  chats and the story, and 1.7-3.3% slower on reasoning, text correction and comments. The batched
  context should help chat most, but it was not measured apart from the new policy. Both were chosen
  with a simulation on the 12 saved texts, where batching helped every kind of text. The 10 prompts
  include the kinds it used. It matched real runs within 1% on chat, reasoning and
  text correction, not on new code and code edit, so it only compared policies. Its data are the
  drafts of those texts; the scripts are not in the repository.
- **Prefill** (`prefill.csv`, 4 pairs, 11008 tokens): 535.5 tok/s off, 539.7 with `auto`. No cost
  shows.
- **Memory:** 1.5 GiB more at a 32K context (23.1 to 24.6 GiB of GPU memory). **Load:** 5.0 s,
  against 0.3 s, in one run soon after the Mac started, so the file was not yet in memory; an earlier
  start with drafts took 0.6 s.
- Passes of 4 tokens take about 51.5 ms in `pf` (`ab_edit.csv`), against about 49 alone.

### The first runs, and what made a run invalid

The first speed runs (`first_runs.csv`, and `verify_passes.txt` for the passes of 55-62 ms) may have
been disturbed: another project's tests and other programs were using the CPU and the GPU. On a quiet
Mac the passes of 4 tokens took about 51 ms, so most of that slowness was not ours. Keeping the
drafter's states costs nothing measurable, and pauses of 1 to 10 ms between passes do not explain it.

In `runs_20261201` the GPU's use is read before and after each run, with our programs closed. That
missed two slow runs: the second with drafts off in `new4.csv` (29.9 tok/s, 32.3 ms a pass) and the
one in `new5.csv`. `d1.csv` and `d2.csv` repeat those two prompts, so `new4.csv` and `new5.csv` are
not in the tables. From `ref.csv` on, a run is also marked busy when its passes take 12% longer than
usual (for the long prompt, than 1.35 times the usual). `ref.csv` still has the old limit for the
GPU's use, 10%, and is marked busy although its passes are normal. From `d1.csv` on the limit is 25%:
the desktop alone went above 10% without slowing the passes. No run after it was marked busy.

## Left to do

- The 20-run protocol, and a real opencode session with drafts.
- A loaded checkpoint has no drafter context: until new tokens come, there are no drafts. The states
  could be saved with it.
- The default: drafts are off until the user decides.
