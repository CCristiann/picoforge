# Inkling 2: taking decoded tokens back (2026-11-30)

`ink2_gpu_rows` decodes a group of tokens. When a drafter proposes the last ones and the model
rejects some, the caches hold tokens that must go. `ink2_gpu_keep(g, n)`, called right after it,
keeps the first n tokens (0 to all) and takes back the others. MacBook Pro M5 Pro, AC power, one
engine at a time under the GPU lock, with other apps open (Chrome, QuickLook, WhatsApp). These times
are not benchmark figures.

## How

- **Keys and values:** only the position goes back. Rows past it are overwritten when their tokens
  come. A sliding layer's ring holds the window (1024) plus the largest block, and a group is never
  larger than that block. So what the group overwrote was already out of the window of every
  position that can be kept.
- **Short convolutions:** each keeps only its last 3 inputs, and the group replaced them. In these
  groups `ink2_conv_log` also saves the old history and then the group's inputs. After n tokens, the
  3 inputs are rows n to n + 2 of that log. The CPU copies them back, with the GPU idle.

Plain decode and prefill use `ink2_conv_t`, compiled without the log.

## Same bits

Each group starts with the sequence's tokens and ends with wrong ones, which are then taken back.
Every later logit, and the last token's hidden states after all 48 applications, must be the bits of
a decode that never saw the wrong tokens:

- Fixture: 77 tokens, 7 patterns of groups (1 to 8 tokens, keeping 0 to all), with the default chunk
  and with a chunk of 8, whose ring (16 positions) wraps. The test then fails with each of five
  mistakes made on purpose: histories not restored, restored one token too far, the position not
  moved back, only 3 of the 4 histories of each slot restored, and a ring of only the window.
- Real weights: the chat golden (2 patterns of groups), the code golden (1), and the 1100-token
  golden with the ring wrapped (below).

`ink2_gpu_keep` is accepted once, and only right after `ink2_gpu_rows`. The tests check that a
second call fails. They do not check it after a prefill or a reset, which clear the same state.

## The ring had not been checked

Since the rings hold the window and a whole block, the 1100-token golden fits in them and never
wraps them. A few texts said it did; they are corrected. In the chat, with a context of 32K and blocks
of 2048, the ring wraps after 3072 tokens. `RealG3Tests.test_ring` (in `make test-ink2-model`)
wraps it with a small chunk: 16 for decode (1040 positions) and blocks of 32 for prefill (1056).
Decoding one token at a time, in groups of 8, 1, 6, 3, and with drafts taken back gives the bits of
a decode that does not wrap. G3 passes for decode (3.49e-4) and prefill (6.33e-4), with the same
errors as without wrapping. The check found no error.

## Cost

- **Taking back:** 0.14 ms of CPU to keep 2 of 4 tokens (median of 40, p90 0.19). When all the
  tokens are kept it changes only the position and takes no measurable time.
- **Logging in a group:** `group_cost.csv` has the 10th percentile of the GPU time of the groups of
  each run. Four alternating pairs against 0a09a745: 2 tokens 30.65 -> 30.77 ms, 4 tokens 46.30 ->
  46.52, 6 tokens 62.44 -> 62.72. The paired differences are +0.1 to +0.3 ms (median per size), and
  all are positive for 4 and 6 tokens.
- **Plain decode:** a first version added a check for the log to the one conv kernel, and 8 pairs
  gave +0.25 ms for single-token decode (from -0.31 to +1.14, slower in 6). That does not show a
  slowdown, but plain decode must not pay for this, so it got its own kernel without the log. With
  it, 10 pairs (`pf`, 200 tokens, 10th percentile) gave -0.15 ms, from -4.48 to +0.16 (one pair was
  disturbed), and the text is the same. That is within the noise.
