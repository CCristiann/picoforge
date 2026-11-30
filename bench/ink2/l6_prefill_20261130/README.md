# Inkling 2: prefill of short chat messages (2026-11-30)

MacBook Pro M5 Pro, 64 GB, AC power, one engine at a time under the GPU lock. A short message after
a pause ran at 28 tok/s, against 356 on a 3668-token prompt. Two causes, both fixed here.

## Result

`chat_messages.csv`: e892d622 against this change, 5 pairs, the order reversed at every pair, 8 s
between runs. A run is one chat session: six messages (`/reset` after each), each after 5 s of idle,
as someone reading the reply; 1 new token. Medians of the wall time of the prefill block:

| tokens | before | after | | tok/s |
|---:|---:|---:|---:|---:|
| 14 | 498.9 ms | 171.6 ms | 2.91x | 28.1 -> 81.6 |
| 34 | 550.5 | 233.9 | 2.35x | 61.8 -> 145.4 |
| 139 | 789.3 | 475.6 | 1.66x | 176.1 -> 292.3 |
| 265 | 1044.3 | 751.0 | 1.39x | 253.8 -> 352.9 |
| 538 | 1627.2 | 1432.8 | 1.14x | 330.6 -> 375.5 |
| 1063 | 2893.8 | 2675.8 | 1.08x | 367.3 -> 397.3 |

These are 5 pairs, not the 20-repetition protocol; the new build is faster in all 5 at every size.

## Cause 1: a wait of ~200 ms after a pause

In a chat left idle, the next block (14 tokens) waits outside the GPU (wall - GPU time, ms). One run
each; the first three rows are a prototype, the last is this change:

| | 0.5 s idle | 3 s | 10 s | 25 s (last row: 30 s) |
|---|---:|---:|---:|---:|
| residency set on the queue | 6 | 211 | 210 | 208 |
| + one `requestResidency` | 6 | 236 | 231 | 222 |
| + `requestResidency` every 0.5 s | 7 | 5 | 10 | 10 |
| this change | 2 | 4 | 10 | 5 |

The wait also falls on the first block of a session (~270 ms with no keepalive). The prototype
without a residency set waited 196-214 ms after 2 s or more. The requests stop 180 s after the last
block: after 190 s the wait is 154 ms, and 9 ms on the next block. About 2.5 minutes into that pause
~25 GB were wired; after the exit ~3 GB. No measurement shows the memory falling while the chat
stays open. The keepalive is off when the model and its buffers are over 85% of the GPU budget, or
with PICOFORGE_INK2_NO_KEEPALIVE=1.

## Cause 2: empty rows

The prefill kernels compute whole tiles, empty rows included: 64 tokens for the dense layers, 32 rows
per expert. With one command buffer per group of dispatches (GPU times that add up to the block's),
14 tokens spent 179 ms in the experts and 95 ms in the dense GEMMs, of 289. Skipping a kernel, as for
the decode profile, is not valid here: it changes the routing, and so the number of tiles.

GPU ms, one run per column, medians of the blocks of each size but the first:

| tokens | before | `decode32` 4-wide | + dense 16 | + dense 16, experts 16 | + dense 16, experts 8 |
|---:|---:|---:|---:|---:|---:|
| 14 | 284 | 276 | 237 | 168 | 156 |
| 34 | 384 | 372 | 334 | 237 | 220 |
| 76 | 490 | 472 | 434 | 333 | 330 |
| 139 | 627 | 605 | 569 | 463 | 503 |
| 265 | 884 | 853 | 824 | 743 | 856 |
| 1063 | 2735 | 2693 | 2678 | 2715 | 3305 |

("before" comes from earlier runs of the same day.) Expert tiles: 8 rows up to 64 tokens, 16 up to
512, then 32. Dense tiles: 16 up to 512 tokens, then 64. Above 512 the sizes are the old ones: a
second sweep (391 to 2029 tokens) was discarded, because its first configuration, repeated at the
end, was about 35% slower on some prompts (thermal). Dense tiles of 8 were slower from 76 tokens on
and are not in the code.

`decode32` now writes four weights at a time, for every block size.

## Same results

On the real weights, old and new builds give identical logits and identical hidden states after all
48 applications for 5, 14, 34, 64, 65, 139, 512, 513 and 1100 tokens. On the fixture all tile sizes
give the same bits (`tests/test_ink2_forward.py`, `tests/test_ink2_gpu_ops.m`).
`make test-ink2-model` passes, with the prefill errors unchanged.
