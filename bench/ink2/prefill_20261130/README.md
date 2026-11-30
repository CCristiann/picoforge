# Inkling 2: prefill of new prompts (2026-11-30)

MacBook Pro M5 Pro, 64 GB, AC power, other applications open, one engine at a time under the GPU lock
and the guarded launcher. "Before" is 9135b00a (kernels unchanged up to e1e39e19, which only adds the
profile); "after" is 751d2db0. Alternating pairs, not the 20-repetition protocol.

## Result

`long_prompt.csv`: 3668 tokens, then 200 new tokens; 6 pairs, 10 s between runs. Medians:

| | before | after | |
|---|---:|---:|---|
| prefill | 364.9 tok/s | **509.4 tok/s** | +40%, faster in 6 of 6 |
| decode after it | 37.6 tok/s | 38.0 tok/s | within the noise; the same text in all 12 runs |

`chat_messages.csv`: one chat session per run, each message after 3 s of idle, 1 new token; 5 pairs,
8 s between runs. Median wall time of the block:

| tokens | before | after | | after is faster in |
|---:|---:|---:|---:|---:|
| 14 | 179.1 ms | 171.2 ms | 1.05x | 4 of 5 |
| 34 | 248.9 | 224.2 | 1.11x | 5 of 5 |
| 139 | 503.1 | 434.8 | 1.16x | 5 of 5 |
| 265 | 791.5 | 655.3 | 1.21x | 5 of 5 |
| 538 | 1504.6 | 1130.3 | 1.33x | 5 of 5 |
| 1063 | 2776.4 | 2169.8 | 1.28x | 5 of 5 |

A 24576-token context (repeated text), before-after-after-before: 94.7, 70.0, 68.8 and 94.7 s of GPU
time, 1.36x. The GPU was warm: its first blocks took 4.5-4.7 s after the change, against 3.7 s cool.

## Where the time went

`PICOFORGE_INK2_PROFILE=1` gives each stage (what runs between two barriers) its own command buffer
and prints their GPU time. The stages add up to the block (5156 ms, against 5151 in one command
buffer). A stage of several dispatches has the name of its first: `attn_q` is all the attention's
projections, `direct64` the experts' tiles of every size. `profile_before.txt` and
`profile_after.txt`, the first 2048 tokens of the long prompt, one run each, ms:

| | before | after |
|---|---:|---:|
| experts, gate + up (and the gather) | 1708 | 1420 + 31 |
| experts, down | 776 | 655 |
| attention | 1163 | 451 |
| dense GEMMs | 992 | 833 |
| post convs; clips with the k and v convs | 163; 79 | 25; 27 |
| grouping | 66 | 35 |
| everything else | 209 | 208 |
| **block** | **5156** | **3685** |

At the 7.9 TFLOPS of FP32 `matmul2d` the products alone need about 1.06 s (gate + up), 0.53 (down)
and 0.67 (dense), so these three are now at about 75-80% of it. The estimate leaves out empty rows.

## The changes

Each step's stage was read from one profile run, in order:

- **Attention: scores formed once** (1163 -> 745 ms). Pass 1 (each row's max and sum) and pass 2 (the
  values) both formed Q K^T. Pass 1 now keeps the scores in the experts' regions (`act`, `ypair`),
  free at that point, so no memory is added. Full layers go in batches of tokens that fit there, and
  form the scores twice when fewer than 256 tokens fit (above ~9K keys). Up to 10240 tokens, keeping
  them beat always forming them twice in every block (by 142-166 ms); batches down to 64 tokens
  made a 24K prompt slower in most blocks past 8K (block 7: 2568 ms, against 1955).
- **Attention: relative bias 4 keys at a time** (745 -> 612 ms), the 16 terms in the same order.
- **Attention: whole, contiguous chunks of keys read in place** from the cache (612 -> 448 ms).
- **Dense GEMMs: x and y in place** (992 -> 832 ms), as in the qwen4 engine: only the weight tile is
  staged, 8 KB of threadgroup memory instead of 16.
- **Experts: x and the result in place** (gate + up 1702 -> 1625 ms plus 31 for the gather, down
  776 -> 731). gate + up needs its inputs in group order: they are gathered into `ypair`. The
  activation runs on the accumulators' registers.
- **Experts: tiles of mixed sizes** (gate + up 1625 -> 1430 ms, down 731 -> 661). With one tile size,
  the gate + up time of 16, 32 and 64 rows fits 10.5 us for the weights plus 1.5 us per row, empty
  rows included (34.5, 58.5 and 106.5 us per tile). 64-row tiles while they fill, then 32, 16 and 8.
  This replaces the thresholds by block size of `l6_prefill_20261130`.
- **Convs: runs of 64 tokens** (post convs 163 -> 25 ms, the stage with the k and v convs 79 -> 27).
  There was one thread per channel (2304), each walking all the block's tokens. **Grouping** reads
  4 ids at a time (66 -> 35 ms).

Negative: gate + up with one 8 KB weight tile filled twice, instead of two (`gate_up_one_tile.patch`):
1420 -> 1473 ms. The extra barriers cost more than the threadgroup memory saves.

## Same results

On the real weights, the old and new builds give identical logits and identical hidden states after
all 48 applications for 2, 5, 14, 34, 65, 139, 513 and 1100 tokens (1100 also in blocks of 300) and
for 5000 and 11000 tokens in blocks of 2048, which wrap the ring, batch the full layers and form the
scores twice. G3 passes 10 of 10 with the same prefill errors as before (5.6e-5, and 6.3e-4 at 1100
tokens). The kernel tests, the server tests and the chat test pass on the real weights too.
