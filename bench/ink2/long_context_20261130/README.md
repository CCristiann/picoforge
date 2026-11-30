# Inkling 2: prefill attention in long contexts (2026-11-30)

MacBook Pro M5 Pro, 64 GB, AC power, other applications open, one engine at a time under the GPU lock
and the guarded launcher. "Before" is main, a6ce5cef; "after" is 1b24341f. Alternating runs, not the
20-repetition protocol. The 10K and 24K prompts are repeated text, in blocks of 2048 tokens.

## Result

Medians:

| | before | after | |
|---|---:|---:|---|
| 24576 tokens, GPU time (`ctx_24576.csv`, 3 pairs) | 60.17 s (408 tok/s) | **50.48 s (487 tok/s)** | 1.19x, faster in 3 of 3 |
| 10240 tokens, GPU time (`ctx_10240.csv`, 4 pairs) | 20.69 s (495 tok/s) | **18.48 s (554 tok/s)** | 1.12x, faster in 4 of 4 |
| 3668 tokens, prefill (`long_prompt.csv`, 6 pairs) | 518.7 tok/s | **553.3 tok/s** | +7%, faster in 6 of 6 |
| decode after the 3668 tokens | 38.3 tok/s | 38.3 tok/s | the same text in all 12 runs |

12 s between runs for the first two rows, 10 s for the others.

`attention_24k_before.txt` and `attention_24k_after.txt`: the attention of each block of the 24K
prompt, one profile run each (`PICOFORGE_INK2_PROFILE=1`). "Before" was recorded on the sources of
751d2db0, which have main's kernels (only a host comment differs). In the first block it goes from 451 to
252 ms, in the last from 2705 to 1387 ms (45% to 30% of the block).

## What was slow

The first guess was memory bandwidth. In a full layer, a tile of 32 tokens read all the keys twice
and all the values once: ~56 GB per layer at 24K, at least 184 ms at 307 GB/s, against ~290 measured
(the products alone, formed three times, need ~112 ms at 7.9 TFLOPS). **The guess was wrong, or at
least not enough.** 64-token tiles read about half as much per token, with the same bits, but were
no faster (`tiles_of_64.patch`).

`attention_bench.m` runs the kernel alone on random data: one full layer, 24 heads, 512 tokens
(`attention_bench METALLIB POS0 512 32|64 REPS STEP`; 64 needs the patch). Best GPU time of 3 to 5
runs. The output bits were equal in every configuration with the same keys.

| ms, scores formed twice | 6.6K keys | 23K keys |
|---|---:|---:|
| main | 19.7 | 70.0 |
| + whole, contiguous chunks of values read in place | 12.8 | 42.6 |
| + staging of 8 KB instead of 16 (18.7 KB of threadgroup memory in all, not 26.9) | 11.7 | 41.8 |
| the same with 64-token tiles (29.2 KB) | 14.0 | 41.8 |

Reading values in place does not reduce the bytes the products need: what it removes is the copy
into threadgroup memory, with a barrier before and after each one.

## Keeping more scores

Pass 1 keeps the scores for pass 2 in memory that is free during attention (216 MiB), and they did
not fit past ~9K keys, so all of them were formed twice. Smaller batches of tokens fit more keys,
but too few threadgroups run at once (64 tokens of 24 heads are 48). 512 tokens, 23K keys, each
batch keeping all its scores:

| tokens per batch | formed twice | 32 | 64 | 96 | 128 | 256 | 512 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ms | 41.5 | 79.7 | 46.6 | 38.6 | **30.7** | 31.7 | 30.5 |

The engine's memory holds 128 tokens' scores for 18432 keys. Past them, the other keys' scores are
formed twice, and the rest are still kept. In the engine at 24K, with batches of 96 that kept
everything, the last three blocks' attention took 1324, 1495 and 1652 ms; with batches of 128 that
keep part, 1265, 1397 and 1521 (one profile run each). ms for 512 tokens, keeping what fits in the
engine's memory:

| tokens per batch | formed twice | 96 | 128 | 192 | 256 | 512 |
|---|---:|---:|---:|---:|---:|---:|
| 23K keys | 45.3 | 39.2 | **33.3** | 40.5 | 41.2 | 42.3 |
| 39K keys | 77.6 | 76.8 | **67.0** | 75.2 | 73.5 | 71.9 |
| 60K keys | 112.4 | 121.5 | 118.7 | 118.0 | 118.1 | **111.8** |

So batches have at least 128 tokens. If they keep under 40% of the scores (past ~46K keys), all the
tokens go together and keep what fits. The 40% lies between the 39K row (47% kept, faster) and the
60K row (31%, slower). It was not measured more closely, and no prompt past 24576 tokens was run
through the whole engine. The two tables come from separate runs: compare times within one table.

What is left, at 23K keys with batches of 128: removing either exponential saves 0.5 ms or less of
30.6, and removing the product with the values takes it to 20.8. Writing and reading the kept scores
is ~2.2 GB, at least ~7 ms.

## Same results

On the real weights, main and this build give identical logits and identical hidden states after all
48 applications for 2, 14, 139 and 1100 tokens (1100 also in blocks of 300), and for 5000, 11000 and
24576 tokens in blocks of 2048. 24576 tokens reach the partly kept scores; the rule past ~46K
keys was not reached on the real weights.

G3 passes 10 of 10, with the same prefill errors as before (5.6e-5, and 6.3e-4 at 1100 tokens). The
84 kernel checks, the 7 server tests and the chat test pass on the real weights. `make test-ink2`
passes. The attention test checks the whole-chunk and staged paths, wraps the ring, and now also
keeps only the first 64 keys' scores. It catches two planted bugs: pass 2 reading scores that were
not kept, and values read from another head's group.
