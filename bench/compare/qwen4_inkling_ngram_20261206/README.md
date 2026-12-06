# Qwen4's n-gram rows read ahead, and the long prompt measured again (2026-12-06)

The benchmark of the same day ([`qwen4_inkling_20261206`](../qwen4_inkling_20261206/README.md))
showed that 5.2 of the 16.6 s Qwen4 took on a 22 KB prompt were reads of its n-gram embedding table.
A prompt of 7,400 tokens needs about 80,000 rows of 256 bytes, scattered over the table. The engine
read them one after the other, and a row that is not in the file cache costs a round trip to the
SSD, about 60 µs.

The change (`bbf91fae`, `src/qwen4_ngram.c`): before reading a batch, the engine tells the kernel
which rows it is about to read (`F_RDADVISE`, a read-ahead advice). The kernel starts all of them
without waiting, so the SSD works on many at once, and the reads that follow find the pages in the
cache. The reads themselves are unchanged, so the bytes and the output are the same.
`PICOFORGE_NGRAM_ADVISE=0` turns the advice off.

## A prompt read for the first time

Four prompts of 22 KB that had never been read (consecutive slices of source files), one run each
([`first_read.json`](first_read.json)):

| prompt | advice | n-gram reads | whole prefill |
|---|---|---:|---:|
| 1 (7,626 tokens) | off | 4.54 s | 15.83 s |
| 2 (7,520 tokens) | on | 0.32 s | 11.47 s |
| 3 (7,472 tokens) | off | 3.29 s | 14.99 s |
| 4 (7,479 tokens) | on | 0.26 s | 11.94 s |
| 4, read again | on | 0.25 s | 11.94 s |

The advice has a cost of its own: with every row already in the cache the reads took 0.06 s
without it (`../qwen4_inkling_20261206/ngram_back_to_back.json`) and take 0.25 s with it, about
2.5 µs per row. That is 0.2 s on a prompt of this size, against 3 to 5 s saved on a new text.

## The long prompt under the 20-run protocol

The long cell of the benchmark again, with the same prompt and runner
(`compare_models.py run OUT --only long`): 3 warm-up and 20 measured runs per model, alternating,
21:22 to 21:42. Median [p10, p90].

| | Qwen4-35B-A3B Q4 | Inkling 2 Mini |
|---|---:|---:|
| Time to read the 22 KB prompt, before | 16.6 s [16.5, 16.6] | 14.7 s [14.5, 14.9] |
| Time to read it, now | **11.8 s** [11.5, 12.3] | 15.6 s [14.7, 18.3] |
| Decode after it, before | 47.3 tok/s [47.2, 47.4] | 36.2 tok/s [36.0, 36.3] |
| Decode after it, now | 49.4 tok/s [43.6, 50.2] | 35.9 tok/s [32.1, 36.2] |

- Qwen4's n-gram reads went from 5.19 s to 0.35 s (median of the 20 runs).
- Both answers are the same text as in the first measurement.
- This session is noisier than the first. Only the long cell ran, so the GPU rested less between
  runs, and both models were slower in rounds 4 to 8 (Qwen4's decode 43 tok/s, Inkling's 29 to 32),
  which points to other work on the machine. Inkling's code did not change: its 14.7 s of the
  first session stands, and its 15.6 s here measures this session.
- Qwen4's decode after the prompt is 4% faster. The decode also reads n-gram rows for every token,
  and the same advice applies to them. The spread of this session is too wide to be sure of it.

Files: [`runs.csv`](runs.csv), [`summary.json`](summary.json), [`answers/`](answers/),
[`prompts/`](prompts/). No thermal warning was recorded and swap did not grow.
