# Inkling 2: the decode attention's merge, wider (2026-12-02)

After `../long_decode_20261202` the merge kernel was still 1.9 ms of a profiled token at a 31K-token
context. Computing each split's weight once instead of once per dimension had changed nothing
there, so the exponentials were not the cost. This is what was.

`ink2_attend_merge` ran 32 threads per head, 24 threadgroups in all. Each lane walked the splits (120
at 31K tokens) three times, for the maximum, the total and its four dimensions, reading `part` at
every step: about 1000 reads in sequence, each waiting for the one before, and too few threads for
the GPU to hide the waits. `ink2_attend_merge_w` uses 128 threads per head. The splits' maxima and
sums are loaded once, in parallel, into threadgroup memory; the maximum is taken as a tree, which
gives the same value in any order; each split's weight is computed once; a thread then has one
dimension. The total and every dimension still add the splits in the order 0, 1, ..., with the same
expressions, so the output has the same bits. It holds up to 1024 splits (262144 tokens of context);
past that the old kernel runs. `PICOFORGE_INK2_NARROW_MERGE=1` keeps the old kernel.

MacBook Pro M5 Pro, AC power, one `pf` at a time under the GPU lock and the guarded launcher
(`run.py`, `show.py`). Old and new are the same binary, with and without the variable.

## Result (`results.txt`)

Median GPU time of the 63 single-token passes of each run, in the order the runs were made:

| 30726-token prompt | old | new |
|---|---:|---:|
| pair 1 | 33.88 ms | 32.72 |
| pair 2 | 33.82 | 32.68 |
| pair 3 | 33.83 | 32.60 |
| pf's decode speed | 29.1-29.2 tok/s | 30.2-30.3 |

About 1.17 ms less per token (3.5%), in 3 of 3 pairs. At a short context nothing changes (23.28 and
23.23 ms, one run each). Three pairs, not the 20-repetition protocol.

## Same bits

- `compare_builds.txt`: argmax, logits and the hidden states of all 48 applications are identical to
  the build before, for decode (5, 23, 33 and 1100 tokens) and prefill (2 to 1100 tokens).
- The same token ids after the 30726-token prompt with the old and the new kernel
  (`o32_1_ids.json`, `n32_1_ids.json`).
- `gate.txt`: `make test-ink2-model` passes (G3, server and chat tests on the real weights).

No test with a planted bug was recorded for this kernel.
