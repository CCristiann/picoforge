# Inkling 2 decode after the second decode pass (2026-11-30)

`tools/ink2/bench_prefill.py` at 988153d9, M5 Pro on AC power, 20 s between runs, one process at a
time under the GPU lock. Each prompt has two blocks of 3 warm-up + 10 measured runs, `_a` and `_b`
(one 23-run block with cooldowns passes the 10-minute foreground limit); the 20 measured runs are
pooled. No run is removed, including the slow short one at 29.4 tok/s. macOS reported no thermal or
performance warning before these runs; other apps were open. Thermal state was not logged per run.

| prompt | prefill, median (p10-p90) | decode, median (p10-p90) |
|---|---:|---:|
| short: 24 tokens, 256 new | 46.0 tok/s (44.1-46.8) | **34.8 tok/s** (33.5-35.3) |
| long: 3668 tokens, 32 new | 355.9 tok/s (348.4-362.2) | **32.2 tok/s** (31.2-33.2) |

Against `../l5_decode_20261129`: short decode was 30.4 with the same script and cooldown. The long
run of that day (decode 27.7, prefill 322.6) had no cooldown and was throttled, so the difference is
not all from the engine. The long decode covers only 32 tokens per run.

Bandwidth bound, from ~5.5 GB of weights per token at 307 GB/s: ~56 tok/s at a short context, ~51 at
3.7K. Decode is at 62% and 63% of it. The bound counts bytes only, not compute or dispatch latency.
