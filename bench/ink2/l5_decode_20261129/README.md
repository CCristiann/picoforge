# Inkling 2 decode after the first decode pass (2026-11-29)

`tools/ink2/bench_prefill.py` (3 warm-up, 20 measured runs each), MacBook Pro M5 Pro on AC power. The
data were committed with d0369b57. The bench of the following day is in `../l5_decode_20261130`.

| folder | prompt, new tokens | pause between runs | decode, median | prefill, median |
|---|---|---|---:|---:|
| `short` | 24, 256 | 20 s | 30.4 tok/s | 47.0 tok/s |
| `short_back_to_back` | 24, 256 | none | 27.2 | 43.8 |
| `long` | 3668, 32 | none | 27.7 | 322.6 |

Without pauses the GPU throttles. `short_back_to_back` goes from 30.4 tok/s in its first 10 measured
runs to 22.7 in its last 5 (medians), so it and `long` are not the engine's speed. The benches after
these wait 20 s between runs.
