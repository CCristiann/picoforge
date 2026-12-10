# Qwen4-35B and Qwen3.8 Q2 after Decode VIII, on the two-model prompts (2026-12-10)

The protocol figures after the decode work of 2026-12-10 (cheaper MTP drafts and verifies, see
the [development log](../../../docs/devlog/2026-12.md)). Same prompts as
[`qwen4_inkling_20261206`](../qwen4_inkling_20261206/README.md) and
[`q2_20261210`](../q2_20261210/README.md). MacBook Pro 14" with an M5 Pro (18-core CPU, 20-core
GPU, 64 GB), macOS 27.2, AC power, lid shut with an external display. Engine at `dd509eab`.

## Speed

Median of 20 runs, with the 10th and 90th percentile in brackets.

| Writing (decode), tok/s | Qwen4-35B-A3B Q4 | Qwen3.8 Flash Next Q2 |
|---|---:|---:|
| A story | 51.8 [51.7, 51.8] | 31.7 [31.7, 31.7] |
| A story, with drafts | 57.9 [57.8, 57.9] | 36.7 [36.7, 36.7] |
| C code | 51.5 [51.5, 51.6] | 31.6 [31.5, 31.6] |
| C code, with drafts | 70.5 [70.4, 70.5] | 43.5 [43.4, 43.5] |
| A summary, after a 22 KB prompt | 50.1 [50.1, 50.1] | 30.8 [30.8, 30.9] |

| Reading (prefill) | Qwen4-35B-A3B Q4 | Qwen3.8 Flash Next Q2 |
|---|---:|---:|
| The 22 KB prompt | 11.78 s [11.75, 11.83], 7,405 tokens | 25.28 s [25.22, 25.35], 7,394 tokens |

- **Against the earlier protocol runs.** Qwen3.8 on 2026-12-10 before the work
  (`q2_20261210`, same code except the decode work): story with drafts 33.9 -> 36.7, code with
  drafts 40.5 -> 43.5; plain decode unchanged (32.0 / 31.6). Qwen4 on 2026-12-06
  (`qwen4_inkling_20261206`): plain decode 48.1 -> 51.8 on the story, which is not this work (that
  path did not change tonight) but the n-gram rows read ahead since the evening of 2026-12-06,
  measured then only on the long prompt; with drafts 48.7 -> 57.9 and 63.2 -> 70.5, of which the
  single-run A/B pairs of tonight attribute about +10% to the decode work.
- **Qwen3.8's long prefill** took 25.28 s against 24.86 s in `q2_20261210`: here the two models
  alternate, so each run finds less of its own n-gram table in the file cache.
- The text was identical with and without drafts in every run. No thermal warning, and swap did
  not grow.

## Method

`tools/eval/compare_models.py run OUT --models qwen4,q2`: one `pf` process per sample under the
GPU lock and the guarded launcher, 3 warm-up and 20 measured runs for each of the 10 cells, the two
models alternating and the first one changing every round, 230 processes between 03:46 and 05:11.
Greedy decoding (`--temp 0`), `--no-think`, 16,384 tokens of context, drafts on with `--mtp` (the
default policy), off with `--no-mtp`, a pause of 5 s after every run.

Files: [`runs.csv`](runs.csv), [`summary.json`](summary.json), [`answers/`](answers/),
[`prompts/`](prompts/).
