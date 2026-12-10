# Qwen3.8 Flash Next Q2 on the prompts of the two-model benchmark (2026-12-10)

Qwen3.8 Flash Next Q2 (137 GiB file, 42 GiB resident) on the prompts of
[`qwen4_inkling_20261206`](../qwen4_inkling_20261206/README.md), so its figures sit next to Qwen4
35B A3B and Inkling 2 Mini. MacBook Pro 14" with an M5 Pro (18-core CPU, 20-core GPU, 64 GB),
macOS 27.2, AC power. Engine at `f832c550` (the commits after it change only documents and this
benchmark's script).

## Speed

Median of 20 runs, with the 10th and 90th percentile in brackets.

| | Decode, tok/s | Decode, chars/s |
|---|---:|---:|
| A story | 32.0 [31.0, 32.0] | 145 |
| A story, with drafts | 33.9 [33.6, 34.3] | 154 |
| C code | 31.6 [31.2, 32.0] | 107 |
| C code, with drafts | 40.5 [39.5, 40.8] | 137 |
| A summary, after a 22 KB prompt | 30.9 [30.3, 31.2] | 126 |

| Prefill | |
|---|---:|
| The 22 KB prompt | 24.9 s [24.8, 25.1], 7,394 tokens, 297 tok/s |

- **Drafts.** The MTP layer gives 1.28x on code and 1.06x on the story. The text was identical with
  and without drafts in every run.
- **Prefill precision.** Qwen3.8 reads prompts with FP32 operands, its default; Qwen4 35B uses
  half-precision operands, so the two prefill times are not the same measurement.
- **Against Qwen4 35B on the same prompts:** 48.1 tok/s on the story and 63.2 on code with drafts.
  Qwen3.8 moves about 6.1 GB of weights per token, Qwen4 35B about 3.4 GB.

## Method

`tools/eval/compare_models.py run OUT --models q2` with the prompts copied from the 2026-12-06 run
([`prompts/`](prompts/)): one `pf` process per sample under the GPU lock and the guarded launcher,
3 warm-up and 20 measured runs for each of the 5 cells, 115 processes between 01:44 and 02:27.
Greedy decoding (`--temp 0`), `--no-think`, 16,384 tokens of context, a pause of 5 s after every
run. Drafts on with `--mtp`, off with `--no-mtp`. No thermal warning was recorded, and swap did not
grow.

Files: [`runs.csv`](runs.csv) (every run), [`summary.json`](summary.json), [`answers/`](answers/).
The per-process evidence stays in `build/compare/`, outside git.

```sh
python -B tools/qwen4_gpu_lock.py -- caffeinate -i -s -d \
    tools/venv/bin/python -B tools/eval/compare_models.py run OUT --models q2   # again until "complete"
tools/venv/bin/python -B tools/eval/compare_models.py report OUT
```
