# Qwen4-35B-A3B and Inkling 2 Mini on the same prompts (2026-12-06)

Two open models, one engine, one machine: a MacBook Pro 14" with an M5 Pro (18-core CPU, 20-core
GPU, 64 GB), macOS 27.2, AC power. Both models run in picoforge at commit `cf7f876f`.

The rows of the 22 KB prompt were measured again the same evening at `bbf91fae`, after a change to
Qwen4's n-gram reads that this benchmark suggested
([`qwen4_inkling_ngram_20261206`](../qwen4_inkling_ngram_20261206/README.md)). The tables and the
chart show the second measurement for those rows, and the notes give the first.

![Writing speed, the time to read a 22 KB prompt and bits per byte for the two models](chart.png)

| | Qwen4-35B-A3B Q4 | Inkling 2 Mini |
|---|---:|---:|
| Model file | 58.8 GiB | 17.6 GiB |
| Weights | picoforge's own 4-bit build of the official checkpoint | the official weights, converted without loss |

## Speed

Median of 20 runs, with the 10th and 90th percentile in brackets. A token is not the same amount of
text for the two models, so the table also gives characters per second.

| Writing (decode) | Qwen4, tok/s | Inkling, tok/s | Qwen4, chars/s | Inkling, chars/s |
|---|---:|---:|---:|---:|
| A story | 48.1 [47.7, 48.2] | 40.8 [40.8, 40.8] | 214 | 161 |
| A story, with drafts | 48.7 [46.2, 48.9] | 40.0 [39.7, 40.6] | 217 | 158 |
| C code | 48.2 [48.2, 48.4] | 40.3 [40.3, 40.4] | 142 | 138 |
| C code, with drafts | 63.2 [58.9, 63.4] | 43.7 [42.2, 44.4] | 186 | 150 |
| A summary, after a 22 KB prompt | 49.4 [43.6, 50.2] | 35.9 [32.1, 36.2] | 193 | 154 |

| Reading (prefill) | Qwen4 | Inkling |
|---|---:|---:|
| The 22 KB prompt, in tokens | 7,405 | 7,992 |
| Time to read it | 11.8 s [11.5, 12.3] | 15.6 s [14.7, 18.3] |
| The same, in tokens per second | 628 | 512 |
| Time to the first token of a short prompt, with drafts (the default) | 0.28 s (story), 0.40 s (code) | 0.19 s (story), 0.27 s (code) |

- **Drafts** are each model's own draft head: multi-token prediction for Qwen4, DSpark for Inkling.
  They are on by default. The text written was identical with and without them in every run. They
  pay on code (1.31x for Qwen4, 1.08x for Inkling) and not on the story (1.01x and 0.98x).
- **The first measurement of the long prompt** gave 16.6 s [16.5, 16.6] for Qwen4 and 14.7 s
  [14.5, 14.9] for Inkling, with 47.3 and 36.2 tok/s of decode after it. Of Qwen4's 16.6 s, 5.2 s
  were 80,614 small reads of its n-gram embedding table from the SSD, one after the other. They are
  that slow when the rows are not in the file cache, which is the case for a text read for the first
  time and for every run here, because the other model ran in between
  ([`ngram_back_to_back.json`](ngram_back_to_back.json)). The engine now asks the kernel to read
  them ahead, and they take 0.35 s. The second session was noisier and Inkling's code did not
  change: its 14.7 s stands.
- **Prefill precision.** Qwen4 reads prompts with half-precision operands (its default since
  2026-12-05, [`dense4_half_20261205`](../../qwen4-35b/dense4_half_20261205/README.md)); Inkling
  reads them in FP32.
- Every run is its own process, so the model is loaded each time (under 1.5 s with the file in the
  cache) and the first prefill meets a GPU that was idle.

## Quality: bits per byte

A model gives every next token a probability. The fewer bits it needs to encode the text that
really follows, the better it predicts it. Divided by the bytes of the text, the number does not
depend on the tokenizer, which perplexity per token does. Lower is better.

| Bits per byte | Qwen4-35B-A3B Q4 | Inkling 2 Mini |
|---|---:|---:|
| All (13.6 KB) | 1.020 | **0.916** |
| Prose (6.4 KB, Italian and English) | 1.349 | **1.204** |
| Code (7.2 KB) | 0.726 | **0.660** |

Inkling needs fewer bits on each of the 8 windows ([`quality/bits.json`](quality/bits.json)).
The 4-bit weights are not the reason: Qwen4's official BF16 weights score 1.013 on the same text
(perplexity 10.30 against 10.46, [`quality_20261205`](../../qwen4-35b/quality_20261205/README.md)).

What this is and is not: 8 windows of text from this repository (files added between 2026-10-12 and
2026-11-10; whether either model was trained on them is not verified), continued as plain text
without a chat template. It measures how well a model predicts text, not how well it answers
questions or uses tools, and 13.6 KB is a small sample. No task benchmark was run.

## Method

`tools/eval/compare_models.py` runs `pf` once per sample, under the GPU lock and the guarded
launcher ([`docs/BENCHMARKS.md`](../../../docs/BENCHMARKS.md)): 3 warm-up and 20 measured runs for
each of the 10 cells, 230 processes between 19:47 and 20:55 (and 46 more for the second measurement
of the long prompt, 21:22 to 21:42). The two models alternate, and the one
that goes first changes every round. Greedy decoding (`--temp 0`), 16,384 tokens of context, a pause
of 5 s after every run. No thermal warning was recorded, and swap did not grow.

- Prompts: [`prompts/`](prompts/). A story request and a C request (256 new tokens each), and a
  22 KB prompt made of `docs/history.md` and the first 13,000 bytes of `src/qwen4_bpe.c` with a
  request for a summary (128 new tokens).
- Decode speed is `(generated tokens - 1) / decode seconds`: the first token comes from the prefill.
  Characters per second is that speed times the characters per token of the model's own answer.
- Qwen4 runs with `--no-think`. Inkling writes its reasoning before the answer even at
  `--effort 0`, so its reasoning is printed and counted as generated text
  ([`answers/`](answers/)).
- Bits per byte: `tools/eval/compare_bits.py`. Qwen4's side comes from the engine's teacher-forced
  logits of 2026-12-05. Inkling's comes from its FP32 Python reference, which the engine matches
  within 1e-4 on short prompts with the real weights. Each model scores every token of a window but its first.

Files: [`runs.csv`](runs.csv) (every run of the first measurement), [`summary.json`](summary.json),
[`chart.svg`](chart.svg) (`tools/eval/compare_chart.py`, with the second measurement's long cells). The per-process evidence stays in `build/compare/`, outside git.

```sh
python -B tools/qwen4_gpu_lock.py -- caffeinate -i -s -d \
    tools/venv/bin/python -B tools/eval/compare_models.py run OUT    # again until it prints "complete"
tools/venv/bin/python -B tools/eval/compare_models.py report OUT
```

These are local results on one machine. No other machine or independent reproduction has been run.
