# Usage guide

The [README](../README.md) explains how to build picoforge, add a model and start it. This page has
the details: options, what each model needs, and how to build the optional files. The server has its
own [guide](SERVER.md).

## Models

`./pf models` lists the models found in `models/` (and one level of subfolders), grouped by family,
with the name `-m` takes (`ink`, `q2`, `q2-code5`) and a second short form when there is one
(`inkling`, `code5`). `-m` also accepts a path or any part of the name that only one model has. Names
are chosen inside a family: `q2` is the Qwen Q2 file even when Inkling is installed, because the
words that models share are removed only among models of the same family. The list is colored on a
terminal and plain when the output goes to a pipe or `NO_COLOR` is set. Without `-m`, the
programs use `$PICOFORGE_MODEL`, or the only model found, or ask. The SHA-256 of every file is in
[`weights.lock`](weights.lock); to check the ones you have:

```sh
cd models && shasum -a 256 -c --ignore-missing ../docs/weights.lock
```

Run one process at a time: wired GPU memory takes about 1.5 s to be released after an exit.

### Qwen3.8-Flash-Next

- The Q2 file (137 GiB) keeps about 42 GiB of weights resident and reads its n-gram tables from the
  SSD. The Q4 file (165 GiB) also streams its routed experts from the SSD.
- `src/qwen4_*` runs the architecture (Hugging Face `qwen4_exp`, GGUF `qwen4exp`): Gated DeltaNet,
  sparse attention with an indexer, a 512-expert MoE, hyper-connections and n-gram embeddings.
- The loader also takes upstream variants that Flash-Next does not use: no n-gram table, the SiLU
  gate in Gated DeltaNet, any order of attention layers. They are checked against the reference on
  synthetic checkpoints (`make test-qwen4-variants`) until open-weight Qwen4 models exist. A dense
  model (the announced 27B) is not supported yet.

### Qwen4-35B-A3B

- The same engine (`src/qwen4_*`) with the model's own shapes: 40 layers, 256 experts of which 8 run
  per token, a 41 GB n-gram table read from the SSD. The file is 59 GiB and keeps about 21 GiB of
  weights resident.
- The file is picoforge's own: `tools/quant/qwen4_build.py` writes it from the official BF16
  checkpoint (4-bit experts, 8-bit dense weights, 16-bit hyper-connections). Against the official
  weights the same token comes first at 87.7% of 4088 positions and perplexity goes from 10.30 to
  10.46 (`bench/qwen4-35b/quality_20261205`).
- The chat template is the model's own, checked byte for byte against the official one
  (`make test-qwen4-chat`). It has four reasoning levels: off, low, high and xhigh.
- `./pf -m qwen4`, `./pf-agent -m qwen4`, `./pf-server -m qwen4`.

### Inkling 2 Mini (experimental)

- A looped transformer: 24 stored layers, of which layers 6–17 run three times per token. It has its
  own modules (`src/ink2_*`, `src/loop_schedule.c`, `tools/ink2/`) and shares the GGUF loader and
  the commands with Qwen4.
- The official weights (NVFP4 and MXFP8 experts, BF16 elsewhere) are not re-quantized.
  `tools/ink2/convert.py` moves them into a GGUF and checks a sample against the checkpoint;
  `--verify full` checks every tensor.
- For decode, the dense BF16 weights are packed at load into 12.25 bits each, without loss.
- With the 32K context of `pf` it uses about 23 GiB of GPU memory.
- Text only. `pf-server` keeps its checkpoints on disk as for Qwen; `pf-agent` has no saved sessions
  or compaction with it yet.
- **DSpark**, the checkpoint's draft model, is optional. `tools/ink2/convert_dspark.py` writes it
  once (0.64 GB). When the file is there it is used, in the `auto` mode, which drafts only where it
  saves time; it takes 1.5 GiB more memory. `--draft 0` turns it off in `pf` (`1` to `7`: always
  that many drafts); `PICOFORGE_INK2_DRAFT` does the same in `pf`, `pf-agent` and `pf-server`. The
  text is the same with it and without. Speeds: [Benchmarks](BENCHMARKS.md#inkling-2-mini).
- **8-bit dense weights** are an option, off by default: `PICOFORGE_INK2_DENSE8=1` rounds them at
  load. Decode is about 14% faster and the model is slightly different (the same next token 97.1%
  of the time, perplexity +0.25%); 2 GiB more memory.

## Options

`./pf -h`, `./pf-agent -h` and `./pf-server -h` list each program's options; `./pf -m ink -h`
lists those of Inkling. With Qwen:

| Option | Effect |
|---|---|
| `-m MODEL` | The model, see above. |
| `-c N` | Context in tokens. Default: 8K in `pf`, 100K in `pf-agent` and `pf-server`. |
| `-n N` | Most tokens in a reply. |
| `-p TEXT` | `pf`: one answer, then exit. `pf-agent`: a first message. |
| `--think`, `--no-think` | Reasoning. Off by default in `pf` (`/think` in the chat), on in `pf-agent` and `pf-server`. |
| `--no-mtp` | No multi-token prediction. It never changes the output, so this only changes the speed. |
| `--temp T` | Sampling temperature. |
| `--power N`, `/power N` | GPU duty cycle 1–100 for a cooler machine; output unchanged. Default 100. |
| `--prefill-precision fp32\|half` | Prefill GEMMs with FP32 or half operands (also `$PICOFORGE_PREFILL_PRECISION`, read by every command). Half is faster with slightly different logits. Default `half` for Qwen4-35B-A3B (1.3x at 8K, measured neutral), `fp32` for the other models. |
| `--chunk 2048` | `pf`: larger prefill batches: about 5% faster on long prompts, +1.2 GB. Default 1024. |

The Qwen chat samples (temperature 0.6, top-k 20, top-p 0.95) and drafts with multi-token
prediction; benchmarks and oracles decode greedily. In the Inkling chat, `/effort` sets how much the
model reasons.

On a terminal, the chat opens with a summary of the model, memory and settings (`/info` shows it
again) and closes each reply with its speeds and a bar of the context used. A pasted block of
several lines is one message. `/help` lists the commands.

## Coding agent

`pf-agent` works on the directory it starts in, or on the one `-w DIR` names. It reads and searches
files and looks things up on the web. It asks before it starts Chrome, changes a file or runs a
command. `--yes`, or `/auto` in the session, approves all of them: use it only where a mistake can
be undone. With Qwen, sessions can be saved and resumed.

## Code-tuned weights

picoforge also loads its own variant of the Q2: in each of the 48 layers, the experts that code
routes to most are kept at 4 bits (their bytes copied unchanged from the published Q4), and the rest
stay at 2 bits. The ranking was measured on eight languages, and the evaluation uses text it never
saw. Against the Q4 as the reference (KL: lower is closer to the Q4):

| | Q2 | Q2-Code5 (5% of experts at Q4) | Q2-Code10 (10%) |
|---|---|---|---|
| KL to Q4, unseen picoforge code | 0.288 | 0.217 | 0.167 |
| KL to Q4, unseen Rust/Go/Java repositories | 0.083 | 0.034 | 0.024 |
| KL to Q4, English prose | 0.513 | 0.485 | 0.455 |
| decode speed | 36–37 tok/s | about −4% | −5 to −8% |
| largest context with MTP | 100K | 100K | ~74K |

[ccristiann/Qwen3.8-Flash-Next-picoforge-gguf](https://huggingface.co/ccristiann/Qwen3.8-Flash-Next-picoforge-gguf)
holds the 4-bit experts and the ranking (6.6 GB). `tools/quant/build_mixed.py` rebuilds either file
from the Q2 in about two minutes, byte for byte. Each result is a new file of about 150 GB, next to
the Q2. With the Q2 in `models/` and the Python packages installed
(`python3 -m venv tools/venv`, then `tools/venv/bin/pip install -r tools/requirements.txt`):

```sh
tools/venv/bin/hf download ccristiann/Qwen3.8-Flash-Next-picoforge-gguf --local-dir build/code-experts
mkdir -p models/Qwen3.8-Flash-Next-Q2-Code5
tools/venv/bin/python tools/quant/build_mixed.py build \
  models/Qwen3.8-Flash-Next-Q2/Qwen3.8-Flash-Next-Q2.gguf \
  build/code-experts/Qwen3.8-Flash-Next-Code-Q4-experts.gguf \
  build/code-experts/ranking.json \
  models/Qwen3.8-Flash-Next-Q2-Code5/Qwen3.8-Flash-Next-Q2-Code5.gguf \
  --fraction 0.05 --expect dfda107b7fd56ed089bdeb2f840e9a9a98932c78ea171658ad935d0e9c2cfbc2
./pf -m code5                          # also ./pf-agent and ./pf-server
```

`--expect` checks the SHA-256 of the result. For Code10, use `--fraction 0.10`, the Code10 hash from
`weights.lock` and a path with its name. DwarfStar and llama.cpp do not read this layout. Method and
data: [`bench/quant/m4_20261123`](../bench/quant/m4_20261123/README.md).

## Tests

```sh
make test-all      # offline checks, no checkpoint
make test-qwen4    # the full Qwen gate (needs the reference assets)
```

The end-to-end gate requires logits within 1e-3 of the reference and identical greedy output on a
frozen suite. The reference is FP32; for Inkling's 1100-token prompt it is FP64, because FP32 drifts
there. Speculative decoding must emit exactly the tokens of plain greedy decoding.
