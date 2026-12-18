# Models

picoforge runs four model families with three engines. This page gives, for each model, the
architecture, the files, how to obtain them, the memory they need and their limits. Terms are
defined in the [Glossary](GLOSSARY.md). Hashes of every file are in [`weights.lock`](weights.lock).

| Model | Engine | GGUF architecture | File | Resident weights | `-m` name | Status |
|:-|:-|:-|-:|-:|:-|:-|
| Qwen3.8 Flash Next Q2 | `src/qwen4_*` | `qwen4exp` | 137 GiB | 42 GiB | `q2` | Main model |
| Qwen3.8 Flash Next Q2 Code5 | `src/qwen4_*` | `qwen4exp` | 139 GiB | slightly above Q2 | `code5` | Optional |
| Qwen3.8 Flash Next Q4 | `src/qwen4_*` | `qwen4exp` | 165 GiB | experts streamed from the SSD | `q4` | Supported, slower |
| Qwen4 35B A3B Q4 | `src/qwen4_*` | `qwen4exp` | 59 GiB | 21 GiB | `qwen4` | Supported |
| Inkling 2 Mini | `src/ink2_*` | `inkling2_loop` | 17.6 GiB | 23 GiB of GPU memory at a 32K context | `ink` | Experimental |
| Mistral 5 Nano | `src/m5_*` | `nemochonk` | 51.4 GiB | 5.2 GiB, experts streamed from the SSD into a 24 GiB pool | `nano` | Experimental |

Model files go in `models/NAME/NAME.gguf`. `./pf models` lists the files found. To verify the ones
you have:

```sh
cd models && shasum -a 256 -c --ignore-missing ../docs/weights.lock
```

## Qwen3.8 Flash Next

**Architecture.** 48 layers: 36 Gated DeltaNet layers and 12 gated sparse attention layers with an
indexer, one every four. Each layer has a mixture of 512 routed experts, of which 10 run per token,
plus a shared expert. Four residual streams are mixed by hyper-connections of rank 320. An n-gram
table of about 102 GB (BF16) is read from the SSD on the CPU. One MTP layer provides drafts.

**Files.**

| File | Routed experts | Source |
|:-|:-|:-|
| Q2 | about 2 bits (IQ2_XXS, Q2_K) | [antirez/qwen3.8-flash-next-gguf](https://huggingface.co/antirez/qwen3.8-flash-next-gguf) |
| Q4 | about 4 bits | the same repository |
| Q2 Code5, Code10 | 5% or 10% at 4 bits, the rest at 2 bits | built locally, see below |

Download the file and place it at `models/Qwen3.8-Flash-Next-Q2/Qwen3.8-Flash-Next-Q2.gguf` (the
same pattern for Q4).

**Memory.** Q2 keeps about 42 GiB of weights resident. Q4 does not fit in 64 GB: its routed experts
are streamed from the SSD into a pool that holds the recently used ones. Decode with a warm pool is
about 18 to 19 tokens/s.

**Defaults.** Context 8K in `pf`, 100K in `pf-agent` and `pf-server`. Prefill in FP32, in blocks of
1024 tokens. MTP drafts on. The Q2 file's hyper-connection matrices are rewritten in Q8_0 at load:
decode about 5% faster, KL to the Q4 file 0.4005 to 0.4007 (`bench/qwen38/hc_q8_20261210`).
`PICOFORGE_HC_Q8=0` keeps them in F16; the Code5 and Code10 builds keep F16 unless
`PICOFORGE_HC_Q8=1`.

**Variants.** The loader also accepts `qwen4exp` files without an n-gram table, with a SiLU gate in
Gated DeltaNet, or with another order of attention layers. These are verified against the reference
on synthetic checkpoints only (`make test-qwen4-variants`).

**License.** Qwen Community License.

### Code-tuned weights (Code5, Code10)

In each of the 48 layers, the experts that code routes to most are stored at 4 bits. Their bytes are
copied unchanged from the published Q4. The others stay at 2 bits. The ranking was measured on eight
programming languages, and the evaluation uses text the ranking never saw. KL is measured against
the Q4; lower is closer.

| | Q2 | Code5 | Code10 |
|:-|-:|-:|-:|
| KL to Q4, unseen picoforge code | 0.288 | 0.217 | 0.167 |
| KL to Q4, unseen Rust, Go and Java repositories | 0.083 | 0.034 | 0.024 |
| KL to Q4, English prose | 0.513 | 0.485 | 0.455 |
| Decode speed against Q2 | 1.00x | about 0.96x | 0.92x to 0.95x |
| Largest context with MTP | 100K | 100K | about 74K |

[ccristiann/Qwen3.8-Flash-Next-picoforge-gguf](https://huggingface.co/ccristiann/Qwen3.8-Flash-Next-picoforge-gguf)
holds the 4-bit experts and the ranking (6.6 GB). `tools/quant/build_mixed.py` rebuilds either file
from the Q2 in about two minutes, byte for byte. The result is a new file next to the Q2 and needs
about 160 GB of free disk space. With the Q2 in `models/` and the Python packages installed:

```sh
tools/venv/bin/hf download ccristiann/Qwen3.8-Flash-Next-picoforge-gguf --local-dir build/code-experts
mkdir -p models/Qwen3.8-Flash-Next-Q2-Code5
tools/venv/bin/python tools/quant/build_mixed.py build \
  models/Qwen3.8-Flash-Next-Q2/Qwen3.8-Flash-Next-Q2.gguf \
  build/code-experts/Qwen3.8-Flash-Next-Code-Q4-experts.gguf \
  build/code-experts/ranking.json \
  models/Qwen3.8-Flash-Next-Q2-Code5/Qwen3.8-Flash-Next-Q2-Code5.gguf \
  --fraction 0.05 --expect dfda107b7fd56ed089bdeb2f840e9a9a98932c78ea171658ad935d0e9c2cfbc2
```

`--expect` checks the SHA-256 of the result. For Code10, use `--fraction 0.10`, the Code10 hash from
`weights.lock` and a path with its name. Other engines do not read this layout. Method and data:
[`bench/quant/m4_20261123`](../bench/quant/m4_20261123/README.md).

## Qwen4 35B A3B

**Architecture.** The same `qwen4exp` architecture with other shapes: 40 layers, 256 routed experts
of which 8 run per token, an n-gram table of 41 GB read from the SSD, one MTP layer. The engine
reads every shape from the GGUF metadata and runs the file without model-specific code.

**File.** picoforge builds its own GGUF from the official BF16 checkpoint
([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), revision in `weights.lock`):
4-bit routed experts weighted by an importance matrix, 8-bit dense weights, 16-bit hyper-connections.

```sh
tools/venv/bin/python tools/quant/qwen4_build.py \
  models/Qwen4-35B-A3B-BF16 TEMPLATE.gguf \
  models/Qwen4-35B-A3B-Q4/Qwen4-35B-A3B-Q4.gguf --imatrix IMATRIX.gguf
```

`TEMPLATE.gguf` is any llama.cpp GGUF of the same model; only its tokenizer keys are copied. The
hash in `weights.lock` is that of the build made with the importance matrix listed there. A build
with another matrix, or without one, is a different file. The built file is not published yet.

**Verification.**

| Check | Result | Evidence |
|:-|:-|:-|
| Logits against the FP32 reference on the real weights (G3) | within 1.9e-6 | `bench/qwen4-35b/g3_20261204` |
| Against the official BF16 weights, 4088 positions | KL 0.076, same top-1 87.7%, perplexity 10.30 to 10.46 | `bench/qwen4-35b/quality_20261205` |
| Tokenizer against `tokenizers` | equal on 619 texts | [Roadmap](ROADMAP.md#qwen4-35b-a3b) |
| Chat template against the official Jinja template | equal on 79 cases | `make test-qwen4-chat` |

**Defaults.** Prefill in half precision (1.3x at 8K, measured neutral on quality). Four reasoning
levels: off, low, high, xhigh. MTP drafts on.

**Hyper-connections in Q8_0.** By default the hyper-connection matrices are rewritten in Q8_0 at
load: decode about 4% faster, KL to the official weights 0.0760 to 0.0767
(`bench/qwen4-35b/hc_q8_20261210`, `bench/compare/hcq8_20261210`). `PICOFORGE_HC_Q8=0` keeps them in
F16; saved states of the two are kept apart.

**License.** Apache 2.0.

## Inkling 2 Mini

**Architecture.** A looped transformer with 24 stored layers. Layers 6 to 17 run three times per
token, so a token goes through 48 layer applications. The layers use a mixture of experts.

**File.** The official weights are not quantized again: NVFP4 and MXFP8 for the experts, BF16 for
most of the rest. The converter moves them into a GGUF byte for byte.

1. Download all files from
   [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) into
   `models/Inkling-2-Mini`, at the revision in `weights.lock`.
2. Convert the checkpoint. The converter checks a sample of the output against the original;
   `--verify full` checks every tensor. The conversion needs about 40 GB of free disk space.

   ```sh
   tools/venv/bin/python -I tools/ink2/convert.py models/Inkling-2-Mini
   ```

3. Optional: convert the DSpark draft model (0.6 GiB on disk).

   ```sh
   tools/venv/bin/python -I tools/ink2/convert_dspark.py models/Inkling-2-Mini
   ```

**Memory.** About 23 GiB of GPU memory at the 32K context of `pf`. DSpark adds about 1.5 GiB. At
load, the dense BF16 weights are packed into 12.25 bits each without loss, because decode speed
depends on the bytes read per token.

**Options.**

| Setting | Effect |
|:-|:-|
| `PICOFORGE_INK2_DRAFT=auto` | Default when DSpark is installed. Drafts only where drafting saves time. |
| `PICOFORGE_INK2_DRAFT=0` to `7` | Off, or always that number of drafts. `--draft N` does the same in `pf`. |
| `PICOFORGE_INK2_DENSE8=1` | Rounds the dense weights to 8 bits at load. A model change: decode about 14% faster, same next token at 97.1% of 6138 positions, perplexity +0.25%, about 2 GiB more memory. Off by default. Saved states are kept apart from the original model's. |
| `PICOFORGE_INK2_CHUNK=4096` | Prefill blocks of 4096 tokens instead of 2048: about 3.5% faster on long prompts, more memory. |
| `/effort` in the chat | Sets how much the model reasons. |

**Limits.** Experimental. `pf-agent` cannot save sessions or compact conversations with Inkling.
Prefill is benchmarked up to 24,576 tokens.

**License.** Apache 2.0.

## Mistral 5 Nano

**Architecture.** Mistral 5 Nano Preview (95B parameters, about 7B active per token). Three
residual streams run in parallel; each block reads them with learned weights and writes its update
back to each. The 40 blocks are 32 Gated DeltaProduct layers (a linear recurrence with three state
updates per token) and 8 attention layers (16 query heads sharing one key/value head, no position
encoding). Past 2048 positions an indexer keeps the 2048 most relevant ones for each token. 28 blocks
end with a mixture of 512 experts (10 per token) that work in a 768-wide latent space, plus a shared
expert; 4 end with a dense feed-forward layer. The router reads the streams of before the block's
mixer, so the experts of a block are known early.

**File.** `tools/m5/convert.py` reads the official checkpoint by HTTP range requests and writes the
GGUF without storing the 63 GB original. The routed experts keep the checkpoint's own MXFP4, bit for
bit. The large dense matrices become Q8_0 (a model change: KL 0.0014 to the original weights, same
next token at 98.4% of the positions measured, `bench/m5/bringup_20261218`). Small projections,
norms and gates stay in FP32. The vision encoder is not converted. The MTP layer is kept: it drafts
tokens for speculative decoding.

```sh
tools/venv/bin/python -I tools/m5/convert.py --out models/Mistral-5-Nano/Mistral-5-Nano.gguf
```

The conversion downloads 58 GB and needs 52 GiB of free disk space.

**Memory.** The dense weights (5.2 GiB) stay on the GPU. The routed experts (46 GiB) are read from
the SSD into a pool of recently used experts, 24 GiB by default (`--experts N` sets the count; a
context past 32K and the prefill's commands of 1024 tokens take their memory from that budget); a
background thread fills it after loading and stops if the system's memory pressure rises. Larger
pools raised the memory pressure on the reference machine. The context is 32K tokens by default.

**Speculative decoding.** The MTP layer drafts up to three tokens after each token; one decode step
checks the token and its drafts together (`--draft`, [Usage](USAGE.md)). The output is the same as
without drafts, greedy or sampled with the same seed. On the reference machine, 600 tokens: code
36.5 to 49.8 tokens/s, a story at temperature 0.7 37.3 to 42.9 (single runs, not the protocol).

**Commands.** `pf`, `pf-agent` and `pf-server` ([Server](SERVER.md)), with tool calls and
checkpoints. Saved `pf-agent` sessions and compaction are not available yet.

**Prefill.** About 270 tokens/s on long prompts (4K to 12K tokens), in commands of 1024 tokens
(`PICOFORGE_M5_CHUNK`, [Usage](USAGE.md)): a 12K-token prompt takes about 45 s. Shorter prompts run
slower per token, since every command reads and decodes all the experts it uses.

**Limits.** Experimental. Text only. The kernels are compiled from `src/m5.metal` at load when
`build/m5/m5.metallib` is absent.

**License.** Mistral's license for the preview (`LICENSE.md` in the Hugging Face repository).

## Not supported

* GGUF files of other architectures. Each architecture needs its own engine.
* The dense 27B Qwen4 model.
* Image or audio input.
