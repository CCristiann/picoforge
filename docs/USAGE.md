# Usage

Reference for `pf`, `pf-agent` and `pf-bench`: model selection, options, environment variables and
chat commands. The server has its own page, [Server](SERVER.md). Model setup is in
[Models](MODELS.md).

Run one model process at a time. Each process loads its own model, and wired GPU memory takes about
1.5 s to be released after a process exits.

## Selecting a model

`./pf models` lists the GGUF files found in `models/` and one level of subfolders, grouped by
family:

```text
  Inkling
  1 ink       inkling    17.6 GiB  Inkling-2-Mini/Inkling-2-Mini.gguf

  Qwen3.8-Flash-Next
  2 q2                  137.1 GiB  Qwen3.8-Flash-Next-Q2/Qwen3.8-Flash-Next-Q2.gguf
  3 q2-code5  code5     138.5 GiB  Qwen3.8-Flash-Next-Q2-Code5/Qwen3.8-Flash-Next-Q2-Code5.gguf
```

`-m` accepts, in this order of preference:

* the name in the first column (`ink`, `q2`, `q2-code5`) or the short form in the second;
* any part of a file name that only one model has;
* the path of a GGUF file.

Names are chosen inside a family, so `q2` stays the Qwen3.8 Q2 file when other models are
installed. If a name fits several models, the program stops and prints the list. Without `-m`, the
programs use `PICOFORGE_MODEL`, or the only model found, or ask.

## Options

`-h` prints the options of a program. `./pf -m ink -h` prints those of the Inkling engine.

| Option | Programs | Effect |
|:-|:-|:-|
| `-m MODEL` | all | Model name or path. |
| `-c N` | all | Context in tokens. Default: 8K (Qwen) or 32K (Inkling) in `pf`; 100,000 in `pf-agent` and `pf-server`. |
| `-n N` | all | Maximum number of tokens in a reply. |
| `-p TEXT` | `pf`, `pf-agent`, `pf-bench` | `pf`: one answer, then exit. `pf-agent`: the first message. `pf-bench`: the test prompt. |
| `-w DIR` | `pf-agent` | Project folder. Default: the current folder. |
| `--yes` | `pf-agent` | Approve every action without asking. |
| `--think`, `--no-think` | all | Reasoning. Off by default in `pf` for Qwen; on in `pf-agent` and `pf-server`. |
| `--temp T` | all | Sampling temperature. |
| `--no-mtp` | Qwen4 engine | Disable MTP drafts. The output does not change, only the speed. |
| `--draft N` | `pf`, Inkling and Mistral 5 engines | Inkling: DSpark drafts, 0 is off, 1 to 7 is a fixed number, default `auto`. Mistral 5: at most N MTP drafts per step (0 to 3), chosen per step from measured costs, default 3. The output does not change. |
| `--draft-vocab N` | `pf`, Mistral 5 engine | MTP drafts among the first N tokens of the vocabulary. Default 131072. The output does not change. |
| `--experts N` | `pf`, Mistral 5 engine | Routed experts kept in memory. Default: 24 GiB of them. |
| `--power N` | all | GPU duty cycle from 1 to 100, for a cooler machine. The output does not change. Default 100. |
| `--prefill-precision fp32\|half` | Qwen4 engine | Operands of the prefill matrix products. Half is faster with slightly different logits. Default: `half` for Qwen4 35B A3B, `fp32` for Qwen3.8. |
| `--chunk 2048` | `pf`, Qwen4 engine | Prefill blocks of 2048 tokens instead of 1024: about 5% faster on long prompts, 1.2 GB more memory. |

The Qwen chat samples with temperature 0.6, top-k 20 and top-p 0.95. Benchmarks and tests decode
greedily.

## Environment variables

| Variable | Effect |
|:-|:-|
| `PICOFORGE_MODEL` | Default model name or path. |
| `PICOFORGE_MODELS` | Folder searched for models. Default: `models/` next to the programs. |
| `PICOFORGE_SYSTEM` | System prompt for `pf`. |
| `PICOFORGE_SESSIONS` | Folder for saved agent sessions. |
| `PICOFORGE_KV_CACHE` | Folder for server checkpoints. |
| `PICOFORGE_PREFILL_PRECISION` | `fp32` or `half`. Same as `--prefill-precision`, read by every program. |
| `PICOFORGE_NGRAM_ADVISE` | `0` disables the read-ahead advice for Qwen's n-gram table. On by default. |
| `PICOFORGE_MTP_DRAFT` | MTP drafts per verify for Qwen: `auto` (default), or 0 to 3. |
| `PICOFORGE_MTP_VOCAB` | Rows of the LM head that score an MTP draft. Default 131072, 0 for all. The output does not change, only how many drafts are accepted. |
| `PICOFORGE_M5_CHUNK` | Tokens per prefill command for Mistral 5, 32 to 2048. Default 1024; larger commands read each expert once for more tokens but hold more memory, taken from the expert pool. |
| `PICOFORGE_M5_KERNELS` | The Mistral 5 kernels: a `.metallib`, or a `.metal` source compiled at load. Default `build/m5/m5.metallib`, else `src/m5.metal`. |
| `PICOFORGE_HC_Q8` | Hyper-connection matrices of Qwen in Q8_0, rewritten at load: the default for Qwen4-35B and Qwen3.8 Q2, whose quality was measured (decode about 4 to 5% faster). `0` keeps F16; `1` converts another Qwen file too, such as the Code5 and Code10 builds. |
| `PICOFORGE_INK2_DRAFT` | DSpark for Inkling: `auto`, or 0 to 7. |
| `PICOFORGE_INK2_DENSE8` | `1` rounds Inkling's dense weights to 8 bits at load. A model change, off by default. |
| `PICOFORGE_INK2_CHUNK` | Tokens in one Inkling prefill block. Default 2048. |
| `NO_COLOR` | `1` disables colors in the terminal output. |

Saved sessions and server checkpoints contain conversation text. Treat their folders as private.

## Chat

`./pf -m MODEL` opens a chat. It starts with a summary of the model, the memory and the settings,
and ends each reply with the prefill and decode speeds and the share of context used. A pasted block
of several lines is one message. `Ctrl+C` stops a reply.

| Command | Effect |
|:-|:-|
| `/help` | List the commands. |
| `/info` | Show the model, memory use and settings. |
| `/read FILE` | Send a text file as a message. |
| `/think`, `/nothink` | Turn reasoning on or off for the next replies. |
| `/effort` | Set the reasoning effort (Inkling). |
| `/ctx N` | Change the context size. Clears the conversation. |
| `/power N` | Set the GPU duty cycle, from 1 to 100. |
| `/reset` | Start a new conversation. |
| `/quit` | Exit. |

## Coding agent

`pf-agent` works on the folder it starts in, or on the one given with `-w`.

* Without asking, it lists, reads and searches files and reads the web.
* It asks before it changes a file, runs a command or starts Chrome.
* `--yes`, or `/auto` in the session, approves all of these. Use it only where a mistake can be
  undone.
* With the Qwen4 engine, sessions can be saved, resumed and compacted. With Inkling they cannot.
* `--resume NAME` continues a saved session with its model, context and folder.
* `/help` lists the commands.

## Benchmark

`./pf-bench -m q2` runs 3 warm-ups and 20 measured runs with the Qwen4 engine and prints prefill
speed, decode speed and TTFT as median, p10 and p90. `--bench-csv FILE` keeps the raw rows.
[Benchmarks](BENCHMARKS.md) defines the protocol.

## Troubleshooting

| Problem | Action |
|:-|:-|
| A model does not appear in `./pf models` | Check that its GGUF file is in `models/` or one subfolder below, or in the folder named by `PICOFORGE_MODELS`. |
| Not enough memory | Check that no other picoforge process is running, close other programs that use the GPU, and lower the context with `-c`. |
| A server client has the whole conversation processed again | Read the cache lines in the server log. [Server](SERVER.md#the-log) explains them. |
| The build cannot find the Metal compiler | `xcodebuild -downloadComponent MetalToolchain` |
| The build stops on the Xcode license | `sudo xcodebuild -license` |
