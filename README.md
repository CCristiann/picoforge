# picoforge

picoforge is an LLM inference engine for Apple Silicon, written in C11 and Metal. It runs large
mixture-of-experts models on one Mac with an M5 chip and 64 GB of memory, including models whose
files are larger than that memory.

The engine has no machine learning framework and no external dependency. Each supported
architecture has its own implementation and its own Metal kernels, verified against an independent
reference. picoforge does not run arbitrary GGUF files. Python is used only for model conversion,
tests and development tools.

Three programs use the engine: a terminal chat (`pf`), a coding agent (`pf-agent`) and an HTTP
server compatible with the OpenAI and Anthropic APIs (`pf-server`).

## Supported models

| Model | Architecture | File | Resident weights | Status |
|:-|:-|-:|-:|:-|
| Qwen3.8 Flash Next Q2 | Mixture of experts, 48 layers | 137 GiB | 42 GiB | Main model |
| Qwen3.8 Flash Next Q2 Code5 | Q2 with 5% of the experts at 4 bits | 139 GiB | slightly above Q2 | Optional |
| Qwen3.8 Flash Next Q4 | 4-bit experts | 165 GiB | experts streamed from the SSD | Supported, slower |
| Qwen4 35B A3B Q4 | Mixture of experts, 40 layers | 59 GiB | 21 GiB | Supported, built locally |
| Inkling 2 Mini | Looped transformer, 24 stored layers | 17.6 GiB | 23 GiB of GPU memory at 32K context | Experimental |

[Models](docs/MODELS.md) describes the architecture, files, setup, memory and limits of each.

## Features

* **Models larger than memory.** Weights are mapped from the file. Qwen's n-gram table is read from
  the SSD, and the Q4 file also streams its expert weights.
* **Prefill on the Neural Accelerators.** The large matrix products of the prefill, the processing
  of the prompt, run on the M5 GPU Neural Accelerators through Metal 4 TensorOps.
* **Exact speculative decoding.** Qwen uses its multi-token prediction layer and Inkling its DSpark
  draft model. The generated tokens are the same with and without drafts.
* **Prompt caching.** The server keeps the current conversation in memory and saves checkpoints to
  disk, so a client that resends the whole conversation has only the new text processed.
* **Own quantization.** The Code5 file stores the experts most used for code at 4 bits. The
  Qwen4 35B file is built from the official weights.

## Performance

Measured on a MacBook Pro 14" with an M5 Pro, 64 GB of memory and 307 GB/s of memory bandwidth, on
AC power. Each figure is the median of 20 runs after 3 warm-ups, with greedy decoding. Decode is the
generation of the reply; prefill is the processing of the prompt.

| Model | Decode | Decode, C code with drafts | Prefill |
|:-|-:|-:|-:|
| Qwen3.8 Flash Next Q2 | 32.2 tokens/s | not measured | 8K tokens in 26.9 s |
| Qwen4 35B A3B Q4 | 48.1 tokens/s | 63.2 tokens/s | 7,405 tokens in 11.8 s |
| Inkling 2 Mini | 40.8 tokens/s | 43.7 tokens/s | 7,992 tokens in 15.6 s |

Token counts of different models are not comparable, because each model has its own tokenizer. The
Qwen3.8 row uses a different prompt set from the other two. [Benchmarks](docs/BENCHMARKS.md#results)
has the method, the spread of every figure and the links to the raw data in [`bench/`](bench/README.md).

## Requirements

* A Mac with an M5 family chip and 64 GB of unified memory
* macOS 26.2 or later
* Xcode with the Metal toolchain
* Free disk space for the model: 150 GB for Qwen3.8 Q2, 180 GB for Q4, 40 GB to convert Inkling
* Python 3.12 or later, only to convert models or run the tests

All development and measurements use a MacBook Pro with an M5 Pro and 64 GB. Other configurations
are untested.

## Quick start

1. Build:

   ```sh
   git clone https://github.com/CCristiann/picoforge.git
   cd picoforge
   make
   ```

2. Get a model. For Qwen3.8 Flash Next Q2, download `Qwen3.8-Flash-Next-Q2.gguf` from
   [Hugging Face](https://huggingface.co/antirez/qwen3.8-flash-next-gguf) and place it at
   `models/Qwen3.8-Flash-Next-Q2/Qwen3.8-Flash-Next-Q2.gguf`. Check its SHA-256 against
   [weights.lock](docs/weights.lock). The other models are set up as described in
   [Models](docs/MODELS.md).

3. List the models found and start a chat:

   ```sh
   ./pf models
   ./pf -m q2
   ```

If the build fails:

* The Metal compiler is missing: run `xcodebuild -downloadComponent MetalToolchain`.
* Xcode asks for its license after an update: run `sudo xcodebuild -license`.

To convert models or run the tests, install the Python packages:

```sh
python3 -m venv tools/venv
tools/venv/bin/pip install -r tools/requirements.txt
```

## Programs

Run one model process at a time. Each process loads its own model.

| Program | Purpose | Example |
|:-|:-|:-|
| `pf` | Terminal chat, or one answer with `-p` | `./pf -m q2 -p "Explain how a hash table works." -n 300` |
| `pf-agent` | Coding agent on a project folder | `./pf-agent -m code5 -w /path/to/project` |
| `pf-server` | HTTP server on `http://127.0.0.1:8080/v1` | `./pf-server -m code5` |
| `pf-bench` | Repeated speed measurements | `./pf-bench -m q2` |

**Chat.** Multi-turn conversations with reasoning controls and a display of speed and context use.
`/help` lists the commands.

**Coding agent.** It reads and searches files and the web without asking. It asks before it changes
a file, runs a command or starts Chrome.

**Server.** It implements OpenAI Chat Completions and Anthropic Messages with streaming, tool calls
and reasoning. It handles one request at a time, always with the model selected at startup, and
accepts connections only from the same Mac by default. Test it with:

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "pf", "messages": [{"role": "user", "content": "Hello"}]}'
```

[Usage](docs/USAGE.md) lists every option, environment variable and chat command.
[Server](docs/SERVER.md) covers the endpoints, caching and the setup of opencode, Claude Code, Pi
and the OpenAI SDKs.

## How it works

1. **Load.** The configuration and tokenizer are read from the GGUF file. The weights are mapped
   into memory without copying the file.
2. **Format.** The conversation is rendered with the model's chat template and split into tokens.
3. **Prefill.** The GPU processes the prompt in blocks, with the largest matrix products on the
   Neural Accelerators.
4. **Decode.** The model produces one token per step. Metal kernels specialized for each weight
   format read the packed weights directly.
5. **Speculate.** A draft layer or model proposes several tokens, and the main model verifies them
   in one pass.
6. **Reuse.** Attention caches and recurrent states stay in memory between turns and can be saved
   to disk.

[Design](docs/DESIGN.md) describes the components and the decisions behind them.

## Correctness

Each implementation is tested against the one before it: a Python reference in FP32, then the C
path on the CPU, then the Metal path on the GPU.

* End to end, logits on the real weights must be within 0.001 of the reference.
* An optimization that changes rounding has a tolerance measured on real logits.
* Speculative decoding must produce exactly the tokens of greedy decoding.
* A change to the weights is treated as a different model and measured against the original.

Run the offline tests, which need no model file:

```sh
make test-all
```

[Testing](docs/TESTING.md) defines the gates and lists the suites that need model files.

## Limitations

* Only the architectures listed above. Each new architecture needs its own engine.
* Text input only.
* One request at a time, without batching.
* Inkling support is experimental. With Inkling, `pf-agent` cannot save sessions or compact
  conversations.
* The dense 27B Qwen4 model is not supported.
* Tested on one machine.

## Documentation

| Document | Content |
|:-|:-|
| [Usage](docs/USAGE.md) | Options, environment variables, chat and agent commands |
| [Server](docs/SERVER.md) | API endpoints, prompt cache, client setup |
| [Models](docs/MODELS.md) | Architecture, files, setup and limits of each model |
| [Design](docs/DESIGN.md) | Structure of the engine, principles and decisions |
| [Testing](docs/TESTING.md) | Reference chain, gates, tolerances, test suites |
| [Benchmarks](docs/BENCHMARKS.md) | Measurement protocol and current results |
| [Roadmap](docs/ROADMAP.md) | Completed stages with their results, and open work |
| [Development log](docs/devlog.md) | Dated record of changes, experiments and negative results |
| [History](docs/history.md) | The earlier Qwen3 engine and the move to Qwen3.8 |
| [Glossary](docs/GLOSSARY.md) | Definitions of the terms used in these documents |

## Contributing

Bug reports and pull requests are welcome. See [Contributing](CONTRIBUTING.md).

## License

picoforge is released under the [MIT License](LICENSE). Model weights are distributed separately
under their own licenses: the Qwen Community License for Qwen3.8 Flash Next, Apache 2.0 for
Qwen4 35B A3B and for Inkling 2 Mini. Review the license of a model before using or redistributing
it.

## Credits

picoforge follows the approach of [DwarfStar](https://github.com/antirez/ds4) by antirez, who also
publishes the Qwen3.8 GGUF files used by this project. Ideas adapted from DwarfStar are credited in
the source code.

Qwen3.8 Flash Next and Qwen4 35B A3B are developed by the Qwen team. Inkling 2 Mini and its DSpark
draft model are published by Thinking Machines Lab.
