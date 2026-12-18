# picoforge

I am a computer engineering student interested in how language models run on real hardware. I
started picoforge because I wanted to use large open models on my own laptop instead of in the
cloud, and the models I wanted were larger than its memory. The goal is the largest model the
machine can hold, at a speed that is comfortable for chat and coding.

picoforge is an inference engine for Apple Silicon, written from scratch in C11 and Metal. On a
MacBook Pro with an M5 Pro and 64 GB of memory:

* **Qwen3.8 Flash Next**, a 137 GiB model, generates 33 to 48 tokens per second.
* **Qwen4 35B A3B**, converted from the official weights with picoforge's own tools, generates
  54 to 74 tokens per second.
* **Mistral 5 Nano**, a 95B-parameter model whose experts are read from the SSD, generates about
  37 to 50 tokens per second and reads prompts at about 270 tokens per second (first single runs,
  not yet the protocol below).

The speed depends on the text: speculative decoding, on by default, gives the most on code.

The engine uses no machine learning framework and no external library. Each supported model
architecture has its own implementation and its own GPU kernels, checked against an independent
reference. Python is used only for model conversion, tests and development tools.

Three programs use the engine: a terminal chat (`pf`), a coding agent (`pf-agent`) and an HTTP
server compatible with the OpenAI and Anthropic APIs (`pf-server`).

## Performance

Measured on a MacBook Pro 14" with an M5 Pro, 64 GB of memory and 307 GB/s of memory bandwidth, on
AC power. Each figure is the median of 20 runs after 3 warm-ups, with greedy decoding. *Decode* is
the generation of the reply; *prefill* is the processing of the prompt.

| Model | Decode | Decode while writing code, with drafts | Prefill |
|:-|-:|-:|-:|
| Qwen3.8 Flash Next Q2 | 33.3 tokens/s | 48.0 tokens/s | 7,394 tokens in 25.0 s |
| Qwen4 35B A3B Q4 | 54.0 tokens/s | 74.2 tokens/s | 7,405 tokens in 11.5 s |
| Inkling 2 Mini | 40.8 tokens/s | 43.7 tokens/s | 7,992 tokens in 15.6 s |

All three models run the same prompts; the Inkling row was measured on 2026-12-06, the others on
2026-12-10. Mistral 5 Nano is not in the table yet: its figures so far are single runs
([Models](docs/MODELS.md#mistral-5-nano)). Token counts of different models are not comparable, because each model has its own
tokenizer. [Benchmarks](docs/BENCHMARKS.md#results)
has the method, the spread of every figure and the links to the raw data in [`bench/`](bench/README.md).

## Quality

Decode speed depends mostly on how many bytes of weights each token reads, and fewer bytes means
coarser weights. picoforge stores the routed experts at 4 bits and the rest of the network at 8
bits: attention and DeltaNet matrices, shared expert, hyper-connections and output head. A format
changes only after its cost in quality has been measured.

Qwen4 35B A3B against the official BF16 weights, on 4,088 positions of prose and code written
after the model was released:

| Weights | KL divergence | Same most likely token | Perplexity |
|:-|-:|-:|-:|
| Official BF16 | 0 | 100% | 10.30 |
| picoforge Q4 file, the default | 0.077 | 87.6% | 10.47 |
| Dense matrices at 4 bits too | 0.125 | 84.4% | 10.61 |
| Hyper-connections at 4 bits too | 0.153 | 83.1% | 10.85 |

KL divergence measures how far the next-token probabilities move from those of the original
weights; 0 means identical. Moving the hyper-connections from 16 to 8 bits made decode about 4%
faster at no measurable cost (KL 0.076 to 0.077), so it is the default. Moving them, or the dense
matrices, to 4 bits would read fewer bytes again, for a few percent of speed, but it nearly doubles
the distance from the original model: those formats were measured and not kept.

The BF16 weights of Qwen3.8 Flash Next do not fit in 64 GB, so its Q2 file is measured against the
Q4 file instead (KL 0.40, mostly from the 2-bit experts). Mistral publishes the experts of Mistral 5
Nano at 4 bits (MXFP4); picoforge keeps them bit for bit and stores the dense matrices at 8 bits:
KL 0.0014 to the original weights, the same most likely token at 98.4% of 64 positions of code. [Benchmarks](docs/BENCHMARKS.md) and
[`bench/`](bench/README.md) have the method and the data of every measurement.

## How a large model fits in 64 GB

* **Weights read from the file, not copied.** The engine maps the model file into memory, so only
  the parts in use take up RAM. Qwen3.8's n-gram table, about 100 GB, stays on the SSD, and each
  token reads only the rows it needs.
* **Experts streamed from the SSD.** A mixture-of-experts model uses a few of its experts for each
  token: 10 of 512 in Qwen3.8. The 165 GiB Q4 file keeps the experts used most in memory and reads
  the others from the SSD, at 18 to 19 tokens/s. Mistral 5 Nano keeps 24 GiB of its 46 GiB of
  experts in memory; its router chooses a block's experts before the block's attention runs, so
  they are read while the GPU works.
* **Prompts processed on the Neural Accelerators.** The large matrix products of the prefill run
  on the Neural Accelerators of the M5 GPU. An 8K-token prompt on Qwen3.8 went from 46.2 s to
  26.9 s.
* **Exact speculative decoding.** A small draft model proposes several tokens and the main model
  checks them in one pass. The output is identical to normal decoding, and up to 1.65x faster.
  A draft is scored on the first half of the vocabulary, where the common tokens are, and the GPU
  returns only token ids, which keeps each draft cheap.
* **Prompt caching.** `pf-server` keeps the conversation in memory and saves checkpoints to disk,
  so a client that resends the whole conversation has only the new text processed.
* **Own quantization.** The Code5 file stores the 5% of experts used most for code at 4 bits
  instead of 2. The Qwen4 35B file is built from the official weights.

[Design](docs/DESIGN.md) describes the components and the decisions behind them.

## Supported models

| Model | Architecture | File | Weights in memory | Status |
|:-|:-|-:|-:|:-|
| Qwen3.8 Flash Next Q2 | Mixture of experts, 48 layers | 137 GiB | 42 GiB | Main model |
| Qwen3.8 Flash Next Q2 Code5 | Q2 with 5% of the experts at 4 bits | 139 GiB | a little more than Q2 | Optional |
| Qwen3.8 Flash Next Q4 | 4-bit experts | 165 GiB | experts read from the SSD | Supported, slower |
| Qwen4 35B A3B Q4 | Mixture of experts, 40 layers | 59 GiB | 21 GiB | Supported, built locally |
| Inkling 2 Mini | Looped transformer, 24 stored layers | 17.6 GiB | 23 GiB at a 32K context | Experimental |
| Mistral 5 Nano | Mixture of experts, 40 blocks of DeltaProduct and sparse attention | 51.4 GiB | 5.2 GiB, experts from the SSD into a 24 GiB pool | Experimental, built locally |

[Models](docs/MODELS.md) describes the architecture, files, setup, memory and limits of each.

## Requirements

* A Mac with an M5 family chip and 64 GB of unified memory
* macOS 26.2 or later
* Xcode with the Metal toolchain
* Free disk space for the model: 150 GB for Qwen3.8 Q2, 180 GB for Q4, 40 GB to convert Inkling,
  52 GB to convert Mistral 5 Nano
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

## Correctness

Every speed-up is checked against a slower implementation that is easier to trust: a Python
reference in FP32, then the C code on the CPU, then the Metal kernels on the GPU.

* On the real weights, the output scores (logits) must be within 0.001 of the reference.
* An optimization that changes rounding needs a tolerance measured on real logits.
* Speculative decoding must produce exactly the tokens of normal decoding.
* A change to the weights is treated as a different model and measured against the original.

Run the offline tests, which need no model file:

```sh
make test-all
```

[Testing](docs/TESTING.md) defines the checks and lists the suites that need model files.

## Limitations

* Only the architectures listed above. Each new architecture needs its own implementation.
* Text input only.
* One request at a time, without batching.
* Inkling and Mistral 5 Nano support is experimental. With them, `pf-agent` cannot save sessions or
  compact conversations.
* The dense 27B Qwen4 model is not supported.
* Tested on one machine.

## Documentation

| Document | Content |
|:-|:-|
| [Usage](docs/USAGE.md) | Options, environment variables, chat and agent commands |
| [Server](docs/SERVER.md) | API endpoints, prompt cache, client setup |
| [Models](docs/MODELS.md) | Architecture, files, setup and limits of each model |
| [Design](docs/DESIGN.md) | Structure of the engine, principles and decisions |
| [Testing](docs/TESTING.md) | Reference chain, checks, tolerances, test suites |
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
Qwen4 35B A3B and for Inkling 2 Mini, Mistral's license for the Mistral 5 Nano preview. Review the
license of a model before using or redistributing it.

## Credits

picoforge is inspired by [DwarfStar](https://github.com/antirez/ds4) by antirez, who also
publishes the Qwen3.8 GGUF files used by this project. Ideas adapted from DwarfStar are credited in
the source code.

Qwen3.8 Flash Next and Qwen4 35B A3B are developed by the Qwen team. Inkling 2 Mini and its DSpark
draft model are published by Thinking Machines Lab. Mistral 5 Nano is developed by Mistral AI; the
order of its MTP layer and of its chat template with tools follows an implementation written at
Mistral for DwarfStar.
