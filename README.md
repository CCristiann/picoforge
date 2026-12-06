# picoforge

picoforge is a local LLM inference engine for Apple Silicon, written in C11 and Metal. It runs large
mixture-of-experts models on a single Mac and includes a terminal chat, a coding agent and an HTTP
server compatible with the OpenAI and Anthropic APIs.

The engine runs inference on the GPU and has no machine learning framework or other external
dependencies. Each supported architecture has its own implementation and Metal kernels, tested
against an independent reference. Python is used only for model conversion, tests and development
tools.

## Features

* **Prompt processing on the Neural Accelerators.** Large matrix products run on the M5 GPU Neural
  Accelerators through Metal 4 TensorOps.
* **Models larger than memory.** Qwen's n-gram tables are read from the SSD. Its Q4 version also
  streams expert weights from the SSD.
* **Speculative decoding.** Qwen uses its built-in multi-token prediction layer. Inkling uses its
  DSpark draft model when it is installed. The output is identical with and without drafts.
* **Terminal chat.** Conversations with several turns, reasoning controls, and a display of speed
  and context use.
* **Coding agent.** File, shell and web tools, with approval before it changes a file, runs a
  command or starts Chrome.
* **API server.** Streaming, tool calls and reasoning for clients such as opencode, Claude Code and
  the OpenAI SDKs.
* **Prompt caching.** The server reuses the current conversation and saves checkpoints to disk, so
  clients that resend the whole conversation usually need only the new text processed.
* **Code-tuned weights.** An optional version of Qwen Q2 stores the experts used most for code at
  4 bits.

## Supported models

| Model | Architecture | Model file | Memory use | Status |
|:-|:-|:-|:-|:-|
| Qwen3.8 Flash Next Q2 | Mixture of experts, 48 layers | 137 GiB | About 42 GiB of weights | Main model |
| Qwen3.8 Flash Next Q2 Code5 | Q2 with 5% of its experts at 4 bits | 139 GiB | Slightly more than Q2 | Optional, tuned for code |
| Qwen3.8 Flash Next Q4 | Same architecture, 4-bit experts | 165 GiB | Experts streamed from the SSD | Supported, slower |
| Qwen4 35B A3B Q4 | Mixture of experts, 40 layers | 59 GiB | About 21 GiB of weights | Supported, built locally from the official weights |
| Inkling 2 Mini | Looped transformer, 24 stored layers | 18 GiB | About 23 GiB with a 32K context | Experimental |

**Qwen3.8 Flash Next** (`qwen4exp` in GGUF) combines Gated DeltaNet, sparse attention with an
indexer, a mixture of 512 experts, hyper-connections and n-gram embeddings. The loader also accepts
variants without n-gram tables, with a SiLU gate in Gated DeltaNet, or with a different order of
attention layers. These variants have been checked only on synthetic checkpoints.

**Inkling 2 Mini** runs layers 6 to 17 three times for each token. picoforge uses the official
weights without quantizing them again: NVFP4 and MXFP8 for the experts, mostly BF16 for the rest.

## Performance

Measured on a MacBook Pro 14" with an M5 Pro and 64 GB of memory, on AC power. Each figure is the
median of 20 runs after 3 warm-ups, with the same prompts for both models.

| | Qwen4 35B A3B Q4 | Inkling 2 Mini |
|:-|-:|-:|
| Writing a story | 48 tokens/s | 41 tokens/s |
| Writing C code, with drafts | 63 tokens/s | 44 tokens/s |
| Writing after a 22 KB prompt | 47 tokens/s | 36 tokens/s |
| Reading a 22 KB prompt | 16.6 s | 14.7 s |
| First token of a short prompt | 0.3 s | 0.2 s |
| Bits per byte on unseen text, lower is better | 1.02 | 0.92 |

* A token is not the same amount of text for the two models: the 22 KB prompt is 7,405 tokens for
  Qwen4 and 7,992 for Inkling. In characters per second Qwen4 writes 1.0 to 1.4 times as fast as
  Inkling.
* Drafts are each model's speculative decoding and are on by default. The text is the same with
  and without them.
* Qwen4 reads the same prompt in 11.4 s once the rows of its n-gram table are in the file cache.
* Bits per byte says how well a model predicts 13.6 KB of prose and code, in a unit that does not
  depend on the tokenizer. It is not a task benchmark.

The [results page](bench/compare/qwen4_inkling_20261206/README.md) has the chart, the spread of
every figure, the method and the raw data. Qwen3.8 Flash Next Q2 was measured against DwarfStar on
the same file: 32 tokens/s, 0.97 times DwarfStar's speed. All protocols and results are in
[BENCHMARKS.md](docs/BENCHMARKS.md).

## Requirements

* A Mac with an M5 family chip and 64 GB of unified memory
* macOS 26.2 or later
* Xcode with the Metal toolchain
* Free disk space: at least 150 GB for Qwen Q2, 180 GB for Q4, or 40 GB while converting Inkling.
  Building Code5 takes another 160 GB, in addition to Q2
* Python 3.12 or later, to convert Inkling, build code-tuned weights or run the tests

All development and measurements use a MacBook Pro with an M5 Pro and 64 GB of memory. Other
configurations have not been tested.

## Installation

Clone the repository and build it:

```sh
git clone https://github.com/CCristiann/picoforge.git
cd picoforge
make
```

The build creates four programs in the repository folder:

| Program | Purpose |
|:-|:-|
| `pf` | Terminal chat and single prompts |
| `pf-agent` | Coding agent |
| `pf-server` | HTTP server |
| `pf-bench` | Repeated speed measurements for Qwen |

To convert Inkling, build code-tuned weights or run the tests, also install the Python packages:

```sh
python3 -m venv tools/venv
tools/venv/bin/pip install -r tools/requirements.txt
```

## Model setup

Model weights are not included in this repository. Set up at least one of the models below. By
default, picoforge looks for GGUF files in `models/` and its direct subfolders.

### Qwen3.8 Flash Next

1. Download `Qwen3.8-Flash-Next-Q2.gguf` from
   [Hugging Face](https://huggingface.co/antirez/qwen3.8-flash-next-gguf).
2. Place it at `models/Qwen3.8-Flash-Next-Q2/Qwen3.8-Flash-Next-Q2.gguf`.
3. Compute its SHA-256 hash and compare it with the value in [weights.lock](docs/weights.lock):

   ```sh
   shasum -a 256 models/Qwen3.8-Flash-Next-Q2/Qwen3.8-Flash-Next-Q2.gguf
   ```

Q4 is available on the same page. Place it at
`models/Qwen3.8-Flash-Next-Q4/Qwen3.8-Flash-Next-Q4.gguf`.

### Code-tuned Qwen weights

Code5 stores the 5% of experts used most for code at 4 bits and keeps the others at 2 bits. In our
tests, its predictions are closer to Q4 than those of Q2, on both code and English prose. Decoding
is about 4% slower.

The [published patch](https://huggingface.co/ccristiann/Qwen3.8-Flash-Next-picoforge-gguf) is about
6.6 GB and needs the Q2 file. Follow the [build instructions](docs/USAGE.md#code-tuned-weights),
which also cover Code10. Only picoforge is known to support this file layout.

### Inkling 2 Mini

1. Download all the files from
   [Hugging Face](https://huggingface.co/thinkingmachines/Inkling-2-Mini) into
   `models/Inkling-2-Mini`, using the revision listed in [weights.lock](docs/weights.lock).
2. Convert the checkpoint to GGUF. The converter preserves the weight values and checks a sample of
   the output against the original files:

   ```sh
   tools/venv/bin/python -I tools/ink2/convert.py models/Inkling-2-Mini
   ```

3. Convert the DSpark draft model, which adds 0.64 GB on disk. This step is optional: without it
   Inkling runs without drafts.

   ```sh
   tools/venv/bin/python -I tools/ink2/convert_dspark.py models/Inkling-2-Mini
   ```

### Check the available models

```sh
./pf models
```

The output groups the models by family and shows the name `-m` takes, a second short form where one
exists, the size and the file:

```text
  Inkling
  1 ink       inkling    17.6 GiB  Inkling-2-Mini/Inkling-2-Mini.gguf

  Qwen3.8-Flash-Next
  2 q2                  137.1 GiB  Qwen3.8-Flash-Next-Q2/Qwen3.8-Flash-Next-Q2.gguf
  3 q2-code5  code5     138.5 GiB  Qwen3.8-Flash-Next-Q2-Code5/Qwen3.8-Flash-Next-Q2-Code5.gguf
```

`-m` accepts the name, the second short form (`ink`, `inkling`, `code5`), any part of a file name
that only one model has, or the path to a GGUF file. A short name is chosen inside its family, so
`q2` still means the Qwen Q2 file when Inkling is installed. When a name fits several models, the
program stops and shows the list. The table uses colors on a terminal; `NO_COLOR=1` turns them off.

## Usage

Run one model process at a time. Each process loads its own model, and running several can exhaust
the Mac's memory.

### Chat

Start a conversation:

```sh
./pf -m q2
```

Useful commands during a chat:

| Command | Description |
|:-|:-|
| `/help` | List the available commands |
| `/info` | Show the model, memory use and settings |
| `/read FILE` | Send a text file as a message |
| `/think`, `/nothink` | Turn reasoning on or off for the next replies |
| `/effort` | Set the reasoning effort (Inkling only) |
| `/ctx N` | Change the context size and clear the conversation |
| `/power N` | Set the GPU duty cycle, from 1 to 100 percent |
| `/reset` | Start a new conversation |
| `/quit` | Exit |

Press `Ctrl+C` to stop a reply. To run a single prompt and exit:

```sh
./pf -m q2 -p "Explain how a hash table works." -n 300
```

### Coding agent

Run the agent from the project you want to work on, using the path to your picoforge folder:

```sh
/path/to/picoforge/pf-agent -m code5
```

You can also choose the project folder with `-w`:

```sh
./pf-agent -m code5 -w /path/to/project
```

The agent can list, read and search files, edit them, run shell commands and look things up on the
web. It can read files and access the web without asking. By default, it asks for approval before it
starts Chrome, changes a file or runs a command. `/auto` approves all of these actions for the rest
of the session, so use it only where you can undo mistakes.

With Qwen, sessions can be saved, resumed and compacted. Type `/help` for all the commands.

### API server

Start the server:

```sh
./pf-server -m code5
```

When the `serving` line appears, the API is available at `http://127.0.0.1:8080/v1`. You can test it
from another terminal:

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "pf", "messages": [{"role": "user", "content": "Hello"}]}'
```

| Endpoint | Purpose |
|:-|:-|
| `POST /v1/chat/completions` | OpenAI Chat Completions |
| `POST /v1/messages` | Anthropic Messages |
| `POST /v1/messages/count_tokens` | Anthropic token counting |
| `GET /v1/models` | Information about the loaded model |
| `GET /health` | Server status |

The server handles one request at a time and always uses the model selected at startup, whatever
name the client sends. By default, it accepts connections only from the same Mac. The
[server guide](docs/SERVER.md) covers opencode, Claude Code, Pi and OpenAI SDK setup, along with
authentication, network access and caching.

### DSpark for Inkling

DSpark is Inkling's draft model. It proposes the next few tokens, and Inkling checks them in one
pass, so the text is the same with it and without. Once converted, it is used automatically: the
`auto` mode drafts only where drafting saves time. In our tests it sped up decoding for code and
reasoning and made little difference in chat. It uses about 1.5 GiB more memory.

To turn it off, or to always draft a fixed number of tokens:

```sh
PICOFORGE_INK2_DRAFT=0 ./pf -m ink
PICOFORGE_INK2_DRAFT=3 ./pf -m ink
```

The same variable works with `pf-agent` and `pf-server`.

### 8-bit dense weights for Inkling

Inkling's dense weights can be rounded to 8 bits when the model loads:

```sh
PICOFORGE_INK2_DENSE8=1 ./pf -m ink
```

Decoding is about 14% faster, because each token reads fewer bytes. This is a slightly different
model, so it is off by default: on 6138 positions of text it chose the same next token as the
original 97.1% of the time, and its perplexity was 0.25% higher. It uses about 2 GiB more memory,
and its saved states are kept apart from the original model's. `pf` shows a `weights` line when it
is on.

### Benchmarks

Measure Qwen's prompt processing speed, decoding speed and time to first token:

```sh
./pf-bench -m q2
```

It runs 3 warm-ups and 20 measured runs, then reports the median, p10 and p90. See the
[benchmark protocol](docs/BENCHMARKS.md) for how to make results comparable.

## Configuration

### Common options

| Option | Programs | Description |
|:-|:-|:-|
| `-m MODEL` | All | Model name or path to a GGUF file |
| `-c N` | All | Context size in tokens |
| `-n N` | All | Maximum number of tokens to generate per reply |
| `-p TEXT` | `pf`, `pf-bench`, `pf-agent` | A single prompt in `pf`, the test prompt in `pf-bench`, or the first message in `pf-agent` |
| `-w DIR` | `pf-agent` | Project folder |
| `-h` | All | Show the available options |

The default context is 8K tokens for Qwen and 32K for Inkling in `pf`. It is 100,000 tokens in
`pf-agent` and `pf-server`. Larger contexts use more memory. In the Qwen chat, reasoning is off by
default. In `pf-agent` and `pf-server`, it is on.

The [usage guide](docs/USAGE.md) covers the main options, including sampling, reasoning, speculative
decoding and prompt processing precision.

### Environment variables

| Variable | Description |
|:-|:-|
| `PICOFORGE_MODEL` | Default model name or path |
| `PICOFORGE_MODELS` | Folder to search for models |
| `PICOFORGE_SYSTEM` | System prompt for `pf` |
| `PICOFORGE_SESSIONS` | Folder for saved agent sessions |
| `PICOFORGE_KV_CACHE` | Folder for server checkpoints |
| `PICOFORGE_INK2_DRAFT` | DSpark mode for Inkling: `auto` (the default when DSpark is installed), or from 0 (off) to 7 draft tokens |
| `PICOFORGE_INK2_DENSE8` | `1` rounds Inkling's dense weights to 8 bits at load: faster decoding, a slightly different model (experimental) |
| `PICOFORGE_INK2_CHUNK` | Tokens in one prefill block for Inkling (default 2048). 4096 reads long prompts about 3.5% faster and uses more memory |

Saved sessions and server checkpoints contain conversation data. Treat their folders as private.

## Performance

These results were measured on a 14-inch MacBook Pro with an M5 Pro, 64 GB of memory and 307 GB/s of
memory bandwidth, connected to power. Speed varies with the prompt, context size and system load.

| Model | Test | Result |
|:-|:-|:-|
| Qwen Q2 | Decoding after a short prompt | 32.2 tokens/s |
| Qwen Q2 | Decoding with an 8K context | 29.0 tokens/s |
| Qwen Q2 | Processing an 8K prompt | 26.9 s |
| Inkling 2 Mini | Decoding after a short prompt | 42.2 tokens/s |
| Inkling 2 Mini | Decoding after a 3,668-token prompt | 38.3 tokens/s |
| Inkling 2 Mini | Processing a 3,668-token prompt | 553 tokens/s |

These figures do not include speculative decoding. The Qwen results use 20 measured runs. The
Inkling results come from alternating pairs of runs and have not yet been confirmed with the 20-run
protocol. The two models were tested under different conditions, so this table does not compare
them. Output quality has not been compared either.

[Benchmarks](docs/BENCHMARKS.md#results) has the complete results, and [`bench/`](bench/README.md)
has the measurement data.

## How it works

1. **Loading.** picoforge reads the model configuration and tokenizer from the GGUF file. It maps
   the weights into memory without first copying the whole file. Inkling's dense BF16 weights are
   also packed without loss for decoding.
2. **Prompt formatting.** The conversation, including any tool definitions, is formatted with the
   model's chat template and split into tokens.
3. **Prefill.** The GPU processes the prompt in blocks, with the largest matrix products on the
   Neural Accelerators. The default path uses FP32 operands.
4. **Decoding.** The model computes a score for each possible next token, and picoforge selects one.
   Specialized Metal kernels handle the packed weights, attention and expert layers.
5. **Speculation.** A draft layer or model can propose several tokens, which the main model checks
   together. Any token that does not match the main model's choice is rejected.
6. **State reuse.** Attention caches and recurrent states stay in memory between turns. The agent
   can save Qwen sessions, and the server saves checkpoints for both models.

For Qwen, n-gram data is read from the SSD as needed. With Q4, a pool in memory holds recently used
experts, and the others are loaded from the SSD.

See [Design](docs/DESIGN.md) for the components and the main technical decisions.

## Correctness and testing

Correctness is checked in three stages. A Python reference, independent of the engine, provides the
expected results. The C implementation on the CPU is compared with that reference, and the Metal
implementation is then checked against validated results. Optimizations that change rounding must
stay within fixed, measured limits.

For end-to-end tests, logits must be within 0.001 of the reference. The reference uses FP32, or FP64
for a long Inkling test where FP32 is not accurate enough. The Qwen suite also compares greedy
output on a fixed set of prompts. Speculative decoding must produce exactly the same tokens as
normal greedy decoding.

After installing the Python packages, run the offline tests, which do not need model weights:

```sh
make test-all
```

Tests that need optional files may be skipped. Two more suites need additional files:

| Command | What it tests | What it needs |
|:-|:-|:-|
| `make test-qwen4` | The full Qwen test suite | The Qwen reference files |
| `make test-ink2-model` | Inkling with its real weights | The converted model and its reference files |

Tests with real weights use a lot of memory. Close other programs that use the GPU and run only one
test suite at a time.

## Project structure

| Path | Contents |
|:-|:-|
| `src/qwen4_*` | Qwen engine and Metal kernels |
| `src/ink2_*` | Inkling and DSpark engine and Metal kernels |
| `src/gguf*` | GGUF loader |
| `src/chat*` | Shared terminal chat |
| `src/pf*` | Command-line programs, agent, server and shared modules |
| `tools/` | Model converters, reference implementations and development tools |
| `tests/` | Tests and fixtures |
| `bench/` | Benchmark results and raw data |
| `docs/` | Guides, design notes and model file hashes |

## Limitations

* Only the architectures listed above are supported. picoforge cannot run arbitrary GGUF models.
* Only text input is supported.
* The server handles one request at a time, without batching.
* Inkling support is experimental. With Inkling, `pf-agent` cannot save sessions or compact
  conversations yet.
* Inkling prefill has been benchmarked on prompts of up to 24,576 tokens. Longer contexts have not
  been benchmarked on the full engine.
* The dense 27B Qwen4 model is not supported yet.

## Troubleshooting

**The Metal compiler is missing.** Install the Metal toolchain, then run `make` again:

```sh
xcodebuild -downloadComponent MetalToolchain
```

**The build asks you to accept the Xcode license.** This can happen after an Xcode update. Review and
accept the license, then run `make` again:

```sh
sudo xcodebuild -license
```

**A model does not appear.** Run `./pf models` and check that its GGUF file is in `models/` or a
direct subfolder. If you use `PICOFORGE_MODELS`, check that folder instead.

**There is not enough memory.** Close other memory-intensive programs, make sure no other picoforge
process is running, and choose a smaller context with `-c`.

**A server client processes the whole conversation again.** Check the cache messages in the server
log. The [server guide](docs/SERVER.md#the-log) explains them.

## Documentation

* [Usage guide](docs/USAGE.md): options, model details and code-tuned weights
* [Server guide](docs/SERVER.md): API, caching and client setup
* [Design](docs/DESIGN.md): architecture, principles and development stages
* [Benchmarks](docs/BENCHMARKS.md): measurement protocol and results
* [Development log](docs/devlog.md): changes, experiments and findings
* [Project history](docs/history.md): earlier models and milestones

## Contributing

Bug reports and pull requests are welcome.

When reporting a bug, include your Mac model, macOS version, picoforge commit, model, exact command
and error message. Remove API keys and private conversation content from any logs you share.

Before opening a pull request:

1. Keep the change focused and explain why it is needed.
2. Add or update tests when behavior changes.
3. Run `make test-all` and report any failed or skipped tests.
4. For numerical changes, compare the results with the reference and report the differences.
5. For performance changes, include before and after measurements made with the
   [benchmark protocol](docs/BENCHMARKS.md).

Please open an issue before starting a large change or adding a model. Do not commit model weights.

## License

picoforge is released under the [MIT License](LICENSE). Model weights are distributed separately
under their own licenses: the Qwen Community License for Qwen3.8 and Apache 2.0 for Inkling 2 Mini.
Review the relevant license before using or redistributing a model.

## Credits

picoforge follows the approach of [DwarfStar](https://github.com/antirez/ds4) by antirez, who also
publishes the Qwen GGUF files used by this project. Ideas adapted from DwarfStar are credited in the
source code.

Qwen3.8 Flash Next is developed by the Qwen team. Inkling 2 Mini and its DSpark draft model are
published by Thinking Machines Lab.
