# picoforge

picoforge runs large language models on your Mac, with no cloud and no internet connection needed
to chat.

It is an inference engine: the program that takes a trained model and your text, and produces the
answer. It is written from scratch in C and Metal, Apple's language for programming the GPU. It uses
no machine learning framework, and the code is small enough to read from start to finish.

It is a learning project with three rules:

1. **Correct first, then fast.** A faster version is accepted only if its results still pass the
   checks against the reference.
2. **Every number is measured.** The data behind each result is in this repository.
3. **Few models, done well.** Each supported model gets code written for it.

## What you can do with it

| Program | What it does |
|:-|:-|
| `pf` | Chat with the model in the terminal |
| `pf-agent` | A coding agent: it works on the files of a project, and asks you before it changes a file or runs a command |
| `pf-server` | Lets other apps use the model, such as opencode, Claude Code or your own scripts |
| `pf-bench` | Measures the speed of the Qwen model |

## Supported models

**Qwen3.8 Flash Next** is the main model. It is a mixture of experts: the model holds many small
networks, called experts, and each token uses only a few of them. Its weights are compressed, so the
part that must stay in memory fits on a 64 GB Mac. The rest is read from the SSD.

**Inkling 2 Mini** is a smaller, experimental model. It is a looped model: some of its layers run
more than once for each token, so it does more work with fewer weights. picoforge uses the official
weights and does not compress them further.

Both models work with text only.

## What you need

* A Mac with an M5 family chip and 64 GB of memory
* macOS 26.2 or later
* Xcode with its Metal toolchain
* Free disk space: about 140 GB for Qwen, or about 40 GB to prepare Inkling
* Python 3.12 or later, only to prepare Inkling or to run the tests

If the Metal toolchain is missing, install it with:

```sh
xcodebuild -downloadComponent MetalToolchain
```

## Getting started

### Step 1: Get the code and build it

```sh
git clone https://github.com/CCristiann/picoforge.git
cd picoforge
make
```

This creates the four programs listed above.

### Step 2: Add a model

You need only one model. Choose one of these two.

**Option A: Qwen3.8 Flash Next**

1. Open [the model page](https://huggingface.co/antirez/qwen3.8-flash-next-gguf) and download the Q2
   file, the smaller version.
2. Save it as `models/Qwen3.8-Flash-Next-Q2/Qwen3.8-Flash-Next-Q2.gguf`.

**Option B: Inkling 2 Mini**

1. Open [the model page](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and download all
   its files into `models/Inkling-2-Mini`. Use the revision written in
   [weights.lock](docs/weights.lock).
2. Install the Python packages:

   ```sh
   python3 -m venv tools/venv
   tools/venv/bin/pip install -r tools/requirements.txt
   ```

3. Put the model into a single file that picoforge can read. This changes the container, not the
   values of the weights:

   ```sh
   tools/venv/bin/python -I tools/ink2/convert.py models/Inkling-2-Mini
   ```

To check that a model file is intact, run `shasum -a 256` on it and compare the result with
[weights.lock](docs/weights.lock).

### Step 3: See which models are ready

```sh
./pf models
```

This shows every model it finds, with the name to use after `-m`. You can also use a short name,
such as `q2` or `inkling`.

### Step 4: Start chatting

```sh
./pf -m q2
```

For Inkling, use `./pf -m inkling`. Type a message and press Enter. Type `/help` to see the chat
commands, or `/quit` to leave.

To ask one question without opening the chat:

```sh
./pf -m q2 -p "Explain what a compiler does." -n 300
```

Here `-p` is your question and `-n` is the maximum length of the answer, in tokens. A token is a
short piece of text, often a word or part of a word.

**Run only one of these programs at a time.** Each one loads its own model, and two together can use
up the Mac's memory.

## Using the coding agent

1. Go to the folder of the project you want to work on.
2. Start the agent with the full path to picoforge, for example:

   ```sh
   ~/picoforge/pf-agent -m q2
   ```

3. Write what you want it to do. It reads files and looks things up on the web on its own. It asks
   you before it opens Chrome, changes a file or runs a command.

With Inkling, the agent cannot save sessions or shorten long conversations yet.

## Using the server

1. Start the server:

   ```sh
   ./pf-server -m q2
   ```

2. Wait for the line that begins with `serving`: the model is ready.
3. In your app, set the server address to `http://127.0.0.1:8080/v1`. Some apps need a slightly
   different address. The [server guide](docs/SERVER.md) has the settings for opencode, Claude Code,
   Pi and the OpenAI libraries.

The server accepts the OpenAI and Anthropic formats. It remembers the conversation, so it usually
does not have to read everything again at each message. By default, only your own Mac can reach it.

## Optional extras

### Faster answers with Inkling

DSpark is a small helper model that comes with Inkling. It guesses the next few tokens, and Inkling
checks them all at once. Only tokens that Inkling confirms are kept, so the quality of the answers
does not change. It usually helps with code and reasoning. In normal chat the speed is about the
same. It uses some more memory, so it is off by default.

1. Prepare it once:

   ```sh
   tools/venv/bin/python -I tools/ink2/convert_dspark.py models/Inkling-2-Mini
   ```

2. Turn it on when you start the program:

   ```sh
   PICOFORGE_INK2_DRAFT=auto ./pf -m inkling
   ```

The same setting works with `pf-agent` and `pf-server`.

### A Qwen version tuned for code

In this version, the experts that code uses most are stored with more precision, and the rest stay
as they are. On code it is closer to the larger Q4 version of the model, and it is a little slower.
The [usage guide](docs/USAGE.md#code-tuned-weights) explains how to build it.

## How it works

This is what happens when you send a message:

1. **Load.** When it starts, picoforge opens the model file, reads the model's settings from it and
   makes the weights available to the GPU.
2. **Split the text.** Your message becomes a list of tokens, the units the model works with.
3. **Read the message.** The GPU processes many tokens together. This step is called prefill. It
   uses the Neural Accelerators, the parts of the M5 GPU made for matrix calculations.
4. **Write the answer.** The model gives a score to every possible next token. picoforge picks one,
   adds it to the text and repeats. This step is called decode.
5. **Guess ahead, when it helps.** A small draft model can suggest several tokens, which the main
   model then checks. Qwen has one built in, and Inkling can use DSpark.
6. **Remember.** picoforge keeps the state of the conversation, so your next message usually starts
   from there. The server also saves it to disk.

## How we check that it is correct

Each step is compared with the one before it:

1. A simple reference version, written in Python, gives the expected results.
2. The C version on the CPU is compared with the reference.
3. The fast version on the GPU is compared with those results.

Small rounding differences are allowed only within fixed limits. Guessing ahead must give exactly
the same tokens as normal decoding when the most likely token is always chosen.

To run the tests that need no model, first install the Python packages from step 2, option B. Then:

```sh
make test-all
```

## Find your way around the code

| Folder | What is inside |
|:-|:-|
| `src/` | The engine and the four programs |
| `tests/` | The tests |
| `tools/` | Python references, model converters and measurement tools |
| `bench/` | The measurements and how each one was made |
| `docs/` | The guides and the project's history |

## Learn more

* [Usage guide](docs/USAGE.md): options, model details and code tuned weights
* [Server guide](docs/SERVER.md): how to connect your apps
* [Design](docs/DESIGN.md): how the project is organised and what comes next
* [Benchmarks](docs/BENCHMARKS.md): how we measure, and the results
* [Development log](docs/devlog.md): what was tried, including what did not work
* [History](docs/history.md): how the project started

## License

The code uses the [MIT license](LICENSE). The models have their own licenses: the Qwen Community
License for Qwen3.8, and Apache 2.0 for Inkling 2 Mini.

## Credits

picoforge follows the approach of [DwarfStar](https://github.com/antirez/ds4) by antirez, who also
publishes the Qwen model files used here. When an idea is adapted from its code, the source is cited
in picoforge.
