# pf-server

`pf-server` puts the picoforge engine behind an HTTP API, so coding agents and chat clients that
speak the OpenAI or Anthropic formats (opencode, Claude Code, Pi, scripts) can use the local model.

```sh
make pf-server
./pf-server -m q2                       # http://127.0.0.1:8080/v1, context 100000 tokens
./pf-server -m code5                    # the code-tuned file (USAGE.md: Code-tuned weights)
./pf-server -m ink                      # Inkling 2 Mini (USAGE.md; experimental)
./pf-server -m nano                     # Mistral 5 Nano (MODELS.md; experimental)
```

The model loads once (a minute or so for Q2); the server prints `serving <id> on ...` when ready.
It serves one request at a time: one model, one graph. Others wait in the connection queue, so set
generous client timeouts. Ctrl+C stops it and keeps the current conversation for the next start
(see [checkpoints](#prompt-cache-and-checkpoints)).

It listens on 127.0.0.1 only. `--host 0.0.0.0` opens it to the network: then also set
`--api-key KEY`, and do not expose it to the Internet without TLS and authentication in front.

## Endpoints

| Endpoint | Format |
|---|---|
| `POST /v1/chat/completions` | OpenAI Chat Completions, streaming (SSE) or not, tools |
| `POST /v1/messages` | Anthropic Messages, streaming or not, tools, thinking blocks |
| `POST /v1/messages/count_tokens` | Anthropic token count of a prompt |
| `GET /v1/models`, `GET /v1/models/{id}` | The loaded model, with its context length |
| `GET /health` | `{"status":"ok"}` once the model is loaded |

Any model name is accepted: the GGUF given with `-m` is the model. The id the server reports is the
file name (`Qwen3.8-Flash-Next-Q2`), or `--alias NAME`.

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "pf", "stream": true,
  "messages": [{"role": "user", "content": "Explain a KV cache in two sentences."}]}'
```

**Reasoning.** Qwen3.8 thinks before it answers. The reasoning comes back separately: as
`reasoning_content` (OpenAI format) or `thinking` blocks (Anthropic format), never mixed into the
text. It is on by default at effort `medium`. A request can change it with `reasoning_effort`
(`none`, `low`, `medium`, `high`, `xhigh`), `chat_template_kwargs.enable_thinking`, or Anthropic's
`thinking: {"type": "disabled"}`; the server default with `--no-think` / `--effort`. Qwen4's template
knows four levels (`off`, `low`, `high`, `xhigh`): `medium` is sent as `high`, its own default.

**Tools.** Tool definitions go into the system prompt in the model's own format; the model's tool
calls are parsed and returned as `tool_calls` / `tool_use` blocks, the arguments typed by the tool's
JSON schema (an `integer` parameter comes back as a number). The server never runs tools: the client
does.

**Sampling.** Defaults are temperature 0.6, top-k 20, top-p 0.95 (the model's recommended
settings); `temperature`, `top_p`, `top_k`, `min_p` in a request override them, `temperature: 0`
decodes greedily. A reply is limited by `max_tokens` (or `max_completion_tokens`), else by `-n`
(32768), and always by the room left in the context. Speculative decoding (MTP) is on and never
changes the output; `--no-mtp` turns it off.

**Not supported:** images (the model reads text only: the request is refused), `stop` sequences
(ignored), the OpenAI Responses API (`/v1/responses`, used by Codex CLI), `n > 1`.

**Errors.** A prompt longer than the context gets HTTP 400 with code `context_length_exceeded` and
the usual "maximum context length is N tokens" message, which agents take as the signal to compact.

## Prompt cache and checkpoints

The APIs are stateless: an agent resends the whole conversation at every step, and prefilling 30K
tokens takes over a minute on this machine. So the server avoids prefilling what it has already seen:

- **The live graph.** The tokens of the last request (prompt and reply) stay in the graph; a request
  that extends them prefills only the new part. The usage reports it as `cached_tokens`
  (`cache_read_input_tokens` in the Anthropic format).
- **The model's own reply.** Clients send the reply back in their own way: without the reasoning,
  with the tool arguments re-serialized. Rendered again, that is not what the model generated, and a
  plain token match would miss from there on. When the conversation is a remembered request, our
  reply and new messages, and the client's copy says the same thing as ours, the server keeps the
  exact tokens the model sampled, reasoning included, and renders only the new messages. The last 8
  exchanges are remembered, so a request from another conversation in between does not lose them.
- **Checkpoints on disk.** Neither engine can be rewound (recurrent layers in Qwen, sliding windows and
  convolutions in Inkling), so a graph that went past the common prefix would start from zero. The server saves the graph state instead: the live
  conversation before an unrelated request replaces it (a title generator, a second session), the
  system prompt and tools of a long new prompt (shared by every session of the same agent), the end of
  a prompt that needed a long prefill (a retry is then immediate), and the conversation at shutdown.
  A request starts from the longest saved prefix of its tokens.

Checkpoints live in `~/.picoforge/kv-cache` (`--cache-dir`, or `$PICOFORGE_KV_CACHE`), up to
16 GiB (`--cache-mb`) and always leaving 8 GiB free on the disk (`--cache-free-mb`): the least
recently used go first, and if that is not enough nothing is saved (the log says so). Prefixes under 4096 tokens are not saved
(`--cache-min`): they are faster to prefill than to keep. A checkpoint grows with its conversation,
not with the context size. With the Qwen models, a checkpoint saved later in a conversation stores
only the state that differs from an earlier one (the log names it) and loads together with it, so a
conversation saved several times takes about its own length once. An earlier checkpoint is never
evicted before the ones written against it; deleting single files by hand can leave others unused
until they are evicted. Each checkpoint belongs to one model file, recognized by a hash of its
GGUF header, so several models can share the directory. `--no-cache` turns them off. The files contain prompt text and model state:
treat the directory as private. It is disposable; stop the server before deleting it.

## The log

Each request has a number. From a real opencode session (Inkling; the dates and the `pf-server`
prefix left out):

```
#6 cache miss: 4963 tokens live, the prompt shares the first 1: another system prompt or other tools
kv cache: saved 4963 tokens (634 MiB in 0.10 s)
#6 chat, 3 messages, 0 tools: 600 tokens, 0 reused, 600 to read
...
#7 cache miss: 814 tokens live, the prompt shares the first 1: another system prompt or other tools
kv cache: loaded 4620 tokens in 0.07 s
#7 chat, 2 messages, 5 tools: 4638 tokens, 4620 from a checkpoint, 18 to read
#7 first token after 0.4 s
#7 done in 1.9 s: read 18 tokens at 61.9 t/s, wrote 57 at 37.2 t/s, calls read, tool_calls
#8 chat, 4 messages, 5 tools: 4805 tokens, 4695 in the live cache (our reply recognized), 110 to read
```

Here #6 is opencode's title request, and #7 the first request of its new session. A long prompt or
reply also logs its progress every 5 s. On a terminal the lines are coloured (`NO_COLOR=1`: no).

When a prompt is slow to start, look at its "to read" and at the cache miss above it:

| The log says | Usually |
|---|---|
| another system prompt or other tools | a title request or a subagent in between; if it comes at every step, the client's system prompt or tools change (a date or time, a list of files) |
| another conversation, or an earlier message changed | a second session, or a client that edits or compacts its history |
| our last reply came back changed | the client edited our reply, and it no longer says the same: please report it if the client did not mean to |
| a shorter prompt (a retry, or messages taken back) | a retry or an undo |

After a miss the request may still start from a checkpoint ("from a checkpoint").
`--trace FILE` also writes the tokens around the first one that differs. They are parts of your
conversations: the file is readable only by you, keep it private.

## Options

| Option | Default | |
|---|---|---|
| `-m MODEL` | the only model | a path or a short name (`./pf models`) |
| `-c N` | 100000 | context in tokens; set the client's limit to the same value |
| `--host`, `--port` | 127.0.0.1, 8080 | |
| `--api-key KEY` | none | require `Authorization: Bearer KEY` or `x-api-key: KEY` |
| `--alias NAME` | the file name | the model id clients see |
| `--no-think`, `--effort E` | on, medium | reasoning defaults (`low`, `medium`, `high`, `xhigh`) |
| `--temp`, `--top-p`, `--top-k`, `--min-p` | 0.6, 0.95, 20, 0 | sampling defaults (Inkling: 1, 1, none, 0; Mistral 5: 0.7, 0.95, none, 0.005; unless the request sets them) |
| `-n N` | 32768 | reply limit when the request sets none |
| `--no-mtp` | MTP on | Qwen and Mistral 5 drafts; the output does not change |
| `--power N` | 100 | GPU duty cycle in percent, for a cooler machine; output unchanged |
| `--cors` | off | browser cross-origin headers (no access control) |
| `--cache-dir`, `--cache-mb`, `--cache-free-mb`, `--cache-min`, `--no-cache` | see above | checkpoints |
| `--trace FILE` | none | the tokens behind each cache miss ([the log](#the-log)) |
| `$PICOFORGE_INK2_DRAFT` | `auto` | Inkling: DSpark drafts if `MODEL.dspark` exists; `0` turns them off, 1 to 7 always drafts that many |
| `$PICOFORGE_INK2_DENSE8` | off | Inkling: `1` rounds the dense weights to 8 bits at load (faster decode, a slightly different model, its own checkpoints) |

Memory: the Q2 model keeps ~42 GiB resident and the graph grows with `-c`. On a 64 GB Mac, close
other large processes, and run one picoforge (or other GPU-heavy) process at a time.

## Client setup

Start the server first, with the context you want the client to use. In every example
`pf-local` is a placeholder key: the server ignores it unless you set `--api-key`. Replace the model
id with the one `GET /v1/models` reports (or start with `--alias pf` and use `pf`).

### opencode

Merge into `~/.config/opencode/opencode.json` (or `opencode.json` in a project). For opencode 2.x:

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "model": "picoforge/pf",
  "compaction": { "background": false },
  "providers": {
    "picoforge": {
      "name": "picoforge",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "pf-local" },
      "models": {
        "pf": {
          "modelID": "pf",
          "capabilities": { "tools": true, "input": ["text"], "output": ["text"] },
          "compatibility": { "reasoningField": "reasoning_content" },
          "limit": { "context": 100000, "output": 32768 },
          "variants": [
            { "id": "none", "settings": { "reasoningEffort": "none" } },
            { "id": "low", "settings": { "reasoningEffort": "low" } },
            { "id": "medium", "settings": { "reasoningEffort": "medium" } },
            { "id": "high", "settings": { "reasoningEffort": "high" } }
          ]
        }
      }
    }
  }
}
```

with `./pf-server -m q2 --alias pf` (or `-m code5`). `reasoningField` names the field that carries
the reasoning when opencode sends it back; the server's cache works either way.

opencode 1.x has an older schema:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "picoforge": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "picoforge",
      "options": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "pf-local" },
      "models": {
        "pf": {
          "name": "picoforge Qwen3.8",
          "tool_call": true,
          "reasoning": true,
          "interleaved": { "field": "reasoning_content" },
          "limit": { "context": 100000, "output": 32768 },
          "variants": {
            "none": { "reasoningEffort": "none" },
            "low": { "reasoningEffort": "low" },
            "medium": { "reasoningEffort": "medium" },
            "high": { "reasoningEffort": "high" }
          }
        }
      }
    }
  }
}
```

opencode 2.4.3 also reads this format. Select `picoforge/pf` with `/models`.

- **Reasoning.** opencode defines no variants for these models, so the examples list them. With none
  selected, the server's default applies (`medium`). For Inkling, the server only turns the
  reasoning on or off (off is effort 0, which can still reason a little): two variants are enough,
  `none` and one with `"reasoningEffort": "medium"`. Keep one level for a whole session. With Qwen,
  a change to or from `low` or `high` changes the start of the prompt, so the conversation may be
  read again; `none` and `medium` start the same. With Inkling, a change comes after the system
  prompt, so the conversation after it may be read again. Mistral 5 also has two levels (its
  settings `high` and `none`, placed before the first user message): a change reads the
  conversation again from there. Its first opencode prompt (about 12,800 tokens: instructions and
  11 tools) takes about 50 s to read; after that, checkpoints and the live state keep the turns short.
- **Titles.** opencode asks for a session title in a separate request, to the same model unless
  another one is set for it. With checkpoints on, that costs the main conversation one checkpoint
  save and load, not a new prefill. opencode 2.4.3 uses the `none` variant for it when it comes
  first, so the title does not wait for the reasoning.
- **Compaction.** With a 100000-token context, opencode 2.4.3 compacts at about 84000 tokens. By
  default it also writes summaries in the background before that. The server takes one request at a
  time, so they hold up the conversation: `"background": false` turns them off, for every provider.
  opencode 1.19.6 has no background summaries, but it keeps room for the longest reply (at most
  32000 tokens): with `output` at 32768 it compacts at 68000. `prune` changes old messages, so part
  of the conversation may be read again: leave it off.
- **Sampling.** Leave the temperature out of opencode: the server has the defaults of each model.
- **Model.** The server answers with the model it loaded, whatever name opencode sends: select the
  matching one. Another server on the same port (MLX uses 8080 too) must not run at the same time.
- **Sessions.** Run one session at a time. Subagents and other sessions wait for their turn and
  replace each other's live state; checkpoints make that cheaper, not free. The tools of MCP servers
  can make prompts longer: in the log, `N tools: X tokens` is the length of the whole prompt, so
  compare it with and without them.

Checked with opencode 2.4.3 in an isolated setup. A fake server recorded the requests: variants,
titles, and background summaries on and off. `pf-server` on a synthetic Qwen checkpoint, with canned
replies, reused the conversation at every step. It has not been run on the real weights yet. The
1.19.6 numbers come from its source code.

### Claude Code

Claude Code speaks the Anthropic format. A wrapper script (give it another name than `claude`):

```sh
#!/bin/sh
unset ANTHROPIC_API_KEY
export ANTHROPIC_BASE_URL="http://127.0.0.1:8080"
export ANTHROPIC_AUTH_TOKEN="pf-local"
export ANTHROPIC_MODEL="pf"
export ANTHROPIC_DEFAULT_OPUS_MODEL="pf" ANTHROPIC_DEFAULT_SONNET_MODEL="pf" ANTHROPIC_DEFAULT_HAIKU_MODEL="pf"
export CLAUDE_CODE_SUBAGENT_MODEL="pf"
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
export API_TIMEOUT_MS=3000000
exec claude "$@"
```

Its system prompt and tool definitions are long (tens of thousands of tokens): start the server with
`-c 100000` or more, and expect the first request to prefill for a few minutes. Later requests, and
new sessions after the system block is checkpointed, start from the cache.

### Pi

Add a provider to `~/.pi/agent/models.json`:

```json
{
  "providers": {
    "picoforge": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "pf-local",
      "compat": {
        "supportsStore": false,
        "supportsDeveloperRole": false,
        "supportsReasoningEffort": true,
        "supportsUsageInStreaming": true,
        "maxTokensField": "max_tokens"
      },
      "models": [{
        "id": "pf", "name": "picoforge Qwen3.8", "reasoning": true, "input": ["text"],
        "contextWindow": 100000, "maxTokens": 32768,
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}
      }]
    }
  }
}
```

### Any OpenAI SDK

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="pf-local")
r = client.chat.completions.create(model="pf", messages=[{"role": "user", "content": "Hi"}])
print(r.choices[0].message.content)
```

## Tests

`make test-pf-server-model` runs both formats, tool calls, the exact replay and the checkpoints on
the synthetic checkpoint (under the GPU lock). Canned replies (`--script`) stand in for the model
where the text matters; real generations check that a restored state decodes the same tokens.
`make test-ink2` and `make test-ink2-model` do the same for Inkling, on a tiny fixture and on the real
weights. `tests/m5_server_check.py MODEL OUT_DIR` checks Mistral 5 on the real weights (under the GPU
lock): both formats, tool calls streamed or not, reasoning on and off, the reuse of the live state,
and a checkpoint read after a restart.
