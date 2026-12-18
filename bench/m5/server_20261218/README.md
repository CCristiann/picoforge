# Mistral 5 Nano in pf-server and pf-agent (2026-12-18)

MacBook Pro M5 Pro (20-core GPU, 64 GB), AC power. Every run under `tools/qwen4_gpu_lock.py` and the
guarded launcher. Model: `models/Mistral-5-Nano/Mistral-5-Nano.gguf` (docs/weights.lock). Single runs.

| Run | What | Result |
|:-|:-|:-|
| `think0`-`think3` | `build/m5_gpu`, 40 greedy tokens after `<s>[MODEL_SETTINGS]...[/MODEL_SETTINGS][INST]Rispondi solo con la parola: ciao[/INST]` with no setting, `{"reasoning_effort": null}`, `"none"`, `"low"` (`prompt_ids.txt`) | it reasons with no setting, null and low; with `"none"` it answers `ciao</s>` at once |
| `server2` | `tests/m5_server_check.py`: pf-server, context 32768, checkpoints in a fresh directory (`server-1.log`, `server-2.log`: the server's own log) | 14 of 14 checks (`stdout.log`): answers in both formats, tool calls streamed and not, a tool result turned into the answer, reasoning off, the live state reused (90 of 99 and 151 of 167 tokens), a checkpoint read after a restart |
| `agent1` | `pf-agent --non-interactive --yes`, context 32768: write, compile and run a C program, answer in one line (`trace.txt`) | list, write and bash calls in order, the right answer; 192 tokens at 51.0 tokens/s |
