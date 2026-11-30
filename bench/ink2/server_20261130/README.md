# pf-server with a real opencode (2026-11-30)

opencode 1.17.7 in its `run` mode (an empty home and configuration; shell, edits and web denied)
asks about a two-file project: one tool call, then follow-up messages, and in the runs of 9617a284
a new session. Its requests: a session title first (another system prompt, no tools), then the
conversation, resent whole at every step with the reasoning. Captured from a stub server first: the
messages and tools already sent are the same in every later step, so the rereads were ours, not
opencode's.

M5 Pro, AC power, other applications open, `-c 60000`, sampled replies: one run each, not the
20-repetition protocol. The logs are the servers' own, without the lines that hold local paths; the
"before" log is in the old format.

| | Inkling, f5fc6dd8 (`inkling_before.log`) | Inkling, 9617a284 (`inkling_after.log`) | Qwen Q2, 9617a284 (`qwen_q2_after.log`) |
|---|---:|---:|---:|
| tokens read by a step after the first, of ~4.6-5.2K | all | 4 to 119 | 13 to 130 |
| time to the first token of such a step | ~13-14.5 s (tokens / prefill speed) | 0.2-0.6 s | 0.2-1.2 s |
| a new session's first agent request: first token | not run | 0.4 s (13.3 s without its checkpoint) | 0.5 s (20.1 s without) |
| checkpoint of the ~4.6K-token system block | none | 612 MiB, saved in 0.08 s, loaded in 0.07 s | 449 MiB, 0.16 s, 0.13 s |

Save and load times are through the OS file cache, not the SSD alone. A cold prompt is as fast as
before: ~350-360 tok/s on Inkling, ~220 on Qwen here. The old Qwen code was not run on real weights:
on the synthetic checkpoint, with canned replies, it already reused each step.

A client that hangs up during an Inkling prefill of 6.8K tokens: the server stops 4.3 s later, at
the end of a 2048-token block, and a retry goes on from there (`test_7_client_gone_during_the_prefill`).
