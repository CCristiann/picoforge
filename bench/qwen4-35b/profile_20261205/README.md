# Qwen4-35B-A3B: where the time goes, and the commands on the real file (2026-12-05)

One profiled run each (`--profile`, per-operator GPU time; not the benchmark protocol). Lid shut,
external displays, AC, caffeinate.

**Decode** (`decode-summary.md`, 95 tokens, no MTP): 20.1 ms of GPU time per token for 3.41 GB of
weights read, 169 GB/s of the machine's 307 (floor 11.1 ms). 798 dispatches per token. The
operators run at the rates they reach on Flash-Next (matrix reads at 180 to 280 GB/s, the 4-bit
expert kernels near 90 to 180): no operator is slow because of this model's shapes. What is left
is the cost of many small steps (the layers are 2048 wide, so most matrices are 4 to 27 MB).

**Prefill** (`prefill2k-profile.csv.gz`, 2048 tokens in two 1024 chunks): 3.62 s (566 tok/s); the
first, cold run of the process took 5.90 s. Expert GEMMs 33% (`moe.gate_up` 21%, `moe.down` 12%),
sparse attention core 13.5%, GDN projections 12.6%.

**Commands** (`server-check.json`): `pf-server` on the real file. Eight chat requests (three turns
with the reasoning sent back, a two-call tool round, thinking off, effort low, a system prompt)
had exactly the prompt token counts of the official Jinja template; replies were recognized in the
live cache (55/74, 89/106 and 297/358 tokens reused); streaming and the Anthropic route returned
reasoning and tool calls in their own fields. The terminal chat (two turns) and `pf-agent`
(read, edit, bash on a two-line file) were run once each and worked.
