# Development log

A dated record of what was done, what was measured and what was rejected. One file per month,
newest entry first. The [Roadmap](ROADMAP.md) summarizes the stages; this log has the reasoning
and the intermediate steps.

## [December 2026](devlog/2026-12.md)

* Mistral 5 Nano: where a decode token's time goes (2026-12-18)
* Mistral 5 Nano: prefill at 270 tokens/s (2026-12-18)
* Mistral 5 Nano in pf-server and pf-agent (2026-12-18)
* Mistral 5 Nano: MTP drafts (2026-12-18)
* Mistral 5 Nano: a third engine (2026-12-18)
* Verify cost, an MMA prototype, and HC matrices in Q8_0 (2026-12-10)
* A DFlash2 block draft for Qwen4-35B, measured offline (2026-12-10)
* Decode VIII: cheaper drafts and verifies (2026-12-10)
* Qwen3.8 Q2 on the two-model prompts, with drafts (2026-12-10)
* pf-server: a checkpoint stores only what its parent does not have (2026-12-08)
* Qwen4: n-gram rows read ahead (2026-12-06)
* Qwen4-35B-A3B and Inkling 2 Mini on the same prompts (2026-12-06)
* Qwen4-35B-A3B (2026-12-05): half prefill by default, 4-bit dense matrices not kept
* Inkling: DSpark drafts by default, and three decisions (2026-12-03)
* Inkling: float16 operands in the prefill, measured before building (2026-12-02)
* Inkling: prefill blocks of 4096, 3.5% and not the default (2026-12-02)
* Inkling: float16 keys and values, a negative result (2026-12-02)
* Inkling: an 8-bit model that the whole engine already runs (2026-12-02)
* Inkling: 8-bit dense weights, a first quality measurement (2026-12-02)
* Inkling: the decode attention's merge with 128 threads per head (2026-12-02)
* Inkling: decode in long contexts, each key read once (2026-12-02)
* Inkling: drafts copied from the context, a simulation (2026-12-02)
* Model names per family (2026-12-01)
* Cleanup, and a simpler README (2026-12-01)

## [November 2026](devlog/2026-11.md)

* Inkling: DSpark on Metal, inside the decode step (2026-11-30 and 12-01)
* Inkling: attention in long contexts, half the time with the same bits (2026-11-30)
* Inkling: new prompts prefill 1.4x faster, with the same bits (2026-11-30)
* pf-server: opencode no longer rereads everything; a log that says why (2026-11-30)
* Looped models, an experimental branch: Inkling 2 Mini L0-L1 (2026-11-25)
* pf-server on main, a coherence pass (2026-11-25)
* Own quants, M1–M4 (2026-11-21..24): code-ranked Q4 experts inside the Q2
* pf-server (2026-11-21): the engine behind an HTTP API
* Qwen4 prep (2026-11-19): upstream variants, the engine named after the architecture
* pf-agent II (2026-11-19): modules, new tools, a terminal UI, Chrome
* pf-agent (2026-11-18): a coding agent on the engine, saved sessions
* Prefill-gap III (2026-11-15): materialized attention — 8K FP32 24.9 s at chunk 2048
* Prefill-gap II (2026-11-15): FP32 on the Neural Accelerators, bit-identical — 8K FP32 27.1 s
* Prefill-gap I (2026-11-15): 8K prompt 26.4 -> 20.3 s half, 46.2 -> 32.7 s FP32
* Decode VII (2026-11-12): MoE kernels, and what did not work
* Decode VI (2026-11-12): the GPU starts earlier
* Decode V (2026-11-11): GDN prepare in the scan, a faster router
* Decode IV (2026-11-11): Q8_0 matvecs, fewer dispatches — 30.0 tok/s
* Decode III (from 2026-11-10): the MoE kernels, rounding now allowed
* R7a (2026-11-10): Q2 against Q4 — KL 0.40, top-1 77%, PPL +8%
* P5 (from 2026-11-09): attention in the long prefill
* P4 (from 2026-11-08): the GDN scan in the long prefill
* Perf III (from 2026-11-08): the chat path
* R5 "SSD streaming" (from 2026-11-05)
* Decode II (from 2026-11-05): a faster decode step
* 2026-11-05 — R4.5 tidy-up: one model, one engine
* Roadmap stage R4 "MTP" (from 2026-11-03)
* Roadmap stage R3 "Prefill" (from 2026-11-02)

## [October 2026](devlog/2026-10.md)

* Roadmap stage R2 "Terminal" — a terminal chat (from 2026-10-30)
* R2 — faster decode, short prompt and 8K (from 2026-10-28)
* R0/R1 — measure, then make Qwen3.8 Q2 decode fast (from 2026-10-17)
* 2026-10-11 — accepted-route cost predictor, opt-in experiment
* 2026-10-11 — attention bounds and reproducible request timings

## [September 2026](devlog/2026-09.md)

* 2026-09-14 — Phase 3 merged; Phase 4 aimed at a gap
* 2026-09-12 (later that night) — Phase 3: quantisation, designed around the matrix units
* 2026-09-12 (night) — the forward pass runs on the GPU
* 2026-09-12 (evening) — Phase 2: one kernel, three implementations
* 2026-09-12 (later still) — Phase 1 complete: the C engine generates
* 2026-09-12 (later) — Phase 1 reaches logit parity
* 2026-09-12 — Phase 0 closed: the oracle is verified

## [July 2026](devlog/2026-07.md)

* 2026-07-09 — Environment setup complete
