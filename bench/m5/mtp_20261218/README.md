# Mistral 5 Nano: MTP drafts (2026-12-18)

MacBook Pro M5 Pro (20-core GPU, 64 GB), AC power, lid open. Every run under `tools/qwen4_gpu_lock.py`
and the guarded launcher. Model: `models/Mistral-5-Nano/Mistral-5-Nano.gguf` (docs/weights.lock).
Single runs: not the 20-run protocol. Each folder holds the run's stdout, stderr, conditions and,
where recorded, its memory samples.

## The draft head

| Run | What | Result |
|:-|:-|:-|
| `mtp_oracle64` | `tools/oracle/m5_mtp.py` on the trunk reference's 64 C tokens (`bench/m5/bringup_20261218`, oracle64) | first draft equal to the trunk's greedy token at 69% of 62 positions; second draft, given the first, 64% with the layer's output fed back after its final norm, 60% before; a head over the first 131072 tokens 69%, 32768 66% |
| `mtp_gpu1` | `tests/m5_mtp.c`: the Metal draft of pair 62, its cache filled by the prefill, then by the decode path | both within 2.4e-6 (relative to the largest logit) of the oracle, same top-5 (`compare.txt`) |

## The multi-row decode step

| Run | What | Result |
|:-|:-|:-|
| `base_tok`, `new_tok2` | 28-token prompt token by token, then 48 greedy tokens, before and after the multi-row kernels | logits, every block's streams and the 48 tokens bit-identical |
| `spec1`, `spec_k16` | `tests/m5_spec.c`: 40 tokens in steps of 2-4 rows keeping 1-4 (rejected rows carry wrong tokens), dense attention and `PICOFORGE_M5_TOPK=16` | every kept row bit-identical to one-by-one decoding, including the rows after each rollback |
| `spec4` | the same, 48 tokens, then steps on warm experts | GPU time per step of 1/2/3/4 rows: 26.7 / 29.9 / 35.2 / 41.1 ms |
| `kbf1`-`kbf4` | `tests/m5_kbench.m`, `M5_KB_ROWS` 1-4: one token's dense Q8_0 reads | 13.3 / 14.1 / 15.7 / 17.9 ms |
| `kbr1`-`kbr4` | the first kernel, which read each token's input once per weight row | 13.6 / 14.5 / 17.0 / 29.2 ms (rejected) |

Four weight rows per simdgroup instead of two (kernel parameter, not kept as a run folder):
13.9 / 17.1 / 19.6 / 22.5 ms for 1-4 rows (rejected).

## Speculative decoding in `pf`

600 tokens unless noted, 24 GiB pool filled in the background, draft head over 131072 tokens.

| Run | Prompt | Drafts | Decode | Kept | Text |
|:-|:-|:-|:-|:-|:-|
| `specw0` | C function, greedy | off | 36.5 tok/s | | reference |
| `specw1` | C function, greedy | 1 | 48.9 tok/s | 81% | same |
| `specw2` | C function, greedy | 2 | 49.9 tok/s | 65% | same |
| `spec_a_code` | C function, greedy | up to 3, chosen per step | 49.8 tok/s | 67% (1/2/3 drafts in 43/221/4 steps) | same |
| `spec_st0` | story, temperature 0.7, seed 42 | off | 37.3 tok/s | | reference |
| `spec_st1` | story, temperature 0.7, seed 42 | 1 | 43.0 tok/s | 51% | same |
| `spec_a_story` | story, temperature 0.7, seed 42 | up to 3, chosen per step | 42.9 tok/s | 47% (313/65/5) | same |
| `specs0`, `specs2` | story, temperature 0.7, seed 42, 300 tokens | off, 2 | 35.9, 40.3 tok/s | 41% | same |

The draft and step commands queued together (the step reads the drafts on the GPU), then the policy
with one learned scale on the measured step-cost shape; defaults (drafts on):

| Run | Prompt | Decode | Kept | Host time per step | Text |
|:-|:-|:-|:-|:-|:-|
| `spec_p_code`, `spec_p_story` | as above, queued commands | 49.2, 43.2 tok/s | 78%, 47% | 1.1, 0.8 ms (1.9, 1.0 before) | same |
| `spec_q_code`, `spec_q_story` | as above, the final policy | 49.1, 43.9 tok/s | 69%, 48% | | same |
| `mtp_gpu2`, `spec5` | `tests/m5_mtp.c`, `tests/m5_spec.c` after the change | drafts bit-identical to `mtp_gpu1`; kept rows bit-identical | | | |
| `spec_default` | `pf -m nano`, 17*23, 42 tokens, cold pool | 37.1 tok/s | 70% | | |

Experts shared by consecutive tokens (oracle64 routes): distinct experts per pair 0.81 / 0.71 / 0.65
for 2 / 3 / 4 rows, so reading each expert once per step would save at most 19-35% of the extra rows'
expert reads; not built.

Before these runs a 26 GiB pool (the previous default) filled at start reached a 32 GiB footprint;
once, the system compressed about 30 GiB within seconds, the memory pressure went to warn and the
GPU waited more than 4 s on an expert gate (`router event never came`; that folder was overwritten
by the rerun). The default is now 24 GiB (peak 30.2 GiB in `specw0`-`specw2`, pressure normal), and
the background fill stops if the pressure leaves normal or the compressor grows by 1 GiB.
