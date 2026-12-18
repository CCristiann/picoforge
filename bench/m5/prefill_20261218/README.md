# Mistral 5 Nano: prefill (2026-12-18)

MacBook Pro M5 Pro (20-core GPU, 64 GB), AC power. Every run under `tools/qwen4_gpu_lock.py` and the
guarded launcher. Model: `models/Mistral-5-Nano/Mistral-5-Nano.gguf` (docs/weights.lock). Single runs.
Prompts: the first 4096 or 12001 tokens of docs/SERVER.md + DESIGN.md + USAGE.md + src/pf_tools.c
(`build/m5_gpu`, expert pool filled in the background unless noted). "GPU" includes the waits on the
expert gates; "reads" is the host time in the pool's reads.

## Where the time went (before)

| Run | What | Result |
|:-|:-|:-|
| `pre_base_4k`, `pre_base_12k` | commands of 128 tokens, the experts as one weight row per simdgroup run over the expert's pairs | 4096 tokens 106 tok/s (GPU 38.7 s, 51,827 misses, 9.9 s reads); 12001 tokens 103 tok/s (116 s) |
| `kbp128`, `kbp512`, `kbp1024` | `tests/m5_kbench.m`, `M5_KB_PREFILL`: one command's kernels, 10 random experts per token | dense GEMMs 1.15-1.23 ms per token; experts 6.2-6.6 ms per token |
| `pre_c128`-`pre_c1024` | larger commands with those kernels and the LRU pool | 106 / 85 / 92 / 90 tok/s for 128 / 256 / 512 / 1024: the LRU evicts what the next command needs once a command's experts outnumber the slots (256: 100,711 misses); logits bit-identical |

## The change

| Run | What | Result |
|:-|:-|:-|
| `kbq128`-`kbq2048` | the experts as grouped GEMMs on simdgroup matrices (`m5_expert_mm`, tiles of 32 rows x up to 32 pairs of one expert) | 6.72 / 1.87 / 0.97 / 0.90 ms per token for 128 / 512 / 1024 / 2048 tokens |
| `pre_e128`-`pre_e2048` | the grouped GEMM and a cyclic pool order in prefill (the layer just finished is evicted first) | 127 / 231 / 270 / 280 tok/s for 128 / 512 / 1024 / 2048 on 4096 tokens; misses 24,954 at 1024 |
| `p12k`, `p4k_new`, `p4k_new2` | commands of 1024; the whole prompt in the cyclic order | decode after it 26.5 tok/s (12K) and 28.2-29.3 (4K): the pool ends with the early layers' experts |
| `p4k_tail`, `p12k_tail` | the final code: the prompt's last 128 tokens in a command that keeps its experts | 4096 tokens 272 tok/s, decode after 33.0 tok/s; 12001 tokens 266 tok/s (45.1 s), decode 32.6 tok/s |
| `p12k_old` | the previous binary, 4096 tokens | prefill 95.9 tok/s, decode after 33.3 tok/s |

## Accuracy

| Run | What | Result |
|:-|:-|:-|
| `g3_emm` | the 28-token chat prompt through the new prefill, against the C CPU forward (`bench/m5/bringup_20261218` cpu1) | scaled max error 1.6e-6 (the previous prefill 2.2e-6), same top-5 |
| `ref_old_*`, `ref_new_*`, `kl_1024.txt` | 4 sequences of 1024 tokens, previous and new prefill, against the original weights run in FP32 | KL 5e-9 / 8e-8 / 9e-6 / 1.6e-4 for both, same top-1; the two differ by 1.5e-6 to 1.6e-3 (scaled) |

## In use

| Run | What | Result |
|:-|:-|:-|
| `oc2` | opencode 2.5.1 (`opencode run`, isolated config and data, `oc_check.py`) against pf-server, context 65536: read a file, write the sum, answer | first prompt 12,824 tokens read in 51.9 s (254 tok/s); read and write calls, the right answer; its title request then the conversation again from a 12,878-token checkpoint in 2.0 s |
| `server3` | `tests/m5_server_check.py` | 14 of 14 checks |
| `pf_after`, `pf_c128`, `pf_c1024` | `pf` with drafts, 600 tokens of code (a 34-token prompt) | same text as plain decoding; 45.6-47.7 tok/s whatever the command size (49-50 in the morning's runs: the same drop with commands of 128) |

An earlier opencode run, before this change (`oc1_before`), failed on the same 12,824-token prompt:
`router event never came` while the system compressor grew to about 25 GiB (its memory samples are
of the driver script, not of the server). It did not recur here, and its cause is not established.
