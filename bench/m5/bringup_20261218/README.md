# Mistral 5 Nano bring-up (2026-12-18)

MacBook Pro M5 Pro (20-core GPU, 64 GB), AC power, lid open. Every run under `tools/qwen4_gpu_lock.py`
and the guarded launcher. Model: `models/Mistral-5-Nano/Mistral-5-Nano.gguf` (docs/weights.lock).
Single runs unless noted: not the 20-run protocol.

| Run | What | Result |
|:-|:-|:-|
| `oracle1`, `cpu1` | 28-token chat prompt, `tools/oracle/m5_reference.py` against `build/m5_cpu` | logits within 1.8e-6 (scaled), same top-5 |
| `gpu1` | Metal decode, token by token, 2048-expert pool | logits and every block's streams within 1.7e-6 / 7e-6 of `cpu1`; greedy text equals mlx-lm's |
| `gpu2` | the same prompt through the 128-token prefill | logits within 2.2e-6 of `cpu1` |
| `cpu_k16`, `gpu_k16` | `PICOFORGE_M5_TOPK=16`: the sparse attention on the same prompt | GPU within 1.5e-6 of the CPU path |
| `gpu3` | 1000-token C prompt, then 64 tokens | prefill 96.0 tok/s (cold pool), decode 35.8 tok/s; last position against the original weights: KL < 1e-5, same top-1 |
| `gpu_long` | 3000 tokens (past top_k 2048), then 64 | prefill 106.6 tok/s, decode 33.6 tok/s, continuation coherent |
| `kb1` | `tests/m5_kbench.m`: one token's reads | dense Q8_0 268 GB/s, head 279 GB/s, experts 169 GB/s |
| `ke_m5_expert_up2_m5_expert_down3` | the kernels kept | experts 230-240 GB/s |
| `gpu5` | 1000-token prompt, then 128, new expert kernels | decode 38.7 tok/s, 25.3 ms GPU per token |
| `warm4` | 28-token prompt, then 256, 26 GiB pool filled in the background | decode 36.6 tok/s; peak footprint 31.3 GiB, memory pressure normal |

The GGUF against the original weights (`tools/oracle/m5_reference.py` on 64 C tokens against a
layer-by-layer FP32 run of the safetensors through mlx-lm PR #2203): KL mean 0.0014, median 0.0004,
same top-1 98.4%. The difference is the Q8_0 dense matrices (the experts are bit-exact).

Rejected:

| Run | What | Result |
|:-|:-|:-|
| `kb2` | experts with MXFP4 decoded by integer arithmetic (no table) | 105 GB/s (131 with either kernel alone) against 169 GB/s |
| `warm2` | 30 GiB pool filled in the background | footprint 34.5 GiB, memory pressure warn: the guard stopped the run |
| `warm3` | 30 GiB pool without the warm-up | pressure normal at 28.9 GiB, but only because the pool was not yet full |
