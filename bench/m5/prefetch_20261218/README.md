# Mistral 5 Nano: next-layer expert prefetch, measured (2026-12-18)

Single runs under the GPU lock and the guarded launcher.

| Run | What | Result |
|:-|:-|:-|
| `predict1` | `predict.py` (FP32 reference, 28-token prompt): layer l+1's router applied to the streams read before block l | 65.7% of the next MoE layer's experts predicted |
| `pf4k_on`, `pf4k_off` | `build/m5_gpu`, 4096-token prompt, then 128 tokens; the prediction computed at each MoE gate, a thread reading the predicted experts under the pool's lock | 31.9 tok/s with the prefetch, 33.9 without; outputs bit-identical |

The prefetch cost one F32 router read per block (about 0.7 ms per token), read the wrong third of
its predictions, and held the pool's lock while reading, so the next gate waited for it. Removed.
Timing breakdown of a warm one-row decode step (scratch builds, outputs wrong on purpose):
27.8 ms complete; 23.1 ms with the expert gates not waiting; 19.0 ms without the experts; 23.3 ms
with every gate answered at once: the gates' cost is the pool's reads of missing experts.
