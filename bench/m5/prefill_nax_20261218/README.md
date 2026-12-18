# Mistral 5 Nano: prefill GEMMs on the Neural Accelerators, measured (2026-12-18)

MacBook Pro M5 Pro, AC power, under the GPU lock and the guarded launcher. `tests/m5_kbench.m` with
`M5_KB_PREFILL=T`: one prefill command's dense Q8_0 GEMMs (every trunk matrix once) and the routed
experts of 28 blocks for T tokens routed to 10 random experts each. GPU ms per token, median of 5.
The kernels measured are in the commit that adds this folder and are removed in the next one.

| Kernel (T = 1024 unless noted) | Dense | Experts |
|:-|-:|-:|
| simdgroup matrices, FP32 (`m5_mm_q8`, `m5_expert_mm`: the engine's) | 1.15 | 0.97 |
| TensorOps matmul2d, FP32 operands, x read from device memory (`m5_mm_nax_q8`; experts: pairs gathered into sorted rows, `m5_expert_nax`) | 1.02 | 0.87 |
| the same, T = 512 / 2048 | 1.05 / 1.00 | 1.71 / 0.80 |
| TensorOps, both operands staged as half (a different numeric mode) | 0.90 | |
| TensorOps FP32, 128 tokens per threadgroup | 1.04 | |
| TensorOps FP32, 128 weight rows per threadgroup | 1.56 | |

The dense part is 6.6 GFLOP per token, so the FP32 kernels run at 5.7 (simdgroup) and 6.5 TFLOP/s
(TensorOps): already near the units' FP32 rate here. On the whole prefill (4096 tokens in about
15 s, of which these GEMMs are 8.7 s) FP32 TensorOps would save about 6%; not built. Half operands
would change the logits (a model change to measure first) for about 20% on the dense part.
