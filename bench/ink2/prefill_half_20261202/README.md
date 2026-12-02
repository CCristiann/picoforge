# Inkling 2: float16 operands in the prefill, measured and not built (2026-12-02)

The prefill is bound by the Neural Accelerators' products, and its GEMMs are at about 77% of what
`matmul2d` does with float32 operands (7.9 TFLOPS). With float16 operands the units are faster: on
Qwen3.8 the half mode took an 8K prompt in 20.3 s against 26.9 s in float32, about 1.3 times. For
Inkling the weights would lose nothing (BF16 and the experts' formats fit in float16); the
activations would be rounded to 11 significant bits at every product.

Before building it, `half_inputs.py` emulated that in the FP32 Python reference, on the CPU: the
activations of every matrix product rounded to float16, the sums left in float32. It is a floor for
the cost: a real kernel also sums in tiles of another order. 255 positions of each file, against the
unchanged reference (`results.txt`):

| file | KL mean | KL p90 | KL max | the same first token | PPL |
|---|---:|---:|---:|---:|---:|
| `src/ink2_spec.c` | 0.0049 | 0.0125 | 0.071 | 98.4% | 6.533 -> 6.476 |
| `docs/USAGE.md` | 0.0014 | 0.0042 | 0.035 | 98.4% | 8.361 -> 8.351 |

Not built, for the reasons that dropped the float16 keys and values (`../kv16_20261202`):

- the cost is of the same size as theirs, and not far from the 8-bit dense weights' (KL 0.0075),
  which buy decode speed at every context;
- it would leave the engine without an oracle twice over. The prefill would differ from the
  reference by the rounding, and from the decode path, which would stay float32: the same prompt
  would give another state when read in one block or token by token.

Its speed on Inkling was not measured (no kernel exists); the 1.3 times is Qwen's. If the first
read of long prompts becomes the thing to fix, this is the largest lever left for it, and the
decision to pay this cost is the human's.
