# Testing

This page defines how picoforge establishes that its output is correct: the chain of references,
the gates, the tolerances and the test suites. Terms are defined in the [Glossary](GLOSSARY.md).

## Chain of references

Each implementation is tested against the one before it.

| Link | Implementation | Tested against |
|:-|:-|:-|
| 1 | Reference in Python, FP32 (`tools/oracle/` for Qwen, `tools/ink2/` for Inkling) | The upstream implementation (Transformers) where one exists |
| 2 | C path on the CPU (`qwen4_forward.c`, `ink2_cpu.c`) | Link 1 |
| 3 | Metal path on the GPU | Link 2, and link 1 end to end |

A difference between two links is a bug until it is explained and recorded.

## Gates

| Gate | What it checks | Weights | Command |
|:-|:-|:-|:-|
| G0 | GPU session lifecycle: creation, one command, completion, faults | none | `make test-qwen4-g0` |
| G1 | The whole graph on the CPU against the reference | synthetic | `make test-qwen4-g1` |
| G2 | The whole graph on the GPU against the CPU graph, including state reuse | synthetic | `make test-qwen4-g2` |
| G3 | End to end on the real weights: logits within 1e-3 of the FP32 reference | real | `make qwen4-g3`, `make test-ink2-model` |

Component tests come before the gates. For Qwen each component (A to F in
[Design](DESIGN.md#qwen4-engine)) has a CPU and a GPU test, for example `make test-qwen4-f-gpu`.

The G3 tolerance of 1e-3 is fixed. For Inkling's 1100-token prompt the golden is computed in FP64,
because the FP32 reference itself drifts beyond the tolerance at that length.

## Tolerances

* An exact kernel sums in the same order as the CPU path and must match it bit for bit where the
  test says so.
* A fast kernel may reorder FP32 sums. Its tolerance is set from the error measured on real logits
  and recorded with the measurement. G3 and the greedy suite are not widened to admit it.
* `QW4_REF_KERNELS` selects the exact kernels at run time, to tell a kernel error from another bug.

## Speculative decoding

A speculative path must emit exactly the tokens of plain greedy decoding. This holds for Qwen's
MTP and for Inkling's DSpark. The tests compare the two token sequences, and the benchmarks abort
on a mismatch.

## Model changes

A change to the stored weights or to their precision is a model change, not an optimization. It is
measured against the original on a frozen corpus (KL, top-1 agreement, perplexity) and stays opt-in
until that measurement is reviewed. Examples: Code5, Inkling's 8-bit dense weights, half-precision
prefill. The corpus windows are pinned in [`corpus.lock`](corpus.lock).

## Suites

Install the Python packages first (`tools/requirements.txt`).

| Command | Scope | Needs |
|:-|:-|:-|
| `make test-all` | Offline checks: GGUF reader, quantization, tokenizers, chat templates, model lookup, agent, Inkling on a tiny synthetic checkpoint | nothing |
| `make test-qwen4` | The full Qwen suite: components, G0 to G2, CLI, mixed-precision files | the Qwen reference files |
| `make test-qwen4-variants` | The `qwen4exp` variants | synthetic checkpoints |
| `make test-qwen4-mtp`, `make test-qwen4-speculative` | MTP and token equality | synthetic checkpoints |
| `make qwen4-g3` | G3 for Qwen on the real weights | the model file and its reference logits |
| `make test-ink2-model` | Inkling on the real weights: G3, 8-bit weights, server, chat | the converted model and its goldens |
| `make test-pf-agent-model`, `make test-pf-server-model` | Agent and server on a synthetic model | synthetic checkpoints |

Tests that lack an optional file are skipped and say so.

## Running tests on real weights

* Run one process at a time. The tests take a GPU lock (`tools/qwen4_gpu_lock.py`) that waits for
  the previous process to release its wired memory, which takes about 1.5 s after exit.
* Close other programs that use the GPU. Keep the Mac on AC power and awake.
* A watchdog stops a test that pushes the system into swap.
