# Glossary

The documents of this repository use these terms with these meanings. A term defined here is not
replaced by a paraphrase elsewhere.

## Inference

| Term | Meaning |
|:-|:-|
| Token | The unit of text a model reads and writes. Each model has its own tokenizer, so token counts of different models are not comparable. |
| Logits | The model's score for every possible next token, before a token is chosen. |
| Prefill | Processing the prompt: every prompt token goes through the model, and the result is the state from which decoding starts. Compute-bound. Reported in seconds or tokens/s. |
| Decode | Generating the reply one token at a time. Each token reads most of the resident weights once, so decode is bound by memory bandwidth. Reported in tokens/s. |
| TTFT | Time to first token: from the request to the first generated token. It includes the prefill. |
| Greedy decoding | Always choosing the token with the highest logit. Deterministic. Tests and benchmarks use it. |
| Sampling | Choosing the next token at random from the most likely ones (temperature, top-k, top-p). The chat uses it. |
| Context | The largest number of tokens, prompt plus reply, a session can hold. Set with `-c`. |
| K/V cache | The attention keys and values of the tokens already processed, kept so they are not recomputed. |
| Recurrent state | The state a Gated DeltaNet layer carries from one token to the next. It cannot be rewound to an earlier position. |
| Speculative decoding | A cheaper model proposes several next tokens (drafts); the main model verifies them in one pass and rejects the first that differs from its own choice. Under greedy decoding the output is identical to plain decoding. |
| Draft | A token proposed by speculative decoding and not yet verified. |
| MTP | Multi-token prediction: the draft layer stored in the Qwen and Mistral 5 checkpoints. |
| DSpark | The draft model published with Inkling 2 Mini. |
| Checkpoint (server) | A saved model state on disk, found again by the token prefix that produced it. |

## Models

| Term | Meaning |
|:-|:-|
| Qwen4 engine | The code in `src/qwen4_*`. It runs the `qwen4exp` architecture, which covers Qwen3.8 Flash Next and Qwen4 35B A3B. |
| Inkling engine | The code in `src/ink2_*`. It runs the `inkling2_loop` architecture. |
| MoE | Mixture of experts: a layer with many small feed-forward networks (experts), of which a router runs a few per token. |
| Routed expert, shared expert | A routed expert runs only when the router selects it. The shared expert runs for every token. |
| GDN | Gated DeltaNet: a recurrent layer that replaces attention in most Qwen layers. |
| QSA | Qwen's gated sparse attention. An indexer selects the blocks of earlier tokens the attention reads. |
| HC | Hyper-connections: Qwen carries several residual streams and mixes them with low-rank matrices. |
| N-gram table | Qwen's embedding table indexed by short token sequences. It is read from the SSD. The source code calls it PLE. |
| Looped transformer | A model that applies a block of stored layers several times per token. Inkling runs layers 6 to 17 three times. |
| Dense weights | Weights used for every token, as opposed to routed experts. |

## Files and formats

| Term | Meaning |
|:-|:-|
| GGUF | The model file format. picoforge reads all shapes from its metadata. |
| Q2, Q4 | Qwen3.8 files whose routed experts are stored at about 2 or 4 bits per weight. |
| Code5, Code10 | Q2 files in which the 5% or 10% of experts most used for code are stored at 4 bits. Only picoforge reads this layout. |
| BF16, F16, FP32, FP64 | Floating-point formats of 16, 16, 32 and 64 bits. BF16 and F16 differ in how the 16 bits are split. |
| Half | Prefill with 16-bit operands in the large matrix products. Faster, with slightly different logits. |
| Model change | Any change to the stored weights or their precision. It produces a different model and is measured as one (see [Testing](TESTING.md#model-changes)). |
| GiB, GB | File sizes and memory use are in GiB (2^30 bytes). GB (10^9 bytes) is used only for hardware ratings and bandwidth (64 GB, 307 GB/s). |

## Correctness

| Term | Meaning |
|:-|:-|
| Reference (oracle) | An independent Python implementation in FP32 under `tools/`. It defines the expected result. |
| Golden | Reference logits saved to a file and compared against in tests. |
| Gate | A test that must pass before a change is accepted. G0 to G3 are defined in [Testing](TESTING.md#gates). |
| Exact kernel | A GPU kernel that sums in the same order as the CPU path. A fast kernel may reorder the sums, within a measured tolerance. |
| Same bits | Two runs produce bit-identical logits. Stronger than "same tokens". |
| KL, top-1, PPL | Measures of how close two models are on the same text: divergence between their predictions, how often they choose the same token, and perplexity. |
| Bits per byte | How well a model predicts a text, per byte of text. Independent of the tokenizer. Lower is better. |

## Measurement

| Term | Meaning |
|:-|:-|
| Protocol | The measurement rules in [Benchmarks](BENCHMARKS.md): 3 warm-ups, 20 measured runs, median with p10 and p90. |
| Pilot | A measurement with fewer runs than the protocol requires. Labelled as such. |
| A/B pair | Two builds measured in alternation on the same machine state. Used during optimization; not a protocol figure. |
| Reference machine | MacBook Pro 14", M5 Pro, 64 GB. Every number in the repository comes from it. |
| Stage | A unit of work with a measurable exit, listed in the [Roadmap](ROADMAP.md). |
