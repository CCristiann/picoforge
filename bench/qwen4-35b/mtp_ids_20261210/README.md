# Greedy drafts and verifies read back ids, not logits (2026-12-10)

With greedy decoding the runner copied every verify row (248,320 floats, about 1 MB) and every
draft row to the host and scanned them on the CPU, while the GPU waited. Plain decoding already
read back only the id of a GPU argmax (T15c). Now a verify reads back one id per row
(`qwen4_gpu_forward_verify_ids`) and a draft its id over the rows the drafts score
(`qwen4_gpu_mtp_id`, `qwen4_gpu_mtp_chain_id`). The argmax kernel is the one plain decoding uses:
ties go to the first index, as in the CPU scan, so the tokens are the same. Sampling, `--logits`
and `QW4_REF_KERNELS=argmax` keep the logits rows.

One run per cell, 128 tokens, `--mtp`, MacBook Pro M5 Pro 64 GB on AC. "Before" is the last round
of `../qsa_batch_20261210` (the commit before this one), "after" this commit. Same tokens and the
same accepted drafts in every pair (`runs.csv`).

| tok/s, with drafts | before | after |
|---|---:|---:|
| Qwen4-35B, story | 55.01 | 57.07 |
| Qwen4-35B, C code | 70.62 | 72.34 |
| Qwen4-35B, counting to 300 | 71.82 | 77.33 |
| Qwen3.8 Q2, story | 35.77 | 36.58 |
| Qwen3.8 Q2, C code | 42.49 | 43.03 |
| Qwen3.8 Q2, counting to 300 | 49.87 | 52.96 |

The counting rows of "before" are from `../mtp_policy_20261210` (the same code as
`../qsa_batch_20261210` without the batched verify, which favours "after" slightly for them).
