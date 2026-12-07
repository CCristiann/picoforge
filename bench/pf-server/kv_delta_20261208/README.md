# Checkpoints written against an earlier one (2026-12-08)

`pf-server` saves the graph state of a conversation several times: the system block, the end of a
long prompt, the conversation when another request replaces it. Each file held the whole state, so
the keys and values of the shared tokens were stored once per file.

**Before the change**, on the files of real sessions (`existing_blocks.txt`, made by
`existing_blocks.py`: sizes and block hashes only): 8 whole states take 13087 MiB; written against
their longest prefix they would take about 5754 MiB (2.3x less). 36% to 82% of a state's non-zero
64 KiB blocks equal its parent's, bit for bit.

**After the change**, Qwen4-35B-A3B Q4, context 32768, one run through the guarded launcher
(`real_qwen4_35b.txt`, made by `delta_check.py`; AC power, conditions in the JSON file). A prompt of
13949 tokens, an unrelated request, the same prompt again, greedy, 24 new tokens:

| Entry | Written against | Size | Blocks stored | Blocks shared | Saved in |
|:-|:-|-:|-:|-:|-:|
| system block, 7108 tokens | nothing | 482 MiB | 6701 | 0 | 0.06 s |
| end of the prompt, 13948 tokens | 7108 | 469 MiB | 6491 | 5633 | 0.09 s |
| the conversation at the miss, 13972 tokens | 13948 | 132 MiB | 1102 | 11055 | 0.11 s |

The second request of the same prompt starts from the 13948-token entry (loaded with its parent in
0.08 s; 0.4 s for the request against 22.4 s cold) and writes the same 24 tokens. Save and load
times are through the OS file cache.

Not measured: Flash-Next on the real weights (the same code path; the synthetic checkpoint covers
it in `make test-pf-server-model`), and a long real agent session with the new format.
