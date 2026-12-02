# Inkling 2: larger prefill blocks (2026-12-02)

A prefill block is 2048 tokens. A tile of expert rows costs its weights once however many rows it
has, so larger blocks should cost less per token. MacBook Pro M5 Pro, AC power, one process at a
time under the GPU lock and the guarded launcher.

`blocks.py` (the test driver, 16384 tokens of repeated source text, alternating order; `driver.txt`):

| block | GPU time | tok/s | last row's logits |
|---:|---:|---:|---|
| 2048 | 30.76, 30.80 s | 532.7, 532.0 | |
| 4096 | 29.72, 29.76, 29.76, 29.88 s | 551.3, 550.6, 550.5, 548.4 | the bits of 2048 |
| 8192 | 29.74, 29.44 s | 550.9, 556.6 | the bits of 2048 |

Through `pf` (`pf.txt`, a 15342-token prompt, one run each): 524.1 tok/s with 2048, 551.0 with
`PICOFORGE_INK2_CHUNK=4096`.

So 4096 gives about 3.5% and 8192 no more. The default stays 2048: a block of 4096 doubles the
activations and adds 4096 rows to every sliding layer's cache (about 2.6 GB more by the sizes in
`ink2_gpu.m`; not measured), and Ctrl+C or a client that hangs up takes effect between blocks, so
twice as late (about 7.5 s).

What changed in the code: `pf`, `pf-agent` and `pf-server` cut the prompt in blocks of the engine's
size (`ink2_gpu_chunk`) instead of their own 2048, so `PICOFORGE_INK2_CHUNK` now does what it says
above 2048 too. Before, the engine reserved the larger blocks and never received one.
