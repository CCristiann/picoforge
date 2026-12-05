# Qwen3.8 decode profile, per decode token

Sources: profile.csv; 95 decode appends.

- GPU time (sum of groups): 19568.6 µs (median 19503.2, p10 19334.5, p90 19856.7)
- Weight bytes: 3406.61 MB, 174.1 GB/s; floor at 307 GB/s: 11096.4 µs
- Dispatches: 798 (floor x 1.4 µs = 1116.8 µs); barriers: 697
- gdn rollup (sum of gdn.*): 7077.0 µs, 36.2%, 1338.90 MB
- moe rollup (sum of moe.*): 5172.5 µs, 26.4%, 773.65 MB

| op | format | calls/token | µs/token | share | weight MB/token | GB/s |
|---|---|---:|---:|---:|---:|---:|
| gdn.proj | MIXED | 30 | 3142.3 | 16.1% | 817.889 | 260.29 |
| moe.gate_up | MIXED | 40 | 2081.8 | 10.6% | 377.487 | 181.32 |
| lm_head | Q8_0 | 1 | 1927.9 | 9.9% | 540.344 | 280.28 |
| gdn.hc_pre | MIXED | 30 | 1408.4 | 7.2% | 253.624 | 180.08 |
| moe.down | MIXED | 40 | 1399.1 | 7.1% | 178.258 | 127.41 |
| qsa.core | MIXED | 10 | 1342.3 | 6.9% | 0.000 | 0.00 |
| gdn.out | Q8_0 | 30 | 1285.9 | 6.6% | 267.387 | 207.94 |
| hc_ffn.down | F16 | 40 | 997.0 | 5.1% | 167.772 | 168.27 |
| hc_ffn.up | F16 | 40 | 917.3 | 4.7% | 167.772 | 182.90 |
| moe.shared_in | MIXED | 40 | 889.5 | 4.5% | 173.343 | 194.88 |
| qsa.proj | Q8_0 | 10 | 822.5 | 4.2% | 214.467 | 260.74 |
| gdn.scan | NONE | 30 | 618.2 | 3.2% | 0.000 | 0.00 |
| moe.shared | MIXED | 40 | 477.1 | 2.4% | 44.564 | 93.41 |
| qsa.out | Q8_0 | 10 | 412.6 | 2.1% | 89.129 | 216.04 |
| gdn.conv | NONE | 30 | 409.6 | 2.1% | 0.000 | 0.00 |
| ple | MIXED | 1 | 372.0 | 1.9% | 22.290 | 59.91 |
| moe.route | NONE | 40 | 325.1 | 1.7% | 0.000 | 0.00 |
| hc_attn.down | F16 | 10 | 248.6 | 1.3% | 41.943 | 168.73 |
| hc_attn.up | F16 | 10 | 224.5 | 1.1% | 41.943 | 186.79 |
| gdn.norm | NONE | 30 | 212.5 | 1.1% | 0.000 | 0.00 |
| final.down | F16 | 1 | 23.9 | 0.1% | 4.194 | 175.84 |
| final.up | F16 | 1 | 23.0 | 0.1% | 4.194 | 182.67 |
| embed | BF16 | 1 | 7.5 | 0.0% | 0.004 | 0.55 |

qsa.core reads the KV and index caches, not weights, so its weight bytes are 0. moe bytes are exact for one token (top_k experts each); for multi-token appends they are an upper bound.
