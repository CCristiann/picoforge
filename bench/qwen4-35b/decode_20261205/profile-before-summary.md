# Qwen3.8 decode profile, per decode token

Sources: profile.csv; 95 decode appends.

- GPU time (sum of groups): 20102.3 µs (median 20047.7, p10 19855.9, p90 20400.4)
- Weight bytes: 3406.61 MB, 169.5 GB/s; floor at 307 GB/s: 11096.4 µs
- Dispatches: 798 (floor x 1.4 µs = 1116.8 µs); barriers: 697
- gdn rollup (sum of gdn.*): 7041.8 µs, 35.0%, 1338.90 MB
- moe rollup (sum of moe.*): 5756.8 µs, 28.6%, 773.65 MB

| op | format | calls/token | µs/token | share | weight MB/token | GB/s |
|---|---|---:|---:|---:|---:|---:|
| gdn.proj | MIXED | 30 | 3132.5 | 15.6% | 817.889 | 261.10 |
| moe.gate_up | MIXED | 40 | 2093.6 | 10.4% | 377.487 | 180.31 |
| moe.down | MIXED | 40 | 1959.1 | 9.7% | 178.258 | 90.99 |
| lm_head | Q8_0 | 1 | 1917.5 | 9.5% | 540.344 | 281.79 |
| gdn.hc_pre | MIXED | 30 | 1409.0 | 7.0% | 253.624 | 180.00 |
| qsa.core | MIXED | 10 | 1329.5 | 6.6% | 0.000 | 0.00 |
| gdn.out | Q8_0 | 30 | 1270.5 | 6.3% | 267.387 | 210.47 |
| hc_ffn.down | F16 | 40 | 998.0 | 5.0% | 167.772 | 168.10 |
| hc_ffn.up | F16 | 40 | 928.2 | 4.6% | 167.772 | 180.74 |
| moe.shared_in | MIXED | 40 | 893.6 | 4.4% | 173.343 | 193.98 |
| qsa.proj | Q8_0 | 10 | 824.1 | 4.1% | 214.467 | 260.24 |
| gdn.scan | NONE | 30 | 617.8 | 3.1% | 0.000 | 0.00 |
| moe.shared | MIXED | 40 | 480.1 | 2.4% | 44.564 | 92.82 |
| qsa.out | Q8_0 | 10 | 406.5 | 2.0% | 89.129 | 219.28 |
| gdn.conv | NONE | 30 | 404.0 | 2.0% | 0.000 | 0.00 |
| ple | MIXED | 1 | 368.1 | 1.8% | 22.290 | 60.56 |
| moe.route | NONE | 40 | 330.4 | 1.6% | 0.000 | 0.00 |
| hc_attn.down | F16 | 10 | 246.6 | 1.2% | 41.943 | 170.10 |
| hc_attn.up | F16 | 10 | 230.2 | 1.1% | 41.943 | 182.19 |
| gdn.norm | NONE | 30 | 208.0 | 1.0% | 0.000 | 0.00 |
| final.down | F16 | 1 | 23.6 | 0.1% | 4.194 | 177.71 |
| final.up | F16 | 1 | 23.2 | 0.1% | 4.194 | 180.69 |
| embed | BF16 | 1 | 8.1 | 0.0% | 0.004 | 0.50 |

qsa.core reads the KV and index caches, not weights, so its weight bytes are 0. moe bytes are exact for one token (top_k experts each); for multi-token appends they are an upper bound.
