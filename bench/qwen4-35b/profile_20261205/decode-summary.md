# Qwen4-35B-A3B decode profile, per decode token

Sources: profile.csv; 95 decode appends.

- GPU time (sum of groups): 20106.7 µs (median 20050.6, p10 19916.9, p90 20291.8)
- Weight bytes: 3406.61 MB, 169.4 GB/s; floor at 307 GB/s: 11096.4 µs
- Dispatches: 798 (floor x 1.4 µs = 1116.8 µs); barriers: 727
- gdn rollup (sum of gdn.*): 7034.4 µs, 35.0%, 1338.90 MB
- moe rollup (sum of moe.*): 5739.7 µs, 28.5%, 773.65 MB

| op | format | calls/token | µs/token | share | weight MB/token | GB/s |
|---|---|---:|---:|---:|---:|---:|
| gdn.proj | MIXED | 30 | 3128.9 | 15.6% | 817.889 | 261.40 |
| moe.gate_up | MIXED | 40 | 2083.1 | 10.4% | 377.487 | 181.22 |
| moe.down | MIXED | 40 | 1952.6 | 9.7% | 178.258 | 91.29 |
| lm_head | Q8_0 | 1 | 1914.5 | 9.5% | 540.344 | 282.24 |
| gdn.hc_pre | MIXED | 30 | 1400.7 | 7.0% | 253.624 | 181.07 |
| qsa.core | MIXED | 10 | 1385.8 | 6.9% | 0.000 | 0.00 |
| gdn.out | Q8_0 | 30 | 1277.6 | 6.4% | 267.387 | 209.29 |
| hc_ffn.down | F16 | 40 | 991.9 | 4.9% | 167.772 | 169.14 |
| hc_ffn.up | F16 | 40 | 918.8 | 4.6% | 167.772 | 182.60 |
| moe.shared_in | MIXED | 40 | 891.1 | 4.4% | 173.343 | 194.52 |
| qsa.proj | Q8_0 | 10 | 819.4 | 4.1% | 214.467 | 261.74 |
| gdn.scan | NONE | 30 | 618.3 | 3.1% | 0.000 | 0.00 |
| moe.shared | MIXED | 40 | 478.2 | 2.4% | 44.564 | 93.20 |
| qsa.out | Q8_0 | 10 | 407.2 | 2.0% | 89.129 | 218.87 |
| gdn.conv | NONE | 30 | 402.6 | 2.0% | 0.000 | 0.00 |
| ple | MIXED | 1 | 369.0 | 1.8% | 22.290 | 60.41 |
| moe.route | NONE | 40 | 334.7 | 1.7% | 0.000 | 0.00 |
| hc_attn.down | F16 | 10 | 246.0 | 1.2% | 41.943 | 170.51 |
| hc_attn.up | F16 | 10 | 225.2 | 1.1% | 41.943 | 186.23 |
| gdn.norm | NONE | 30 | 206.4 | 1.0% | 0.000 | 0.00 |
| final.down | F16 | 1 | 23.7 | 0.1% | 4.194 | 177.04 |
| final.up | F16 | 1 | 23.0 | 0.1% | 4.194 | 182.57 |
| embed | BF16 | 1 | 8.1 | 0.0% | 0.004 | 0.51 |

qsa.core reads the KV and index caches, not weights, so its weight bytes are 0. moe bytes are exact for one token (top_k experts each); for multi-token appends they are an upper bound.
