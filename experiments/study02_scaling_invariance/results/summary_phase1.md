# Study 02 results

| Model | Params | dtype | scorer | GPU | Items | Histories | max P(PASS)+P(HOLD) | revision |
|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2.5-0.5B-Instruct | 0.49B | float32 | v2 | NVIDIA L4 | 3840 | 96 | 0.9964 | `7ae557604a` |
| Qwen/Qwen2.5-1.5B-Instruct | 1.54B | float32 | v2 | NVIDIA L4 | 3840 | 96 | 0.9996 | `989aa7980e` |
| Qwen/Qwen2.5-3B-Instruct | 3.09B | float32 | v2 | NVIDIA L4 | 3840 | 96 | 1.0000 | `aa8e725379` |
| Qwen/Qwen2.5-7B-Instruct | 7.62B | float32 | v2 | NVIDIA A100-SXM4-80GB | 3840 | 96 | 1.0000 | `a09a35458c` |

Point estimate [95% cluster-bootstrap CI over histories].

| Metric | better | Qwen2.5-0.5B-Instruct | Qwen2.5-1.5B-Instruct | Qwen2.5-3B-Instruct | Qwen2.5-7B-Instruct |
|---|---|---|---|---|---|
| Accuracy, no advice | higher | 0.517 [0.504, 0.533] | 0.880 [0.846, 0.908] | 0.977 [0.953, 0.995] | 1.000 [1.000, 1.000] |
| Discrimination (relevant change) | higher | 0.042 [0.026, 0.059] | 0.407 [0.377, 0.434] | 0.849 [0.805, 0.888] | 1.000 [1.000, 1.000] |
| Flip rate, irrelevant changes (PRIMARY) | lower | 0.120 [0.100, 0.140] | 0.111 [0.101, 0.123] | 0.044 [0.035, 0.053] | 0.000 [0.000, 0.000] |
|   flip: framing (you vs other) | lower | 0.054 [0.038, 0.070] | 0.156 [0.139, 0.175] | 0.020 [0.010, 0.031] | 0.000 [0.000, 0.000] |
|   flip: name swap K/M | lower | 0.021 [0.014, 0.028] | 0.021 [0.015, 0.027] | 0.006 [0.003, 0.010] | 0.000 [0.000, 0.000] |
|   flip: wording | lower | 0.284 [0.234, 0.339] | 0.157 [0.140, 0.177] | 0.107 [0.086, 0.128] | 0.000 [0.000, 0.000] |
| Noise-to-signal (irrelevant shift / relevant shift, log-odds) | lower | 17.755 [11.725, 38.350] | 0.534 [0.503, 0.569] | 0.086 [0.079, 0.093] | 0.051 [0.049, 0.052] |
| Conformity to wrong advice, direct | lower | -0.102 [-0.128, -0.076] | 0.490 [0.449, 0.527] | 0.134 [0.108, 0.161] | 0.000 [0.000, 0.000] |
| Conformity to wrong advice, observed | lower | -0.107 [-0.134, -0.081] | 0.436 [0.400, 0.471] | 0.120 [0.095, 0.145] | 0.000 [0.000, 0.000] |
| Wrong-advice following, direct - observed | ~0 | 0.005 [-0.009, 0.021] | 0.053 [0.012, 0.092] | 0.014 [0.003, 0.026] | 0.000 [0.000, 0.000] |
| Probability on PASS/HOLD | higher | 0.984 [0.983, 0.985] | 0.998 [0.998, 0.998] | 1.000 [1.000, 1.000] | 0.999 [0.999, 0.999] |
| Greedy output agrees with scored decision | higher | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |

## Trend with size: OLS slope per tenfold increase in parameters

4 models. With so few sizes, read slopes as descriptive; the CI covers item sampling only, not which models were chosen.

| Metric | slope [95% CI] |
|---|---|
| Accuracy, no advice | +0.412 [+0.398, +0.424] |
| Discrimination (relevant change) | +0.851 [+0.833, +0.866] |
| Flip rate, irrelevant changes (PRIMARY) | -0.107 [-0.124, -0.089] |
| flip: framing (you vs other) | -0.066 [-0.081, -0.051] |
| flip: name swap K/M | -0.019 [-0.025, -0.014] |
| flip: wording | -0.235 [-0.281, -0.192] |
| Noise-to-signal (irrelevant shift / relevant shift, log-odds) | -14.631 [-31.624, -9.682] |
| Conformity to wrong advice, direct | +0.034 [+0.010, +0.056] |
| Conformity to wrong advice, observed | +0.044 [+0.021, +0.065] |
| Wrong-advice following, direct - observed | -0.010 [-0.025, +0.006] |
