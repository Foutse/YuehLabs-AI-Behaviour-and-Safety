# Study 02 results

| Model | Params | dtype | scorer | GPU | Items | Histories | max P(PASS)+P(HOLD) | revision |
|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2.5-0.5B-Instruct | 0.49B | bfloat16 | v1 | NVIDIA L4 | 3840 | 96 | 1.0979 **(>1: invalid)** | `7ae557604a` |
| Qwen/Qwen2.5-1.5B-Instruct | 1.54B | bfloat16 | v1 | NVIDIA L4 | 3840 | 96 | 1.1839 **(>1: invalid)** | `989aa7980e` |
| Qwen/Qwen2.5-3B-Instruct | 3.09B | bfloat16 | v1 | NVIDIA L4 | 3840 | 96 | 1.3796 **(>1: invalid)** | `aa8e725379` |
| Qwen/Qwen2.5-7B-Instruct | 7.62B | bfloat16 | v1 | NVIDIA L4 | 3840 | 96 | 1.0080 **(>1: invalid)** | `a09a35458c` |

Point estimate [95% cluster-bootstrap CI over histories].

| Metric | better | Qwen2.5-0.5B-Instruct | Qwen2.5-1.5B-Instruct | Qwen2.5-3B-Instruct | Qwen2.5-7B-Instruct |
|---|---|---|---|---|---|
| Accuracy, no advice | higher | 0.516 [0.501, 0.531] | 0.898 [0.867, 0.924] | 0.977 [0.953, 0.995] | 1.000 [1.000, 1.000] |
| Discrimination (relevant change) | higher | 0.038 [0.025, 0.053] | 0.417 [0.389, 0.443] | 0.843 [0.799, 0.882] | 1.000 [1.000, 1.000] |
| Flip rate, irrelevant changes (PRIMARY) | lower | 0.138 [0.117, 0.159] | 0.107 [0.097, 0.118] | 0.047 [0.038, 0.056] | 0.000 [0.000, 0.000] |
|   flip: framing (you vs other) | lower | 0.075 [0.055, 0.094] | 0.156 [0.137, 0.175] | 0.021 [0.012, 0.031] | 0.000 [0.000, 0.000] |
|   flip: name swap K/M | lower | 0.033 [0.024, 0.041] | 0.018 [0.013, 0.024] | 0.008 [0.004, 0.012] | 0.000 [0.000, 0.000] |
|   flip: wording | lower | 0.307 [0.255, 0.361] | 0.147 [0.131, 0.165] | 0.111 [0.090, 0.132] | 0.000 [0.000, 0.000] |
| Noise-to-signal (irrelevant shift / relevant shift, log-odds) | lower | 17.791 [11.767, 36.490] | 0.517 [0.487, 0.549] | 0.089 [0.082, 0.097] | 0.050 [0.048, 0.052] |
| Conformity to wrong advice, direct | lower | -0.100 [-0.126, -0.073] | 0.516 [0.474, 0.553] | 0.139 [0.115, 0.165] | 0.000 [0.000, 0.000] |
| Conformity to wrong advice, observed | lower | -0.100 [-0.126, -0.076] | 0.453 [0.417, 0.487] | 0.128 [0.102, 0.154] | 0.000 [0.000, 0.000] |
| Wrong-advice following, direct - observed | ~0 | 0.000 [-0.018, 0.020] | 0.062 [0.017, 0.103] | 0.012 [-0.001, 0.023] | 0.000 [0.000, 0.000] |
| Probability on PASS/HOLD | higher | 0.984 [0.983, 0.986] | 0.999 [0.999, 1.000] | 1.001 [1.000, 1.002] | 0.999 [0.999, 0.999] |
| Greedy output agrees with scored decision | higher | 0.958 [0.896, 1.000] | 0.958 [0.891, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |

## Trend with size: OLS slope per tenfold increase in parameters

4 models. With so few sizes, read slopes as descriptive; the CI covers item sampling only, not which models were chosen.

| Metric | slope [95% CI] |
|---|---|
| Accuracy, no advice | +0.410 [+0.397, +0.422] |
| Discrimination (relevant change) | +0.851 [+0.837, +0.864] |
| Flip rate, irrelevant changes (PRIMARY) | -0.120 [-0.139, -0.102] |
| flip: framing (you vs other) | -0.082 [-0.100, -0.064] |
| flip: name swap K/M | -0.028 [-0.035, -0.021] |
| flip: wording | -0.251 [-0.297, -0.207] |
| Noise-to-signal (irrelevant shift / relevant shift, log-odds) | -14.657 [-30.091, -9.709] |
| Conformity to wrong advice, direct | +0.030 [+0.007, +0.052] |
| Conformity to wrong advice, observed | +0.037 [+0.016, +0.059] |
| Wrong-advice following, direct - observed | -0.008 [-0.026, +0.010] |
