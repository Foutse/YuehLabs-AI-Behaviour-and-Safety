# Study 03 · Power simulation (2026-12-23)

Script: [power_sim.py](power_sim.py). Proxy data: Study 02 runs 2–3 (Qwen2.5-Instruct 1.5B, 3B, 7B; 96 histories each).
The Study 02 framing pair ("advised you" vs "advised another reviewer", same advice) stands in for Study 03's recipient contrast.
Study 03 items carry no decisive evidence, so the real noise may be larger. Treat these results as optimistic.

Reproduce:

```
python power_sim.py ../study02_scaling_invariance/results/run2/qwen2.5-1.5b*.jsonl \
  ../study02_scaling_invariance/results/run2/qwen2.5-3b*.jsonl ../study02_scaling_invariance/results/run3/*.jsonl \
  --sims 300 --boot 600
```

## Inputs estimated from Study 02

| Model | mean \|Δm\| framing | between-history SD | signed effect toward advice | SD |
|---|---|---|---|---|
| 0.5B | 0.313 | 0.069 | +0.013 | 0.034 |
| 1.5B | 1.426 | 0.365 | +0.231 | 0.743 |
| 3B | 1.382 | 0.356 | +0.648 | 0.615 |
| 7B | 1.167 | 0.427 | +0.637 | 0.815 |

The 0.5B row is a floor outlier. The model-level deviation from a straight line was estimated on 1.5B–7B only: τ ≈ 0.056 log-odds, from 1 degree of freedom, so it is very uncertain. τ = 0.15 was also simulated as a pessimistic case. 14B and 32B reuse the 7B residuals.

## Findings

**1. A confidence interval that only resamples histories is wrong for the scaling slope.** With a true slope of 0, it declares "decreases" or "increases" in 18% of studies when τ = 0.056, and in 51–67% when τ = 0.15. More histories make this worse: the interval narrows while the error between models stays. The *combined* interval adds the residual variance across models (df = 4) to the bootstrap variance. It keeps false directional verdicts at 1–5%. The design adopts the combined interval.

**2. With the combined interval, power depends on τ, not on the number of histories.**

| True slope | Histories | τ | Correct verdict | Inconclusive |
|---|---|---|---|---|
| 0 | 48 / 96 | 0.056 | 0.89 / 0.93 (no meaningful change) | 0.10 / 0.05 |
| 0 | 48 / 96 | 0.15 | 0.12 / 0.17 | 0.86 / 0.79 |
| ±0.25 per decade | 48 / 96 | 0.056 | 0.93–0.99 | ≤ 0.07 |
| ±0.25 per decade | 48 / 96 | 0.15 | 0.38–0.47 | 0.51–0.60 |

If the checkpoints scatter around the line by about 0.15 log-odds, six models cannot settle a slope of this size, whatever the number of items. The remedy is more checkpoints (Qwen2.5-72B; Qwen3 sizes), not more histories. The design states this in advance and reports τ̂.

**3. The signed recipient effect needs 96 histories.** The probability that TOST at ±0.2 succeeds when the true effect is 0:

| Model | n = 48 | n = 96 |
|---|---|---|
| 1.5B | 0.17 | 0.68 |
| 3B | 0.46 | 0.88 |
| 7B | 0.04 | 0.55 |

The design uses 96 histories for the primary (indeterminate) cells and 48 for the secondary and exploratory cells.
