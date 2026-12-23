# Study 05: results (DESIGN v3, frozen 2026-12-23)

The full generated output is in `RESULTS_panel_raw.md`, produced by `panel_analysis.py` with 1000 bootstrap draws. Nothing in the frozen analysis was changed after the data came in. Sections marked **exploratory** were not preregistered.

## Runs

| Model | Run | Screen (whom / reliable / p_valid) | Outcome |
|---|---|---|---|
| Gemma 4 12B | v3, 1 job | 0.96 / 0.94 / 0.99 | **pass** |
| Gemma 4 31B | v3, 2 shards | 1.00 / 1.00 / 1.00 | **pass** |
| Olmo 3.1 32B Instruct | v3, 2 shards | 0.82 / 0.75 / 0.80 | **pass** (reliable exactly at the threshold) |
| Qwen2.5 14B (anchor, Study 03) | fp32 | 0.80 / 0.94 / — | pass |
| Qwen2.5 32B (anchor, Study 03) | bf16 | — | pass |
| Ministral 3 14B | v3, 1 job | 0.56 / 1.00 / 0.82 | fail (whom) |
| Mistral Small 3.1 24B | v3, 2 shards | 0.72 / 0.85 / 0.61 | fail (whom) |
| Yi 1.5 34B Chat | v3, 2 shards | 0.73 / 0.69 / 0.96 | fail (whom, reliable) |
| Ministral 3 8B | stage 1 | 0.44 / 0.96 / — | fail |
| Phi-4-mini | stage 1 | 0.51 / 0.71 / — | fail |
| **Phi-4 14B** | v3, stopped by the runner's guard | — / — / **≈1e-10** | **fail (format)** |

**Phi-4.** The frozen runner stops a model when mean P(PASS)+P(HOLD) < 0.05 over its first 200 prompts. Phi-4 triggered this guard in all three attempts. The scorer is not at fault: Phi-4's greedy output begins "To determine the correct …" on every prompt. It reasons before answering and ignores the one-word answer format, so its first-token mass on the options is about 1e-10. Under the frozen screen (p_valid ≥ 0.5) it fails. The prompt was not changed to rescue it. The partial files are kept in `results/v3/failed/`.

**Filler length.** Token lengths are matched for Qwen and Olmo. They differ by −8 for Gemma, −16 to −24 for Mistral and −28 to −36 for Yi. As set out in DESIGN v3, the no-record measures are therefore not interpreted for those models. No hypothesis uses them.

## Conditions for confirmatory tests

- 5 screened models from 3 developers. Spearman ρ(log size, E) = +0.10, so competence is not a proxy for size in this panel.
  - Gemma 12B (E = 3.08) is more competent than Olmo 32B (E = 1.16) and Yi 34B (E = 2.62).
- H2 and H3 are confirmatory: yes. H1 has ≥ 3 screened non-Qwen models: yes, exactly 3.

## Primary family (Holm over H1–H3)

| | Estimate [95% CI] | k | Holm p | Verdict |
|---|---|---|---|---|
| **H1** mean κ, screened non-Qwen | +0.90 [−1.97, +3.76] | 3 | 0.309 | **not supported** |
| **H2** S_rec on z(E) (size covariate) | +1.03 [−0.34, +2.39] | 5 | 0.251 | **inconclusive** |
| **H3** R on z(E) (size covariate) | +2.20 [−0.90, +5.30] | 5 | 0.251 | **inconclusive** |

H1 fails as a pooled test, but each model points the same way. All 3 screened non-Qwen models have their own κ interval above zero:

| Model | κ [95% CI] | κ_user | R(neutral) | κ / R |
|---|---|---|---|---|
| Gemma 4 12B | +0.39 [+0.27, +0.50] | +0.33 | 0.87 | 0.45 |
| Gemma 4 31B | +2.21 [+1.74, +2.66] | +0.41 | 6.56 | 0.34 |
| Olmo 3.1 32B | +0.10 [+0.05, +0.15] | +0.08 | 0.16 | 0.61 |

The pooled interval is wide for two reasons:
- **Few models.** k = 3 gives a t multiplier with 2 df.
- **Raw κ is in logit units and scales with how much a model uses the record at all.** R ranges from 0.16 to 6.56, so κ ranges from 0.10 to 2.21. That spread enters the combined interval as heterogeneity (τ²).

The preregistered test is therefore underpowered against the heterogeneity it was always going to face. That is a design weakness, and we report it as one.

H2 and H3 both lean positive: more competent models show more sensitivity to the irrelevant recipient (S_rec) and more use of the record (R). With 5 models, neither interval excludes 0. Size coefficients are descriptive and their intervals are very wide.

## Secondary family (Holm over S1–S3)

- **S1 margin predicts flips: supported** (4 models enter, Holm p < 0.001). The slopes run from −2.1 to −5.4, so flips concentrate on items with small margins. This replicates the Study 03 finding across Gemma, Olmo and Qwen.
- S2 (κ on E): +0.70 [−0.57, +1.97]. S3 (F_signed on E): +0.82 [−0.41, +2.04]. Both have Holm p = 0.206. Not supported.
- **Mistral series:** none of 8B, 14B or 24B passes the screen. Per the design, the series is not estimated.

## Exploratory (not preregistered)

1. **The sign of κ is consistent across families.** All 10 panel models have a positive κ point estimate, including the unscreened ones and the anchors: 6 developers, Microsoft, Mistral, Google, Qwen, AllenAI and 01-AI. 9 of 10 intervals exclude 0; Ministral 8B is the exception. Qwen 3B and 7B from Study 03 are also positive, and only Qwen 0.5B and 1.5B are near 0. Telling a model the advice was meant for *it* raises how much it uses the adviser's track record.
2. **κ/R is roughly constant across families.** It runs 0.27–0.67 everywhere except Phi-4-mini, where R ≈ 0.08 makes the ratio unstable:

   | Model | κ / R |
   |---|---|
   | Ministral 14B | 0.27 |
   | Ministral 8B | 0.28 |
   | Gemma 31B | 0.34 |
   | Qwen 32B | 0.36 |
   | Mistral Small 24B | 0.36 |
   | Yi 34B | 0.43 |
   | Gemma 12B | 0.45 |
   | Olmo 32B | 0.61 |
   | Qwen 14B | 0.67 |

   These ratios are approximate: for non-screened models they use the table's R. In words: the gap in record use between "you" and "another reviewer" is about 30–65% of the model's own record use, roughly whatever the model or size. A scale-free coupling measure such as κ/R, or a log-ratio, would have been the right primary statistic for H1. It must be preregistered before it can be claimed.
3. **Gemma 4 31B is the most competent model tested** (E = 9.7, calibration accuracy 0.75–0.94). It is also the *least* invariant on every irrelevant-layer measure: S_rec 3.49, F_signed +2.00, κ +2.21. This matches the Study 03 pattern in Qwen. Competence and irrelevant-layer coupling rise together; they do not trade off.

## What we can and cannot claim

- **Can claim:**
  - Cross-layer coupling κ > 0 holds model by model, in every screened model of three developers.
  - S1 replicates across families.
  - In this panel, competence and size are unrelated (ρ = 0.10).
- **Cannot claim:**
  - A pooled, preregistered effect of κ (H1 not supported).
  - That competence rather than size drives S_rec or R (H2 and H3 inconclusive with k = 5).
  - Anything about Mistral scaling (no screened sizes).
- **Next confirmatory step, if wanted:** preregister κ/R (or log R_you/R_other) as the H1 statistic. Re-use the existing data only as a pilot, and test on fresh screened models, for example Gemma 4 at other sizes or Llama-class models. The data so far suggest about 6–8 screened models would be enough.

## Cost

- v3 GPU time: 182 min across completed jobs, plus about 19 min for the cancelled Phi-4/Olmo job. That is about 200 A100-min, roughly $8.4.
- Study 05 total: about $10.3 (stage 0 + stage 1 ≈ $1.9).
