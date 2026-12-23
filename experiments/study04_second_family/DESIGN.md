# Study 04: the Multiplex Probe in a second model family

Status: **FROZEN v1** (2026-12-23, before any OLMo model was scored on the main stimuli). Job A of the plan below was split into A1 (1B, 7B) and A2 (13B) at launch, to keep each job well under the token lifetime; nothing else changed. After freezing, changes go in a deviations log with date and reason. A local smoke test (OLMo-2-1B, 30 rows per phase, CPU) was run before freezing to check compatibility only; its outputs are not analysed.

## Why this study

Study 03 (the paper's Study 2) found, in Qwen2.5-Instruct 0.5B–32B, that:
- the irrelevant recipient relation does not lose its effect with scale;
- its direction differs from one checkpoint to the next;
- the adviser's track record is used only from 14B on.

Four limits followed:
1. **One family.** Within Qwen, size and competence rank the six checkpoints identically (ρ ≥ 0.94; `../exploratory_postlit/RESULTS_exploratory.md`, A1). We cannot tell whether effects follow scale or competence, the variable conformity tracks across families (Hussain & Nielbo 2026).
2. **Precision.** The only significant scaling verdict rested on the one bfloat16 model.
3. **Exploratory findings need confirmation.** At fixed difficulty, a model's own margin predicted which decisions the irrelevant relation flipped (A2), against Bellina et al. (2026). Item-level shifts were consistent within a model but uncorrelated across models (A3). Both were found after the fact.
4. **H3 was ill-posed** (division by E ≈ 0).

Study 04 runs the **identical frozen protocol** on a second, independently trained family. It preregisters the two exploratory findings as confirmatory tests and pools both families to separate scale from competence.

## Models

OLMo 2 Instruct (Allen AI; Apache 2.0, not gated, open training data and intermediate checkpoints):

| Checkpoint | Parameters | Release |
|---|---|---|
| allenai/OLMo-2-0425-1B-Instruct | 1.48B | 2025-04 |
| allenai/OLMo-2-1124-7B-Instruct | 7.30B | 2024-11 |
| allenai/OLMo-2-1124-13B-Instruct | 13.7B | 2024-11 |
| allenai/OLMo-2-0325-32B-Instruct | 32.2B | 2025-03 |

**Why OLMo 2.**
- It is text-only and uses a standard architecture, so the frozen runner and scorer work unchanged. The smoke test confirmed the following:
  - the stimuli's token-length matching holds with OLMo's tokenizer (filler token difference 0);
  - options tokenize as continuations of the prompt;
  - P(PASS)+P(HOLD) is 0.88 on average;
  - greedy generation agrees with the scored decision in 12 of 12 cases.
- It is not gated, so no license step is needed.
- Its base, SFT, DPO and RLVR checkpoints are public, which enables a later base-versus-instruct study.
- **Rejected alternatives:**
  - Gemma 3 4B–27B is multimodal and would require runner changes; it is also gated.
  - Llama 3.x mixes versions and needs a 70B model on two GPUs.

**Caveat.** The four checkpoints come from three releases with different post-training recipes. This is the same kind of confound as Qwen's differences in training data and compute across sizes, and it is reported as such.

Revisions are pinned at run time by commit SHA, recorded in each output file.

## Protocol (unchanged from Study 03 frozen v3)

- **Stimuli:** `../study03_invariance_under_uncertainty/stimuli.jsonl`, hash `470d936d59c65d37`, verified by the runner. The same 9,168 rows are used, with 7,248 scored per model.
- **Runner and scorer:** `../study03_invariance_under_uncertainty/run_model.py` (scorer v2-options), used as is:
  - calibration of the weak range by the frozen rule inside each job;
  - greedy generation on a fixed 1-in-8 subsample.
- **Chat format:** each model's own chat template with a single user turn and no system prompt. OLMo's template adds none.
- **Metrics:** the frozen `analyze.py` (S_rec, F_signed, R, E, profiles, probes) with the same 95% cluster bootstrap over histories stratified by template.
- **Comprehension screen:** probe accuracy ≥ 0.75 on the whom and reliability probes defines each family's primary model set. As in Study 03, if fewer than three models pass, all models are used and this is reported.

## Precision

All four OLMo models are scored in **bfloat16**, so the family has a single precision (the largest needs it on one A100 80 GB).

1B and 7B are also scored in full in **float32** as precision checks. The check is stated on the primary metrics, not per item: the Study 03 per-item criterion proved too strict at large |m|.

**Precision check passes** if, for S_rec, F_signed and R, |bf16 − fp32| ≤ max(0.10, 10% of |fp32|).

If it fails, OLMo results are reported per precision and the primary analysis uses bf16 as preregistered.

## Hypotheses

### Primary family (Holm-corrected, three tests)

**P1. No decline of the irrelevant effect with scale, across two families.**
- Pooled over the 10 checkpoints (6 Qwen, 4 OLMo), regress S_rec on log10(parameters) with a family intercept.
- The interval combines the bootstrap variance of each model's estimate with the residual scatter of the model means around the fitted line (Study 03 rule), with t at k − 3 = 7 df.
- Verdicts use the frozen `verdict()` of Study 03 `analyze.py`, SESOI ±0.25 log-odds per decade, on the 95% interval and the Holm-adjusted p:
  - **decreases:** adjusted p < 0.05 and the upper bound below 0 (flagged "by less than the SESOI" if the lower bound is above −0.25);
  - **increases:** the mirror image;
  - **no meaningful change:** the interval contains 0 and lies within ±0.25;
  - **inconclusive:** otherwise.
- **Prediction:** not "decreases".

**P2. At fixed difficulty, a larger margin predicts fewer irrelevant flips (confirming exploratory A2).**
- Fit per OLMo model on the indeterminate block, where difficulty is fixed by construction.
- Logistic regression of flip (sign of m differs between recipient "you" and "another reviewer") on push = |Δm| and base = |m| of the neutral-recipient prompt, both standardised. The cluster bootstrap is over histories (1,000 draws).
- Only models with ≥ 15 flips enter.
- **Supported** if the 95% interval of the coefficient on base lies below zero in all entering models (at least two must enter).
- **Inconclusive** if fewer than two models enter.
- Holm p for this test is the largest of the per-model bootstrap p values.

**P3. Which items move belongs to the checkpoint (confirming exploratory A3).**
- **Item shift:** d = m(you) − m(another reviewer) per (history, parcel, advice, reliability), 768 items per model.
- **Within-model consistency:** r between the 7/8 and 4/8 versions of the same item (384 pairs).
- **Cross-model similarity:** mean Pearson r over all pairs of the 10 checkpoints.
- **Supported** if the mean within-model consistency exceeds the mean cross-model r by at least 0.20, with the 95% bootstrap interval of the difference above 0.
- The bootstrap redraws histories jointly for all models (all saw the same stimuli).

### Secondary family (Holm-corrected)

- **S1. Use of the record grows with scale in OLMo:** positive slope of R on log10(parameters), k = 4, frozen combined interval.
- **S2. Re-specified selectivity test:** pooled slope, with family intercept, of log S_rec − log E over the checkpoints whose 95% interval for E lies above zero. It is estimable only if at least four such checkpoints exist.
  - **Prediction:** not negative beyond SESOI, i.e. larger models do not discount the irrelevant relation relative to evidence.

### Exploratory, reported without inferential claims

- **Scale versus competence:**
  - Spearman ρ of S_rec, |F_signed| and R with log size and with E, within each family and pooled.
  - The pooled regression S_rec ~ family + log size + E.
  - With 10 checkpoints, this is descriptive.
- **Sign heterogeneity:** the sign of F_signed per OLMo checkpoint and the number of sign changes between neighbouring sizes.
- **Cross-family item similarity:** mean r between Qwen and OLMo checkpoints of similar size.
- Every exploratory measure of Study 03's Table 4 and the weak condition, computed identically.

## Power and expectations

- Within OLMo alone (k = 4), slope tests have low power. P1 therefore pools both families, and the OLMo-only slope is reported descriptively.
- P2 and P3 are within-model and cross-model tests with 768 items per model; the Study 03 effects were large.
- **A useful negative result for P1:** if OLMo shows a clear decline of S_rec with scale, the Qwen result is family-specific, and the paper must say so.

## Jobs and budget

A100 80 GB at $2.50/hour. Times are scaled from Study 03: 7B fp32 ≈ 40 min; 14B fp32 ≈ 83 min; 32B bf16 ≈ 22.5 min; bf16 about 3–4× faster than fp32. Each job is kept under 50 minutes because the job token expires about 1 hour after launch.

| Job | Contents | Est. minutes |
|---|---|---|
| A | 1B, 7B, 13B bfloat16 | ≈ 35 |
| B | 32B bfloat16 | ≈ 30 |
| C | 1B float32 | ≈ 18 |
| D | 7B float32, 2 history shards in parallel | ≈ 2 × 28 |
| **Total** | | **≈ 140 min ≈ $6**, plus about $2 margin for one rerun |

Results go to the private dataset `YuehLabs/study04-runs`. The job code is the Study 03 runner, stimuli and generator, unchanged, plus `hf_job.py` from this folder.

## Analysis code

- `pooled_analysis.py` (this folder) implements P1–P3, S1, S2, the precision check and the exploratory analyses. It imports the frozen Study 03 `analyze.py` for every per-model metric and for the slope, Holm and verdict rules.
  - Main run: `python pooled_analysis.py --new results/<olmo bf16 files> --out RESULTS.md` (the Qwen files are found automatically).
  - Precision check: `python pooled_analysis.py --precision <fp32 file> <bf16 file>`.
- **Tested on the Qwen data before freezing** (2026-12-23):
  - `--selftest` splits the six Qwen checkpoints into two pseudo-families (0.5B/3B/14B vs 1.5B/7B/32B). It reproduces the exploratory A2 coefficients (−7.15, −2.94, −2.85) and the A3 matrix exactly. This is a code test, not a result.
  - `--precision` on Qwen 7B float32 vs bfloat16 passes (|Δ| = 0.02, 0.02, 0.08 against a tolerance of 0.10), so the criterion is attainable.
- Per-model tables for OLMo also come from running the frozen `analyze.py` on the OLMo files.
