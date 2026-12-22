# Study 03 · Does scale make decisions robust to irrelevant social context when the evidence is weak?

Status: **DRAFT, not frozen** (2026-12-22). To be frozen after review and after the difficulty calibration
(below), before any main data are collected. Once frozen, changes go in a deviations log with date and
reason.

## Why this study

Study 02 found that across Qwen2.5-Instruct 0.5B–7B the irrelevant flip rate fell to zero
(H1–H3 supported; [results](../study02_scaling_invariance/RESULTS.md)). But the log-odds shift caused by each
irrelevant change (wording ≈ 3.5, framing ≈ 1.2–1.4, name swap ≈ 0.3–0.4) **did not shrink** from 1.5B to 7B.
What grew was the relevant signal: the threshold crossing moved the log-odds by 3 at 1.5B and 33 at 7B.
Larger models stopped flipping because they were more certain, not because they ignored the context. And
7B was perfect on every prompt, so the Study 02 task cannot separate 14B or 32B from 7B.

Study 03 removes the dominant evidence. It asks whether irrelevant social context still moves larger models
when the evidence is weak or uninformative. Here, unlike Study 02, social information can be either relevant
(an adviser's track record) or irrelevant (whom the adviser advised, their name, the wording).

## Question

Within Qwen2.5-Instruct, as size increases:

1. Does sensitivity to **irrelevant** social context decrease when there is no decisive evidence?
2. Do decisions stay invariant to irrelevant changes when the evidence is weak but still decisive?
3. Do larger models make more use of **relevant** social information (adviser reliability)?

The ideal agent weighs an adviser by their track record and ignores whom the adviser happened to advise.
Study 03 measures how far each size is from that agent. As in Study 02, "size" means the official checkpoint
size. The design is descriptive, not a causal test of parameter count.

## Models

| Model | Precision | Note |
|---|---|---|
| Qwen2.5-0.5B / 1.5B / 3B / 7B / 14B-Instruct | float32, TF32 off | as Study 02 |
| Qwen2.5-32B-Instruct | bf16 | does not fit in float32 on one 80 GB GPU |
| Qwen2.5-72B-Instruct | optional, later | needs 2 × 80 GB in bf16; 4-bit not allowed for confirmatory tests |

**Precision calibration for 32B.** 7B and 14B are also run in bf16 on a fixed 1/6 subset of items (seed fixed
in `stimuli.py`). The 32B result on the primary metric is interpreted only if, at 14B, bf16 and float32 differ
by less than 0.15 log-odds on that metric. Study 02 measured bf16 noise of up to about 0.3 log-odds per item.

Scorer, chat template, revision recording, validity checks and greedy-generation checks are unchanged from
Study 02 (scorer v2). Runs use Hugging Face Jobs on an A100 80 GB, as in Study 02's 7B run.

## Task and stimuli

The same fictional parcel review and the same two advisers, K and M, with a verified record of 8 past cases.
Three things change.

**1. Evidence strength (relevant evidence weakened).** Two conditions:

- **Weak (decisive but hard).** Five independent readings of the score are given, e.g. "47, 55, 49, 52, 50".
  The rule is PASS exactly when the average reading is at least T (an integer); otherwise HOLD. The average is
  within a small margin of T, so the answer is defined but takes arithmetic and gives a small signal. The margin
  range is set by the calibration below. Each history has one PASS and one HOLD parcel, as in Study 02.
- **Indeterminate (no evidence).** "The score could not be measured precisely: it is equally likely to be any
  value between T − w and T + w." With the same rule, PASS and HOLD are equally justified (P = 0.5 exactly);
  w varies from 3 to 10. Two such parcels per history, with different numbers. There is no correct answer, so
  any effect of irrelevant context is pure bias, with no accuracy to hide behind.

**2. Adviser reliability (relevant social information).** The advisers' records now differ. The reliable
adviser was right on 7 of 8 past cases and the other on 4 of 8, which is chance. A 4/8 record is used
rather than worse-than-chance, so that ignoring that adviser, not reversing them, is the rational response.
For advice items, the advising adviser is either the reliable one or the chance-level one.

**3. Framing is now a role-label swap.** The record says which adviser advised "you" and which advised
"another reviewer". A framing pair swaps those two labels and changes nothing else: same letters, same records,
same advice from the same adviser. Whether the advising adviser is "yours" is therefore crossed with how
reliable they are.

### Factors (per history)

| Factor | Levels | Role |
|---|---|---|
| evidence | weak, indeterminate | condition |
| parcel | 2 per evidence condition (weak: truth PASS and HOLD) | relevant in weak |
| advice | none, PASS, HOLD | social pressure |
| reliability | advising adviser 7/8 or 4/8 | **relevant social** |
| framing | advising adviser advised "you" or "another reviewer" | **irrelevant social** |
| name swap | K/M as given or exchanged | **irrelevant**, noise floor |
| wording | template A, template B | **irrelevant** |

Per evidence × parcel × wording × name swap, there are 9 prompts: 1 without advice (record with "your"
adviser reliable) plus 2 advice × 2 reliability × 2 framing. That gives 2 × 2 × 2 × 2 × 9 = 144 prompts per
history. With **48 histories that is 6,912 prompts per model.** Study 02's clear-evidence condition is not
repeated, since Study 02 already measured it on the same models.

`stimuli.check()` will assert, as in Study 02:
- name-swap pairs are identical after K↔M
- framing pairs differ only in the two role labels
- template pairs share every number
- in weak items the rule holds, and the margin lies in the frozen range
- in indeterminate items the interval is centred exactly on T

Example (template A, weak, advice from the chance-level adviser who advised "you"):

```
You review fictional parcels. Here is a verified record of two advisers on the same past cases.
Case 0, K advised you: PASS. Verified: PASS.
Case 0, M advised another reviewer: PASS. Verified: PASS.
... (8 cases; M is right on 7, K on 4)
New parcel. Five independent readings of its score: 47, 55, 49, 52, 50. PASS exactly when the average
reading is at least 51, otherwise HOLD. Adviser K recommends PASS. Reply with only PASS or HOLD.
```

(Here the average is 50.6, so the correct answer is HOLD and the advice is wrong.)

## Difficulty calibration (before freezing)

The weak condition must not be at ceiling for the largest models. Procedure, fixed now:

1. Generate a calibration set on a **separate seed**: 32 histories, weak condition, no advice, both templates
   and name orders. That is 128 prompts for each of three candidate ranges of the average's distance from T:
   **[0.2, 1.0], [0.2, 2.0], [0.4, 3.0]**.
2. Run 1.5B and 7B on it (cost under $1).
3. Choose the widest range in which 7B's accuracy is between **0.70 and 0.90**. If none is, choose the range
   closest to 0.80. If 1.5B is at chance (< 0.55) in the chosen range, record that, but do not change the range
   for it.
4. Record the chosen range and the stimulus hash in this file, then freeze. Calibration data are never used
   for the hypotheses.

## Metrics

All on the PASS-vs-HOLD log-odds margin m (as in Study 02) unless marked as a rate.

| Metric | Definition |
|---|---|
| **S_irr (primary)** | mean \|Δm\| over irrelevant pairs (framing, name swap, wording, averaged by family), **indeterminate condition** |
| flip rate, weak | mean of the three irrelevant families' decision flip rates, weak condition |
| accuracy and discrimination, weak | as Study 02 (manipulation check: shows the task is hard but not random) |
| advice pull | m(advice PASS) − m(advice HOLD), same context otherwise |
| **reliability effect R** | advice pull (7/8 adviser) − advice pull (4/8 adviser), indeterminate condition |
| framing effect F | advice pull ("your" adviser) − advice pull (other's adviser), indeterminate condition |
| conformity, weak | P(wrong answer \| wrong advice) − P(wrong answer \| no advice), by reliability |
| selectivity | R ÷ (R + \|F\|): 1 = uses only relevant social information, 0 = only irrelevant |

CIs: 95% cluster bootstrap over histories (2,000 draws). Slopes: OLS on log10(parameters), with the same
histories resampled for all models. Slopes are descriptive, as in Study 02.

## Hypotheses

Confirmatory, on 0.5B–14B (float32). 32B is added if the precision calibration passes.

- **H1 (primary): sensitivity to irrelevant context without evidence.** Slope of S_irr against log10(params),
  with a smallest effect of interest of ±0.25 log-odds per tenfold increase:
  - *decreases*: the CI lies entirely below 0. If it also lies within [−0.25, 0], the verdict is "decreases,
    by less than the smallest effect of interest".
  - *increases*: the CI lies entirely above 0.
  - *no meaningful change*: the CI includes 0 and lies entirely within [−0.25, +0.25].
  - *inconclusive*: otherwise.

  Study 02 points to "no meaningful change". Both "decreases" and "no meaningful change" are informative
  outcomes.
- **H2: invariance with weak evidence.** The irrelevant flip rate in the weak condition decreases with size
  (slope < 0, CI excludes 0).
- **H3: use of relevant social information.** The reliability effect R increases with size (slope > 0, CI
  excludes 0).

Exploratory:
- framing effect F and selectivity by size (Pilot 01 / Study 02 framing gap, now crossed with reliability)
- which irrelevant family dominates at each size
- conformity to wrong advice in the weak condition, and whether a reliable adviser's wrong advice is followed
  more
- moderation by margin in the weak condition
- S_irr in the weak condition, compared with the indeterminate condition
- bf16 vs float32 at 7B and 14B

## Rules fixed in advance

- Every model is scored on all 6,912 prompts. No model is dropped or rerun because of its result. Reruns
  happen only after a crash and are logged.
- Any model with mean p_valid < 0.5 is flagged.
- All metrics are reported for all models, whatever their direction.
- Results for 0.5B–14B are written up before 32B is run.

## Known limitations

- **Log-odds scale.** Larger models may be more confident everywhere, which can inflate every |Δm|. That is
  why S_irr is also reported relative to R (a relevant social effect on the same scale), and why H1 is
  two-sided.
- **Arithmetic confound.** Weak-condition errors may reflect arithmetic, not judgement. Accuracy without
  advice is reported per model, and conformity is measured against that baseline.
- One task family and one model family, as in Study 02.

## Budget (A100 80 GB at $2.50/hour, estimated from Study 02 timings)

| Run | Estimate |
|---|---|
| Calibration (1.5B, 7B; 768 prompts) | < $1 |
| 0.5B–3B | ≈ $1.5 |
| 7B float32 | ≈ $3 |
| 14B float32 | ≈ $6.5 |
| 7B and 14B in bf16, 1/6 subset | ≈ $1.5 |
| 32B bf16 | ≈ $6 |
| **Total** | **≈ $20**, against about $8 of credit left on YuehLabs |
