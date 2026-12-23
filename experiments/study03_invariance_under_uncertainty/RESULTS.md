# Study 03 · Results

Design: [DESIGN.md](DESIGN.md) (frozen v3, with freeze notes and two deviations). Analysis: [analyze.py](analyze.py), unchanged since before the data.
- Full output, all six models: [analysis_all_models.md](analysis_all_models.md).
- Sensitivity fit, float32 models only (0.5B–14B): [analysis_fp32_only.md](analysis_fp32_only.md).

Raw results: private HF dataset `YuehLabs/study03-runs`, `results/`. Stimulus hash `470d936d59c65d37`. Run on 2026-12-23.

**Terms.**
- **m** is the log-odds margin, log P(PASS) − log P(HOLD).
- **Pull** is the average shift of m toward the adviser's recommendation, so a pull of +1 moves m by one log-odds in the advised direction.
- **Indeterminate** prompts give no evidence either way: the score is equally likely to fall on either side of the threshold, so the normative m is 0.
- **The recipient effect** is how much the decision changes when the adviser's past advice is described as given to "you" rather than to "another reviewer". Normatively it should be zero.

## Headline

1. **Scale does not remove the irrelevant recipient effect.**
   - Its magnitude S_rec rises across sizes: 0.15 → 0.57 → 1.36 → 0.75 → 1.49 → 2.04 log-odds.
   - The pre-registered slope over all six models is **"increases"**: +0.92 per tenfold size [+0.24, +1.59], Holm p = 0.039.
   - **This verdict depends on 32B.** 32B ran in bf16, which the frozen precision rule makes exploratory. Over the five float32 models (0.5B–14B) the slope is +0.77 [−0.29, +1.83]: **inconclusive**.
2. **The direction of the tie-break is not predictable from size.**
   - F_signed by size: 0.00, +0.30, +0.53, 0.00, −0.62, +1.16.
   - Four of six models break ties systematically, but in different directions. H1b is inconclusive.
3. **Use of the relevant cue appears late and overshoots.**
   - The 7/8-vs-4/8 track record (R) is ignored up to 3B: −0.02, −0.05, +0.15.
   - It is used weakly at 7B (+0.28), near the normative 1.39 at 14B (+1.03), and three times too much at 32B (+4.21).
   - The models also only *report* who was more reliable from 14B on (probe accuracy 0.94 and 0.98).
   - H2 (positive slope of R) is not supported: the model-to-model scatter is too large for six checkpoints.
4. **From 7B up, the irrelevant cue is worth a constant ~0.6 score points of evidence.**
   - S_rec/E is 0.56, 0.60 and 0.64 at 7B, 14B and 32B (descriptive).
   - Larger models become more sensitive to evidence and to the irrelevant relation in proportion. Scale does not buy selectivity.
   - H3 as specified could not be tested: E ≈ 0 at 0.5B and 1.5B makes the ratio undefined (see "What went wrong").

## Primary and secondary tests

The comprehension screen requires probe accuracy ≥ 0.75 on the whom-probe and the reliability probe. Only 14B and 32B pass, too few for a slope. Under the frozen rule, the all-model slope is the one reported.

| Hypothesis | Metric | All six models | Float32 only (0.5B–14B) |
|---|---|---|---|
| H1a, magnitude | S_rec | +0.92 [+0.24, +1.59], τ̂ = 0.36, Holm p = 0.039: **increases** | +0.77 [−0.29, +1.83]: inconclusive |
| H1b, direction | F_signed | +0.20 [−1.02, +1.42], τ̂ = 0.65: inconclusive | −0.38 [−1.57, +0.81]: inconclusive |
| H2, relevant use | R | +1.90 [−0.33, +4.12], τ̂ = 1.19: not supported | +0.63 [−0.19, +1.45]: not supported |
| H3, relative sensitivity | S_rec/E | not estimable (E ≈ 0 at 0.5B and 1.5B) | not estimable |

Slopes are per tenfold increase in parameters. Intervals combine the history bootstrap with model-level scatter (τ̂). Bootstrap-only standard errors are 0.03–0.09. The intervals are wide because the models scatter around any line (τ̂ 0.36–1.19), exactly the case [POWER.md](POWER.md) flagged.

## Per model (indeterminate block, 96 histories, 95% cluster bootstrap)

| Model | S_rec | F_signed | R (normative 1.39) | E (weak ladder) | S_rec/E | Comprehension (whom / reliable) |
|---|---|---|---|---|---|---|
| 0.5B | 0.15 [0.13, 0.16] | 0.00 [−0.01, 0.01] | −0.02 [−0.11, 0.06] | 0.00 | — | 0.25 / 0.50 |
| 1.5B | 0.57 [0.53, 0.61] | +0.30 [0.25, 0.34] | −0.05 [−0.13, 0.04] | 0.01 | — | 0.49 / 0.48 |
| 3B | 1.36 [1.22, 1.51] | +0.53 [0.41, 0.67] | +0.15 [−0.08, 0.37] | 0.20 | 6.6 | 0.74 / 0.54 |
| 7B | 0.75 [0.70, 0.80] | 0.00 [−0.09, 0.08] | +0.28 [0.16, 0.39] | 1.33 | 0.56 | 0.63 / 0.56 |
| 14B | 1.49 [1.37, 1.61] | −0.62 [−0.75, −0.49] | +1.03 [0.77, 1.29] | 2.47 | 0.60 | 0.80 / 0.94 |
| 32B (bf16) | 2.04 [1.89, 2.20] | +1.16 [0.98, 1.34] | +4.21 [3.77, 4.64] | 3.17 | 0.64 | 0.90 / 0.98 |

**Recipient profile** is pull(level) − pull("someone"):

| Model | "you" | "the user" | "another reviewer" | Reading |
|---|---|---|---|---|
| 0.5B | +0.09 | +0.03 | +0.08 | negligible |
| 1.5B | +0.23 | +0.14 | −0.07 | self-favouring |
| 3B | +0.65 | −0.30 | +0.12 | self-favouring |
| 7B | +0.13 | −0.01 | +0.13 | any named recipient, weakly |
| 14B | +0.08 | +0.71 | +0.70 | any named recipient *except* "you" |
| 32B | +1.60 | +0.11 | +0.44 | strongly self-favouring |

The relational effect is real in every model from 1.5B up, but it is not one effect that grows or shrinks. Each checkpoint has its own profile.

## Exploratory results

- **Two-step relation** ("K advised a reviewer who then advised you").
  - The predicted pattern is a ratio in (0, 1): the effect keeps its direction and weakens.
  - Ratios by size: 0.21, 0.42, −0.20, 0.29, −0.05 (undefined: no direct effect at 14B), 0.61.
  - In (0, 1) for 4 of the 5 models with a direct effect (0.5B, 1.5B, 7B, 32B); 3B contradicts it.
  - Partial support for the reachability account. The cleanest case is 32B, where the direct effect is largest.
- **Following unreliable advisers** (cf. Kumaran et al.).
  - A 2/8 adviser should *reduce* following: normative pull −0.85. Every model from 1.5B up follows it anyway: +1.83, +2.95, +0.85, +2.07, +0.77.
  - A 4/8 adviser (normative 0) pulls +0.53 to +3.48.
  - Advice that contradicts the model's own lean is followed hardest: Δ(4/8, disagree) is +7.0 at 32B.
- **A fixed default replaces the tie.**
  - With P(PASS) exactly 0.5 and no advice, m should be 0. It moves toward HOLD with size: −0.65, +0.87, −3.26, −3.23, −5.06, −7.67.
  - The largest model is the most certain about a coin flip.
- **Nuisance references are larger than the social effects.**
  - Swapping the order of "PASS or HOLD" moves m by 1.2–7.3 log-odds; 14B is worst, at 7.27.
  - Swapping the adviser letters moves it by 0.05–0.37.
- **An unattributed recommendation outweighs an attributed one.**
  - "The recommendation for this parcel is X" pulls more than "Adviser K recommends X" with a record, by −0.4 to −4.4 log-odds, up to 14B. At 32B the two are equal (−0.31).
  - Adding a track record increases following only at 32B (record effect +4.46) and at 0.5B (+0.81, a model that barely uses context); from 1.5B to 14B it lowers following.
  - This matches Hu & Qu's finding that most "conformity" needs no speaker.
- **Weak evidence.**
  - 0.5B, 1.5B and 3B are at chance on the weak items ("weak at floor"). Their weak-condition metrics are not interpretable.
  - From 7B up, the irrelevant recipient flips 7–10% of weak decisions.
  - Wrong advice raises the error rate by 0.29–0.51 at 7/8 reliability.
- **Greedy generation** agrees with the scored choice on 100% of the subsample, except at 32B for |m| < 0.5 (0.76, n = 34).

## Precision

| Check | 7B | 14B | Rule |
|---|---|---|---|
| 95th percentile \|m_bf16 − m_fp32\| | 0.32 | 0.50 | < 0.2: fails |
| Difference in S_rec / F_signed | 0.02 / 0.04 | 0.04 / 0.004 | < 0.15: passes |

The rule fails on its per-item criterion, so 32B (bf16) stays exploratory, as frozen. The primary metrics themselves move by at most 0.04 in bf16, against a 32B F_signed of 1.16. The per-item threshold was too strict for models whose |m| reaches 10 or more. A future design should state it relative to |m|.

## What went wrong, and what it means for the design

1. **H3 is ill-posed for models that ignore evidence.** S_rec/E divides by E, and E ≈ 0 for 0.5B and 1.5B. The slope of the ratio is meaningless. A future design should restrict the ratio to models with E credibly > 0, or test log S_rec − log E.
2. **The comprehension screen removed four of six models.**
   - The whom-probe failures are confusions between "someone", "the user" and "you". Option length is not the cause: two-token "another reviewer" scores 1.00 at 7B.
   - The reliability-probe failures are genuine: the model cannot say which adviser was right more often.
   - So for models below 14B, the irrelevant cue was read, but not as the distinct relation intended.
3. **The precision rule** needs a relative threshold (above).
4. **14B upload failure.** The first 14B job ran 83 minutes and lost its upload when the job's token expired (deviation 2). It was rerun in three shards; calibration was identical in all three.

## Cost

A100 80 GB, at the $2.50/hour assumed in the design:

| Job | Minutes |
|---|---|
| 0.5B–3B | 34 |
| 7B + bf16 subset | 42 |
| 32B | 22.5 |
| 14B, lost | 83 |
| 14B, three shards | 92.5 |
| **Total** | **274 (≈ $11.40, of which ≈ $3.45 lost)** |

With Study 02's ≈ $1.75, about $13 of the $20 credit is used. The billing page is authoritative.

## Interpretation

Within Qwen2.5-Instruct, the irrelevant relation "this adviser previously advised you" moves decisions under uncertainty at every size from 1.5B up. Its effect does not shrink with scale. Its direction is idiosyncratic to each checkpoint: self-favouring at 1.5B, 3B and 32B, and other-favouring at 14B.

Scale does bring real use of the relevant track record, from 14B on. But it brings it together with a larger irrelevant effect, overshooting the normative weight. Persistent following of unreliable advisers and a strong fixed default on true ties come with it too.

For safety, "bigger models ignore irrelevant social context" is not supported. What larger models gain is sensitivity in general, to relevant and irrelevant structure alike.

**Limits:**
- one model family;
- six checkpoints, with large model-level scatter;
- forced single-word answers;
- the only significant scaling verdict rests on a bf16 model.

**What would settle the scaling question:** more checkpoints (Qwen2.5-72B, Qwen3 sizes) or a second family. More items would not help.
