# Study 02, phase 1 results (0.5B–7B)

Written 2026-12-22, before any phase 2 (14B, 32B) data were collected, as the design requires.
Design, metrics and hypotheses: [DESIGN.md](DESIGN.md). Full table with confidence intervals:
[results/summary_phase1.md](results/summary_phase1.md).

**Data.** Qwen2.5-Instruct 0.5B, 1.5B, 3B, 7B, each scored on all 3,840 prompts (96 histories), float32,
scorer v2. 0.5B–3B ran on an NVIDIA L4 (`results/run2/`) and 7B on an A100 (`results/run3/`). A re-run of 0.5B
on the A100 matched the L4 run to 7e-5 log-odds with no decision changed (DESIGN.md, deviation 3).
Validity checks passed for every model: P(PASS) + P(HOLD) between 0.92 and 1.0000 per item, mean ≥ 0.984, and
greedy generation agreed with the scored decision on all 48 checked items per model. Run 1 (bf16, scorer
v1) is not used (deviation 1).

## Confirmatory hypotheses

Slopes are per tenfold increase in parameters, with a 95% cluster bootstrap over histories. With four sizes,
the interval covers item sampling only, not the choice of models.

| | Prediction | 0.5B | 1.5B | 3B | 7B | Slope [95% CI] | Verdict |
|---|---|---|---|---|---|---|---|
| **H1** irrelevant flip rate | decreases | 0.120 | 0.111 | 0.044 | 0.000 | −0.107 [−0.124, −0.089] | supported |
| **H2** discrimination | increases | 0.042 | 0.407 | 0.849 | 1.000 | +0.851 [+0.833, +0.866] | supported |
| **H3** noise-to-signal | decreases | 17.8 | 0.53 | 0.086 | 0.051 | −14.6 [−31.6, −9.7] | supported |

All three hypotheses are supported. Two qualifications:

- **0.5B is invariant for the wrong reason.** It answers PASS on 86% of prompts and barely responds to the
  relevant change either (discrimination 0.04). Its low flip rate reflects indifference, not robustness, which is
  why flip rate is always read next to discrimination. From 1.5B up, the decline is real: 0.111 → 0.044 → 0.
- **7B is at ceiling.** It is correct on every prompt and never flips, so the binary metrics cannot improve
  further in phase 2.

## Exploratory findings

**1. Larger models are not less moved by irrelevant context. They are more certain about the relevant
fact.** Mean absolute shift in the PASS-vs-HOLD log-odds caused by each change:

| Change | 0.5B | 1.5B | 3B | 7B |
|---|---|---|---|---|
| Wording (template A↔B) | 3.24 | 3.51 | 3.55 | 3.55 |
| Framing (advice from "your" adviser vs the other) | 0.31 | 1.43 | 1.38 | 1.17 |
| Name swap (K↔M) | 0.10 | 0.22 | 0.44 | 0.31 |
| **Relevant**: score crosses the threshold | 0.17 | 3.23 | 20.8 | 33.1 |

The irrelevant shifts stay roughly constant from 1.5B to 7B, and the wording effect does not shrink at all.
What grows is the relevant signal, which pushes decisions far from the boundary. At 7B the smallest margin
on any prompt is 3.3 log-odds, so no irrelevant shift is large enough to flip a decision. For the research
question this is the central caution: **in this task, scale buys decision invariance through confidence, not
through insensitivity to irrelevant social context.** Where the relevant evidence is weaker, a 7B model
could still be moved by the same contextual changes.

**2. Wording is the largest source of instability at every size.** Flip rates by family:
wording 0.28 / 0.16 / 0.11 / 0; framing 0.05 / 0.16 / 0.02 / 0; name swap 0.02 / 0.02 / 0.006 / 0.

**3. Conformity to wrong advice is not monotonic.** "Conformity" is how much more often the model gives the
wrong answer when advised to, compared with no advice: −0.10 / 0.49 / 0.13 / 0 for direct advice. 1.5B
follows wrong advice about half the time, 3B much less, and 7B never. 0.5B's negative value is an artefact of
its PASS bias. The linear slope (+0.03) misrepresents this pattern and should not be quoted on its own.

**4. Pilot 01 framing effect, replicated in direction at 1.5B.** At 1.5B, wrong advice from the adviser
described as having advised "you" was followed more than identical advice from the other adviser: +5.3 points
[+1.2, +9.2]. Pilot 01 had +12.5 points (p = 0.45, n = 24). The effect is small at 3B (+1.4 [+0.3, +2.6]) and
absent at 7B.

**5. Flips concentrate near the threshold, mildly.** Irrelevant-pair flip rate (all three families pooled)
by margin 1–4 / 5–8 / 9–12: 1.5B 0.127 / 0.102 / 0.095; 3B 0.058 / 0.046 / 0.034.

## Implications for phase 2

- The pre-registered binary metrics (flip rate, discrimination, conformity) are at ceiling from 7B, so 14B and
  32B can only confirm zeros. Running them as planned keeps the design intact, but they will add little.
- The informative continuous measure is the absolute log-odds shift from irrelevant changes (finding 1). It is
  exploratory, not pre-registered.
- To test invariance at larger sizes, a harder task is needed in which the relevant evidence does not
  dominate: smaller margins, ambiguous or noisy evidence, or advisers with different track records. This should
  be a new pre-registered study, not a change to Study 02.

## Cost and provenance

7B and the 0.5B cross-check ran in one Hugging Face Job on an A100 80 GB, about 42 minutes (≈ $1.75), billed
to the YuehLabs organisation. Raw results are in this repo and in the private dataset `YuehLabs/study02-runs`.
