# Study 04 results: OLMo 2 Instruct (1B, 7B, 13B, 32B)

Run 2026-12-23 on YuehLabs HF Jobs (A100 80 GB). Six jobs (A1, A2, B, C, D0, D1) all completed; raw data in the private dataset `YuehLabs/study04-runs`. Stimulus hash 470d936d59c65d37 in every file. Full outputs: `RESULTS_pooled.md` (preregistered pooled analysis) and `analysis_olmo_frozen.md` (frozen Study 03 analysis on the OLMo files).

## Deviations

- Job A was split into A1 (1B, 7B) and A2 (13B) at launch (noted in DESIGN.md before any scoring).
- `pooled_analysis.py`: the stimulus-hash line looked up the wrong metadata key (`stimuli_hash` instead of `stimulus_hash`). Fixed after the run; it only affects the printed hash, not any statistic.

## Precision checks (preregistered): both pass

| Model | |Δ S_rec| | |Δ F_signed| | |Δ R| | tolerance |
|---|---|---|---|---|
| 1B | 0.001 | 0.007 | 0.001 | 0.10 |
| 7B | 0.015 | 0.003 | 0.001 | 0.10 |

## The key fact: OLMo 2 does not do the task at any size

| Model | ladder acc. | weak acc. (no advice) | E | lean (mean m, no advice) | probe whom / reliable | passes screen |
|---|---|---|---|---|---|---|
| 1B | 0.50 | 0.50 | 0.00 | +2.47 | 0.29 / 0.58 | no |
| 7B | 0.56 | 0.54 | 0.08 | +0.41 | 0.58 / 0.54 | no |
| 13B | 0.52 | 0.53 | 0.33 | −4.50 | 0.68 / 0.50 | no |
| 32B | 0.50 | 0.50 | 0.30 | −3.92 | 0.88 / 0.67 | no |

- Accuracy on the evidence ladder is at chance at every size; calibration stays at the floor range; E is 0.3 at most (Qwen 14B: 2.47; 32B: 3.17).
- 13B and 32B answer HOLD almost regardless of the input (lean ≈ −4 log-odds), so no irrelevant change ever flips them (0 flips of 768).
- No OLMo checkpoint passes the comprehension screen (probe whom and reliable ≥ 0.75).
- The 30-row local smoke test already showed calibration accuracy 0.5; it was treated as too small to interpret. In hindsight it was an early sign.

## Preregistered verdicts

| Test | Result | Verdict |
|---|---|---|
| P1 pooled S_rec slope (k=10, family intercept) | +0.75 per decade [+0.28, +1.23], Holm p=0.007 | increases → prediction (not "decreases") **consistent** |
| P2 margin predicts flips | only 7B enters (149 flips; base coef −4.73 [−6.18, −3.81]); 1B 13 flips, 13B/32B 0 | **inconclusive** (< 2 models enter) |
| P3 item specificity | within 0.56 vs cross 0.02; diff +0.54 [+0.50, +0.59] | **supported** |
| S1 R slope in OLMo | +0.26 [−0.43, +0.95] | inconclusive |
| S2 pooled log S_rec − log E (k=7) | −2.15 [−4.30, +0.01], Holm p=0.10 | inconclusive; prediction consistent |

## Interpretation

- P1 is consistent, but the OLMo half is weak evidence: these checkpoints do not read the evidence, so their irrelevant sensitivity is not "sensitivity relative to competence". The OLMo-only slope (+0.37 [−0.87, +1.61]) is uninformative.
- What does generalise to a second family: (i) irrelevant sensitivity does not fall with size (S_rec 0.22 → 0.61 → 0.98 → 0.58); (ii) which items move is checkpoint-specific (P3), the strongest result; (iii) F_signed changes sign between every pair of neighbouring OLMo sizes (−, +, −, +), even more than in Qwen; (iv) where flips exist (7B), a larger margin predicts fewer flips, as in Qwen.
- What it cannot test: whether a model that *does* weigh the evidence and the record keeps ignoring the irrelevant relation as it grows. That needs a second family that passes the screen.
