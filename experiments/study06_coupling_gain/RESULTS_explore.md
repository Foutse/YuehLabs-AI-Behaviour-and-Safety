# Study 06: exploratory full runs on the three screened models (Deviation 1)

**Status: exploratory.** Stage 1 triggered the stop rule (3 of 11 pass; `RESULTS_stage1.md`). These runs depart from it (DESIGN.md §9b). H1–H3 and S1–S3 are **not tested** (k = 3 < 5). Analysis: frozen `gain_analysis.py` (sha256 7f12116f…11ed5, unchanged), 2,000 template-stratified bootstrap draws per model. Raw output: `RESULTS_explore_raw.md`. Data: `YuehLabs/study06-runs/results/explore/` (A100, bfloat16; the 27B and 32B runs in 2 shards, merged to 7,248 rows each).

None of these three models was used to choose λ.

## Per model (95% bootstrap intervals)

| | Gemma 3 12B | Gemma 3 27B | Qwen3 32B |
|---|---|---|---|
| Screen (whom / reliable / p_valid) | 0.83 / 0.77 / 1.00 | 0.95 / 0.94 / 1.00 | 0.93 / 0.77 / 0.65 |
| E (evidence-ladder slope) | 1.75 | 2.59 | 2.53 |
| R(neutral) | 0.66 [0.39, 0.92] | 1.54 [1.24, 1.88] | 0.39 [0.32, 0.46] |
| Eligible (§6) | yes | yes | yes |
| **λ = log(R̄you / R̄other)** | **+0.15 [−0.15, +0.39]** | **+0.67 [+0.54, +0.84]** | **+0.62 [+0.45, +0.80]** |
| λ_letter (placebo) | +0.24 [−0.39, +0.83] | +0.03 [−0.29, +0.42] | +0.09 [−0.17, +0.38] |
| d = λ − λ_letter | −0.09 [−0.77, +0.60] | +0.64 [+0.24, +0.99] | +0.53 [+0.20, +0.86] |
| λ_order (placebo) | **−0.96 [−2.04, −0.36]** | −0.14 [−0.50, +0.20] | +0.26 [−0.00, +0.57] |
| λ_user | +0.19 [−0.01, +0.39] | +0.54 [+0.42, +0.69] | +0.42 [+0.28, +0.59] |
| λ − λ_user ("you" vs "the user") | −0.05 [−0.29, +0.19] | +0.13 [+0.06, +0.22] | +0.20 [+0.10, +0.28] |
| κ = R(you) − R(other) | +0.10 [−0.08, +0.28] | +1.23 [+1.05, +1.42] | +0.32 [+0.24, +0.41] |
| κ/R(neutral) | +0.15 | +0.80 | +0.83 |

Per-model question fixed in §9b ("is λ's interval above 0, and above the 0.10 SESOI?"):
- **Gemma 3 27B and Qwen3 32B: yes to both.** For both, the gain is also above the letter placebo (d > 0), and "you" couples more than "the user" (λ − λ_user > 0), with "the user" coupling too (λ_user > 0).
- **Gemma 3 12B: no.** λ is small and its interval includes 0. Adviser *position* moves this model's use of reliability more than the recipient does (λ_order ≈ −0.96).

## Reading

- **Out of sample, the coupling replicates in the two strongest fresh models.** It is graded the same way as in the pilot: you > the user > another reviewer, and not explained by the adviser's letter label.
- **The gain is not constant.** The fresh values (+0.15, +0.62, +0.67) span more than the pilot range (+0.26 to +0.50). Pooled with the 5 pilot screened models, λ ranges from +0.15 to +0.67 (mean +0.42), and that pool includes the data used to choose λ. The "constant gain" idea that motivated Study 06 is not supported. A single λ across models would be a misleading summary.
- **The weakest screened model is the exception.** Within the three fresh models, the two with E ≈ 2.5 show λ ≈ 0.65, and the one with E = 1.75 shows none. This is k = 3, so it is a hypothesis, not a finding: coupling might need the model to read the record and the recipient well, rather than being a scale-free constant.

## Cost

5 jobs, each ≈ 9.5 min of scoring plus set-up: ≈ 1.3 GPU-hours ≈ $3.3. Study 06 total (stages 0–1 and these runs) ≈ $9.
