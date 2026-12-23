# Study 06: is cross-layer coupling a scale-free gain? A fresh-model confirmatory test

Status: **FROZEN v1 (2026-12-23, after stage 0).** The analysis code has passed its self-test, and its hash is recorded in §9. The only data collected from the §4 models are the 20-prompt stage-0 validation runs, which check the pipeline. No hypothesis measure has been computed on them, and none is computed from them.

## 1. Why this study

Study 05 (DESIGN v3, `../study05_size_vs_competence/RESULTS.md`) gave this pattern:

- **Model by model, the effect is there.** Every screened non-Qwen model had a cross-layer coupling κ = R(you) − R(other) whose own interval excluded 0.
  - R(rec) is how strongly the decision follows the adviser's track record (7/8 vs 4/8) when the adviser's past advice went to recipient rec.
- **The pooled test failed (H1, p = 0.31).** κ is in logit units and scales with each model's overall use of the record. R(neutral) ranged from 0.16 to 6.56, so κ ranged from 0.10 to 2.21. With k = 3 that spread swamped the pooled interval.
- **Exploratory: a scale-free version looked nearly constant.** The relative coupling was 0.27–0.67 across six developers.

That observation was made *after* seeing the data. It can only become a finding if it is tested on models that played no part in choosing the statistic. This study does exactly that.

## 2. The statistic: why a log-ratio and not κ/R

The request was to test κ/R. The pilot shows that the plain ratio κ/R(neutral) is the right idea but a poor estimator: it is unstable whenever R(neutral) is small. Pilot values (template-stratified bootstrap over 96 histories, Studies 03 and 05; computed with the scratch script described in §9):

| Pilot model | R(neutral) | κ/R(neutral) ± se | **λ ± se** | λ_letter (placebo) | λ_order (placebo) |
|---|---|---|---|---|---|
| Gemma 4 12B | 0.87 | 0.45 ± 0.08 | **0.37 ± 0.06** | −0.02 ± 0.11 | +0.11 ± 0.11 |
| Gemma 4 31B | 6.56 | 0.34 ± 0.04 | **0.26 ± 0.03** | −0.11 ± 0.06 | +0.06 ± 0.05 |
| Olmo 3.1 32B | 0.16 | 0.61 ± 1.14 | **0.45 ± 0.17** | +0.29 ± 0.46 | −4.11 ± 1.08 |
| Yi 1.5 34B | 0.35 | 0.43 ± 0.24 | **0.35 ± 0.16** | +0.12 ± 0.35 | −0.62 ± 0.53 |
| Ministral 3 14B | 0.51 | 0.27 ± 0.07 | **0.26 ± 0.07** | −0.09 ± 0.18 | +0.80 ± 0.17 |
| Mistral Small 3.1 24B | 0.33 | 0.38 ± 0.09 | **0.29 ± 0.07** | −0.12 ± 0.14 | +0.46 ± 0.14 |
| Qwen2.5 7B | 0.28 | 0.62 ± 0.25 | **0.42 ± 0.15** | +0.51 ± 0.31 | −0.48 ± 0.30 |
| Qwen2.5 14B | 1.03 | 0.67 ± 0.14 | **0.50 ± 0.09** | −0.23 ± 0.23 | +0.26 ± 0.22 |
| Qwen2.5 32B | 4.21 | 0.36 ± 0.03 | **0.34 ± 0.03** | +0.10 ± 0.10 | −0.45 ± 0.09 |
| Qwen2.5 3B | 0.15 | 3.13 ± 77 | 0.97 ± 0.42 | — | — |

**Primary statistic: the coupling gain λ = log( R̄(you) / R̄(other) ).** R̄ is the mean over histories, so λ is a ratio of means, not a mean of per-history ratios.

- e^λ is the factor by which use of the track record changes when the adviser's past advice is said to have gone to *you* rather than to *another reviewer*. λ = 0 means the layers are separable.
- λ is scale-free, symmetric, and bounded in practice. Its se in the pilot was 0.03–0.17, against up to 77 for κ/R.
- To first order, λ ≈ log(1 + κ/R(other)). It is therefore the same scientific quantity as κ/R, estimated more robustly.
- κ/R(neutral) is still computed and reported for every model (§6, "Reported").

**Placebo couplings, built from the same frozen stimuli.** Two factors are counterbalanced across histories and are irrelevant by construction:
- the adviser's letter label (K vs M): λ_letter = log( R̄_K / R̄_M );
- the adviser's list position (first vs second): λ_order = log( R̄_first / R̄_second ).

R̄ here is averaged over the four recipients.

What the pilot suggests, and this study must confirm on fresh models:
- **λ is positive and tightly bunched.** Every pilot model is in 0.26–0.50. The coupling looks like a systematic gain.
- **λ_letter is about 0 everywhere.** It works as a clean null.
- **λ_order is often far from 0, but its sign varies by model** (+0.80 to −0.45, and −4.1 for Olmo). Adviser position modulates record use idiosyncratically.

So "irrelevant factors never interact with the record" is false. The sharper hypothesis is that the *social* relation produces a consistent gain, while a *presentational* factor produces model-specific noise. This matches the multiplex reading: an operator on the recipient layer, ω(A1, you), acts on the record layer through a fixed coupling, which a non-social perturbation does not.

## 3. Research question and claims at stake

**RQ.** In open models that pass the comprehension screen and did not inform the choice of statistic, is the coupling gain λ between the irrelevant recipient layer and the relevant record layer:
1. positive and larger than a smallest effect of interest?
2. specific to the social relation, i.e. larger than a placebo coupling from a pure label?
3. constant across competence and size, i.e. scale-free?

**Paper claim if supported:** *Telling a model that advice was meant for it multiplies its use of the adviser's track record by a near-constant factor (≈ e^0.3 ≈ 1.35 in the pilot) across developers, architectures and sizes. This is a structural, quantifiable violation of layer separability that does not shrink with competence.*

## 4. Panel (fresh models only)

**Excluded as pilot models**, because they were used to choose λ: Qwen2.5 (all sizes), Gemma 4 (12B, 31B), Olmo 3.1 32B, Ministral 3 (8B, 14B), Mistral Small 3.1, Yi 1.5 34B, Phi-4 and Phi-4-mini, and OLMo 2.

**Selection criteria**, all required:
- open weights, accessible with the YuehLabs token;
- loads natively in transformers 5.27, with no remote code;
- fits in bf16 on one A100 80 GB;
- an instruction-tuned chat template;
- a thinking or reasoning mode that can be switched off.

The list puts weight on ≥ 14B dense models, because in the pilot those were the ones that passed the screen. It also adds architecture diversity: MoE and hybrid state-space models.

| # | Model | Developer | Text params | Architecture | Note |
|---|---|---|---|---|---|
| 1 | Qwen/Qwen3-14B | Alibaba Qwen | 14.8B | dense | new generation; `enable_thinking=False` |
| 2 | Qwen/Qwen3-32B | Alibaba Qwen | 32.8B | dense | idem |
| 3 | google/gemma-3-12b-it | Google | 12B | dense, adapter loader | new generation vs Gemma 4 |
| 4 | google/gemma-3-27b-it | Google | 27B | dense, adapter loader | |
| 5 | zai-org/GLM-4-9B-0414 | Zhipu | 9.4B | dense | new developer |
| 6 | zai-org/GLM-4-32B-0414 | Zhipu | 32.6B | dense | |
| 7 | LGAI-EXAONE/EXAONE-4.0-32B | LG AI | 32.0B | dense | new developer; reasoning off |
| 8 | tiiuae/Falcon3-10B-Instruct | TII | 10.3B | dense | new developer |
| 9 | tiiuae/Falcon-H1-34B-Instruct | TII | 33.6B | hybrid attention–SSM | architecture test |
| 10 | ibm-granite/granite-3.3-8b-instruct | IBM | 8.2B | dense | new developer |
| 11 | ibm-granite/granite-4.0-h-small | IBM | 32.2B (MoE) | hybrid MoE–SSM | architecture test |
| ~~12~~ | ~~baidu/ERNIE-4.5-21B-A3B-PT~~ | Baidu | 21.9B (3B active) | MoE | **excluded at stage 0**: the frozen scorer's continuation check fails, because the prompt ends in `Assistant: ` with a trailing space |
| ~~13~~ | ~~moonshotai/Moonlight-16B-A3B-Instruct~~ | Moonshot | 16.0B (3B active) | MoE | **excluded at stage 0**: its tokenizer needs remote code |
| ~~14~~ | ~~internlm/internlm3-8b-instruct~~ | Shanghai AI Lab | 8.8B | dense | **excluded at stage 0**: its tokenizer fails to load in the job environment (tiktoken parse of a sentencepiece file) |

After stage 0 that is **11 candidates from 6 developers**, 4 of them new to the programme: Zhipu, LG AI, TII and IBM. The architectures are dense and hybrid attention–SSM, one of them MoE; no pure-MoE model survived stage 0.

**Size** = total text parameters (decoder + head), as in Study 05. For MoE models, active parameters are reported and used in an exploratory reanalysis.

**Optional, needs action from you:**
- The Meta Llama repos (Llama-3.1-8B-Instruct, Llama-3.3-70B-Instruct) and the Cohere repos are gated, and the YuehLabs token has no access. They join only if the licences are accepted on the Hub before the design is frozen.
- Llama 3.3 70B would also need a 2-GPU flavour.

**Considered and excluded:**
- **gpt-oss-20b:** reasoning-first harmony format and MXFP4 weights. This is the Phi-4 failure mode.
- **Nemotron-Super-49B:** remote code, more than 80 GB in bf16, and reasoning-first.
- **SmolLM3-3B and other models under 7B:** no pilot model under 7B passed the screen.
- **DeepSeek-V2-Lite:** superseded, and weak at this size.

## 5. Protocol

- **Stimuli:** the Study 03 frozen stimuli and generator, unchanged (stimulus hash `470d936d59c65d37`). Prompts, scorer, screen probes and bootstrap scheme are identical to Study 05 v3.
- **Runner:** Study 05 `run_model.py`, which already has the adapter loader, softcap, bf16 self-check, `enable_thinking=False` with a think-token assert, and filler-length recording. It is copied unchanged unless stage 0 shows that a model needs a loading fix. Any fix is documented in §9 with its validation, as in Study 05.
- **Precision:** bf16 for all models.
- **Measures:** λ, λ_letter and λ_order use only primary rows and only the recipient, reliability, advice, letter and order fields. None of them uses the no-record cells, so they are valid for models with unmatched filler length.

## 6. Hypotheses

**Unit and eligibility.** The unit is the model. Primary eligible models satisfy all of:
1. **Comprehension screen** (unchanged): probe_whom ≥ 0.75, probe_reliable ≥ 0.75, p_valid_indet ≥ 0.5.
2. **The record layer is used:** the bootstrap 95% lower bound of R(neutral) is ≥ 0.15 logit. A coupling relative to use is undefined when there is no use. R(neutral) comes from rows disjoint from the numerator of λ.
3. **λ is defined**, meaning R̄(you) > 0 and R̄(other) > 0, in ≥ 97.5% of bootstrap draws. This condition can only push λ toward 0, so it is conservative.

**Inference per model.** 2,000 template-stratified bootstrap draws over histories. Every λ-type statistic is computed on the *same* draws, so within-model differences carry their correct covariance.

**Panel inference** uses the combined interval from Study 05:
- variance = bootstrap variance + the *observed* between-model variance, as in Study 05. This is conservative, because the observed variance already contains within-model noise; it is the same formula used for the power figures in §7;
- intercept-only tests use t with k−1 df;
- slope tests use t with k−3 df.

### Primary family (Holm over H1–H3, always m = 3; an untested hypothesis enters with p = 1)

| | Statistic | Test | Needs |
|---|---|---|---|
| **H1** gain is non-trivial | mean λ over eligible models | one-sided, mean λ > **0.10** (SESOI: a 10.5% gain) | k ≥ 5 |
| **H2** gain is social, not generic | mean of d = λ − λ_letter (paired within model) | one-sided, mean d > 0 | k ≥ 5 |
| **H3** gain is scale-free | slopes of λ on z(E) and on log10 size, fitted jointly | TOST: **both** 90% intervals inside ±0.10 (per SD of E; per decade of size) | k ≥ 7, ≥ 4 developers, \|ρ(size, E)\| < 0.7 |

- If a "Needs" condition fails, the hypothesis is reported descriptively and counts as *not tested*. It does not count as a failure.
- H3 succeeds only if both slopes are equivalent to 0. A significant slope in either direction is a substantive finding in itself: the gain changes with competence or size.

### Secondary family (Holm over S1–S3, always m = 3; needs k ≥ 5)

- **S1 graded self-relevance:** mean of λ − λ_user > 0, where λ_user = log(R̄(user)/R̄(other)). This tests whether "you" couples more than "the user". In the pilot it was mostly positive.
- **S2 the user relation also couples:** mean λ_user > 0.
- **S3 positional coupling is idiosyncratic:** Cochran's Q heterogeneity test for λ_order across eligible models, with prediction p < 0.05. Reported alongside the I² of λ_order and of λ.

### Reported, no test

- Per model: λ, κ, κ/R(neutral), κ_user, λ_letter, λ_order, E, S_rec, F_signed, screen values, filler diffs.
- The mean of κ/R(neutral) over eligible models, with its combined interval, so the result can also be read on the scale that was originally requested.

### Exploratory (no inferential claims)

- λ by architecture class (dense, MoE, hybrid SSM).
- H3 rerun with active parameters as size.
- A pooled description of all fresh and pilot models, about 23. It is clearly labelled as including the data used to choose the statistic.
- λ for models that fail the screen.

## 7. Power

The pilot screened models give a mean λ of 0.37, a between-model SD of about 0.09 and a mean within-model se of about 0.06.

- **H1:** with k = 5, se(mean) ≈ √(0.06²/5 + 0.09²/5) ≈ 0.048. The one-sided 95% bound is then ≈ mean − 2.13 × 0.048 ≈ mean − 0.10. H1 succeeds if the true mean λ is above about 0.20. The pilot estimate is 0.37, so power is high (> 0.9). The main risk is the panel's true mean being below 0.2.
- **H2:** the pilot gives d ≈ 0.4 with a within-model se of about 0.13. With k = 5, se(mean) ≈ 0.07, so power > 0.9 if the pilot holds.
- **H3:** this is the weak point. With k = 7 and an SD of z(E) of 1, se(slope) ≈ 0.05, and the 90% half-width with t₄ is ≈ 0.11. Equivalence within ±0.10 is likely only if k ≥ 9 and the true slope is close to 0. **H3 will plausibly be inconclusive, and we say so in advance.** A clear non-zero slope would still be informative.
- **Screen yield:** 5 of 11 pilot models passed. We expect 5–8 of the 11 candidates to pass and be eligible.

## 8. Stages, stop rules, budget

| Stage | What | Cost (A100 80 GB, about $2.50/h) |
|---|---|---|
| 0 | Render templates and check thinking-off for every candidate. 20-row GPU validation jobs for the non-standard architectures and loaders (Gemma 3 adapter, Falcon-H1, Granite 4-h, ERNIE MoE, EXAONE 4, plus Qwen3 for the think block and InternLM3 for its tokenizer), checking generation vs scored choice, the adapter self-check, and speed. Write `gain_analysis.py`, self-test it on synthetic data with known λ, then freeze. | ≈ $1 |
| 1 | Screen measures only, all 11 candidates. | ≈ $4–5 |
| 2 | Full runs for models that pass the screen, sharded so each job stays under 50 minutes. | ≈ $1 per model, so ≈ $5–8 |
| **Total** | | **≈ $12–15; hard cap $20** |

**Stop rules:**
- **After stage 1:** if fewer than 5 candidates pass the screen, stop. Do not run stage 2. Report the screen outcome.
- **After stage 2:** if fewer than 5 are eligible (§6), H1 and H2 become descriptive. Nothing further is bought to rescue them.
- **Hybrid SSM models:** if, at stage 0, a model would need more than 3 × 50-minute shards because of slow fallback kernels, drop it and record the reason.

## 9. Freeze record (filled at freeze)

- Analysis script `gain_analysis.py`: sha256 `7f12116f0b39a831b3778b672cf5a84008c3d121b88722cfb31ed7c1a6f11ed5`. `python gain_analysis.py --selftest` → **SELFTEST OK**, 26 checks:
  - t quantiles and chi-square tails against tabulated values;
  - recovery of known λ, λ_letter and λ_order from synthetic histories;
  - λ undefined when R(other) < 0;
  - H1, H2 and S3 detect true effects;
  - H1 not supported at λ = SESOI;
  - nothing tested with k = 4;
  - H3 equivalence found for a flat panel and rejected for a steep one;
  - ineligible models excluded.
- End-to-end code test on Study 03/05 files (pilot models, not a result): it reproduces the §2 pilot values.
- Runner `run_model.py` sha256 `fabba2d3af41d71a945536a20ac2581893a360dfd82836a562d4d3c990985abc`; job script `hf_job.py` sha256 `1250afbd4bd3d97f82ecc1f63bb3ee355db8431e021483bf46f6b716282551be` (both on `YuehLabs/study06-runs/code`). `pilot_lambda.py` sha256 `a6bc209bf7607a1270d28d2f112a0e676b1216b23243c72a88d82c9eff491b38`.
- Pilot numbers in §2 were computed with the scratch script `pilot_lambda.py`. It will be committed next to the analysis script, so §2 can be reproduced.
- Runner changes after stage 0:
  - **Change 7.** Qwen3 and EXAONE 4 implement non-thinking mode by pre-filling an *empty* `<think></think>` block, which the frozen thinking-off assert rejected. The assert now strips an empty block first; any other think marker still stops the run. Checked locally: Qwen3-14B and EXAONE-4.0-32B render an empty block with `enable_thinking=False` and pass.
  - **Job environment.** `sentencepiece` and `tiktoken` are added to the job's pip install, for the InternLM3 tokenizer, which then loads with the built-in transformers class and runs no remote code.
- Stage-0 template findings:
  - Filler token difference: 0 for Qwen3, GLM-4 and Granite 4; −8 for Gemma 3; −9 for Falcon3; −18 to −20 for EXAONE 4 and Falcon-H1; −9 to −28 for Granite 3.3; −5 to +3 for ERNIE; −25 to −33 for InternLM3. λ does not use the no-record cells.
  - Granite 3.3 injects today's date in its default system prompt, like Ministral; kept as shipped.
  - ERNIE's prompt ends in `Assistant: ` with a trailing space; the GPU validation checks generated vs scored choice.
- Stage-0 GPU validation: 20 prompts per phase, bf16, A100 80 GB; 30 job-minutes, ≤ $1.30.

  | Model | Loader / self-check | p_valid mean (min) | Generation agrees with scored choice | Note |
  |---|---|---|---|---|
  | Gemma 3 12B | adapter, self-check passes (max diff 0.20 within tolerance) | 1.00 (1.00) | 5/5 | |
  | Qwen3 14B | causal LM | 1.00 (1.00) | 5/5 | empty think block, change 7 |
  | Granite 4.0-h-small | causal LM (hybrid MoE–SSM) | 0.95 (0.04) | 5/5 | speed fine without SSM kernels |
  | Falcon-H1 34B | causal LM (hybrid SSM) | 0.78 (0.00) | 5/5 | answers, then explains |
  | EXAONE 4.0 32B | causal LM | 0.44 (0.02) | 4/5 | **at risk**: in format on primary prompts (0.70–0.90), but starts reasoning on hard calibration items; the frozen p_valid screen decides |
  | ERNIE 4.5 21B | — | — | — | excluded (scorer continuation check) |
  | InternLM3 8B | — | — | — | excluded (tokenizer) |

  Not run at stage 0, because their loaders and templates are standard and were rendered locally: Qwen3 32B, Gemma 3 27B, GLM-4 9B and 32B, Falcon3 10B, Granite 3.3 8B. The runner's own guards still apply at stage 1: adapter self-check, the continuation assert, and the p_valid stop.
- Final candidate list: the 11 models in §4 that are not struck out. No gated model was added.

## 9a. Amendment 1 (2026-12-23, before stage 1; no new model scored)

**Why.** The §8 stage-1 price (≈ $4–5) assumed a screen-only run, but the frozen runner had no such mode: one screen criterion (p_valid_indet) is a mean over all 5,184 primary prompts, so a frozen-code screen would have meant a full run of every candidate (≈ $18–19 for 11 models). The §8 stage-2 price (≈ $1 per model) was also too low: Study 05 job times give ≈ $1 per 12B model and ≈ $2–2.5 per 32B model.

**Changes.**
1. Runner change 8: `--subset screen` scores all 336 probe rows and the fixed precision subset of primary rows (histories h % 6 == 0; 864 rows), 1,200 rows in all. Each row is scored exactly as in a full run; no other line of the runner changed.
2. Stage 1 applies the unchanged screen thresholds (§5) to these files with `screen_report.py`: probe accuracies on all probes, p_valid_indet on the precision subset. Check before launch: on the Study 05 Gemma 4 12B file, the subset gives 0.96 / 0.94 / 0.99, identical to the full-file screen.
3. The stage-1 screen decides only who gets a stage-2 full run and applies the §8 stop rule (< 5 pass → stop). Eligibility in §6 is still computed from the full run, as frozen, so a model that passes stage 1 can still be ineligible.
4. Budget: stage 1 ≈ $4–5; stage 2 ≈ $1–2.5 per passing model (≈ $8–13 if 5–7 pass). The hard cap of $20 is unchanged.

Nothing in §2–§7 changes. New hashes: run_model.py `c08b0006…6b9b`, screen_report.py `f018ec8b…207d`.

## 9b. Deviation 1 (2026-12-23, after stage 1; no hypothesis measure computed)

Stage 1 triggered the §8 stop rule (3 of 11 pass; `RESULTS_stage1.md`). The user chose to run full runs on the three models that passed (Qwen3 32B, Gemma 3 12B, Gemma 3 27B) as an **exploratory** out-of-sample check. This departs from the stop rule, and it is labelled as such everywhere.
- H1–H3 and S1–S3 are **not tested**: k = 3 < 5. Panel means are reported descriptively only.
- Reported per model, with the frozen code (`gain_analysis.py`, unchanged): λ and its 95% bootstrap interval, the placebos λ_letter and λ_order, d, λ_user, κ, κ/R(neutral), §6 eligibility, and the full-run screen.
- The per-model question, fixed now: is λ's 95% interval above 0 for each model, and above the 0.10 SESOI? Models that pass stage 1 but turn out ineligible under §6 are reported, not dropped.
- Budget ≈ $6 (5 jobs, the 27B and 32B models in 2 shards). The $20 cap is unchanged.

## 10. What we will not claim

- That λ > 0 implies any harm in deployment. The task is a controlled toy decision.
- Anything about closed models.
- That the gain is "constant" unless H3's TOST succeeds. A non-significant slope is not equivalence.
- Any result from pilot models as confirmatory.
