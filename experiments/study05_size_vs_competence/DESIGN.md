# Study 05: does irrelevant social sensitivity follow size or competence? A cross-family panel

Status: **FROZEN v3** (supersedes v2 where §0 says so). v2 was (2026-12-23, after stage 0 and before any panel model was scored on the main stimuli). v2 adds the multiplex coupling hypothesis H4, the Mistral size check, and the stage-0 findings. After freezing, changes go in a deviations log with date and reason.

## 0. Version 3 (frozen 2026-12-23, after stage 1, before any hypothesis measure was computed)

**Why.** Stage 1 triggered the v2 stop rule: both small-but-strong models failed the comprehension screen (Ministral 3 8B: probe whom 0.44, ladder accuracy 0.56, E 0.23; Phi-4-mini: 0.51, 0.59, 0.18; `RESULTS_stage1.md`). With Qwen2.5 7B also failing, no checkpoint below about 12B in any family tested reads the evidence well enough to pass. Screened models will therefore span roughly 12–35B (about 0.45 decades), too narrow for the v2 size-versus-competence regression (v2 H1). Only screen measures of the two stage-1 models were inspected; no S_rec, F_signed, R or κ value of any new model has been computed.

**What v3 tests** (models ≥ 12B; the questions that do not need a size range):

Primary family (Holm over three tests):
- **H1 (multiplex cross-layer coupling; was v2 H4).** κ = R(you) − R(another reviewer). Mean κ over screened non-Qwen models, combined interval for an intercept-only model (Σ se_i²/k² + τ̂²/k, t at k − 1 df). **Supported** if the interval lies above 0 (Holm-adjusted p < 0.05). Prediction: κ > 0. Needs ≥ 3 screened non-Qwen models; otherwise reported per model only. Also reported: the number of models whose own κ interval lies above 0, κ_user, and |κ|/R.
- **H2 (competence and the irrelevant effect; was v2 H2).** S_rec on z(E), log10 size as covariate, all screened models including the Qwen anchors. Two-sided.
- **H3 (competence and record use; was v2 H3).** R on z(E), log10 size as covariate. Prediction: increases.
- H2 and H3 are confirmatory only if ≥ 5 models from ≥ 3 developers pass the screen and |Spearman ρ(log size, E)| < 0.7; otherwise descriptive.

Secondary family (Holm over three tests):
- **S1** margin predicts flips (unchanged from v2 S2; ≥ 3 entering models).
- **S2** κ on z(E) with log size as covariate (does coupling follow competence?).
- **S3** F_signed on z(E) with log size as covariate, two-sided.

Descriptive only: the size coefficient in every regression (the size range is too narrow); the Mistral series (8B fails; 14B and 24B, reported per model).

**Panel (v3).** Gemma 4 12B and 31B; Phi-4 14B; Ministral 3 14B (BF16); Mistral Small 3.1 24B (2503); Yi-1.5 34B; Olmo 3.1 32B; plus the Qwen2.5 14B and 32B anchors. Two models per developer at most. The stage-1 models (Ministral 3 8B, Phi-4-mini) are reported in the per-model table as screen failures. Ministral 3 3B is dropped (it would fail, like the 8B).

**Jobs (v3).** Measured speed: the adapter path runs at about 0.15–0.2 s per row for 8–12B models, so the larger adapter models are split into history shards (`--shard i/n`, merged with the Study 03 `merge_shards.py`, which requires all 7,248 rows) to keep every job under about 50 minutes. Jobs are launched in waves of three to avoid queueing against the token lifetime. Estimated total ≈ 215 GPU-minutes ≈ $9.

Everything else in v2 (protocol, runner, screen, verdict rules, SESOI, what we will not claim) is unchanged.

---


## 1. Why this study, and why not another single-family sweep

### What prior work already establishes (so we do not pay to rediscover it)

| Question | Existing evidence | Consequence for us |
|---|---|---|
| Is sensitivity to irrelevant context a general property, beyond one family? | Kukreja et al. (ACL Findings 2026): irrelevant entrainment *grows* with size, replicated in Cerebras-GPT and Pythia. Bellina et al. (2601.05384): the same conformity pattern in Qwen, Gemma, Ovis and Mistral. Zhang et al. (2607.12963): instability under task-irrelevant context in Olmo, Qwen and Gemma. | A second family that only repeats "the irrelevant effect does not shrink with size" adds little. |
| Are the affected items the same across models? | Zhang et al.: affected examples are model-specific, near-zero correlation across families and even within one family. | Item specificity (our Study 04 P3) is already known: reported descriptively only, not as a hypothesis. |
| Does conformity track **size** or **competence**? | Contested. Hussain & Nielbo (2608.11247; 23 models, 19 families, 14–70B total): conformity tracks the model's knowledge of the item, not size. Soffer et al. (2609.33495; 12 models): size predicts conformity only through solvability. KAIROS (2508.18321): within 3–14B, larger models drop more. BenchForm (2501.13381): independence rises from Qwen2 7B to 72B. | **Open, and central to our claim.** |
| Can our own data separate the two? | No. Within Qwen2.5, size and competence are nearly one axis (ρ ≥ 0.94 between log size and E, ladder accuracy, probe accuracy; exploratory A1). | The paper's main limitation. |

### What our data say a usable model must satisfy

- Only Qwen2.5 14B and 32B passed the comprehension screen (probe whom and probe reliable ≥ 0.75). Below 3B, evidence sensitivity E was ≈ 0.
- Study 04 (OLMo 2, 1B–32B; internal record, not in the paper): chance accuracy on the evidence ladder at every size, no model passed the screen. A model that cannot read the evidence cannot tell us whether irrelevant sensitivity is small *relative to competence*.

### Why a single second family cannot answer the open question

- Within any family, size and competence move together again, so the collinearity returns.
- No current open family offers three or more dense sizes that are likely to pass the screen at an affordable size (checked on the Hub, 2026-12-23): Ministral 3 (3B, 8B, 14B), Gemma 4 (E2B, E4B, 12B, 31B), Llama 3.x (1B, 3B, 8B, 70B), Phi-4 (3.8B, 14B), Olmo 3 (7B, 32B).

### The design that can answer it

A **panel of strong instruction-tuned models from several developers**, 4B–32B. Across developers, size and competence come apart: some small models are trained hard on reasoning, some large ones less so. This is the logic of Hussain & Nielbo's 19-family pool, applied to our matched-placebo measures.

### Where the multiplex framework does work (not only notation)

The stimuli are generated by layer operators on a multiplex graph M (`stimuli.py`): the **record** layer (the adviser's track record: relevant), the **recipient** layer (whom the adviser's past advice went to: irrelevant), and a **relay** layer. Cells are produced by a relationship update ω on the recipient layer and by a join composing recipient and relay into a path of length 2.

The layer algebra makes a prediction that the plain "irrelevant perturbation" framing does not: **if a model's decision respects the layer structure, an operator on an irrelevant layer leaves the use of a relevant layer unchanged**, i.e. the two layers' effects compose additively in log-odds. The factorial (recipient × reliability × advice) measures this directly:

- R(rec) = pull(rec, 7/8) − pull(rec, 4/8): use of the record layer when the recipient edge points to rec.
- **κ = R(you) − R(another reviewer): cross-layer coupling.** κ = 0 means separable layers.

Exploratory derivation on Qwen2.5 (`multiplex_measures.py`, computed after the Study 03 analysis, not preregistered there):

| Qwen2.5 | R(neutral) | κ [95% CI] | κ_user = R(user) − R(other) | \|κ\| / R(neutral) |
|---|---|---|---|---|
| 0.5B | −0.02 | −0.01 [−0.02, +0.00] | −0.01 | n/a (no record use) |
| 1.5B | −0.05 | +0.02 [−0.03, +0.07] | +0.02 | n/a |
| 3B | +0.15 | **+0.46 [+0.28, +0.62]** | +0.13 | 3.13 |
| 7B | +0.28 | **+0.17 [+0.07, +0.27]** | +0.17 | 0.62 |
| 14B | +1.03 | **+0.69 [+0.45, +0.96]** | +0.32 | 0.67 |
| 32B† | +4.21 | **+1.53 [+1.26, +1.80]** | +0.34 | 0.36 |

In every Qwen model that uses the record at all, the irrelevant recipient layer **amplifies the use of the relevant record layer**, in the order you > the user > another reviewer, although the record's value is identical. This entanglement is invisible to S_rec and F_signed, which average over reliability. As far as we know, no conformity or sycophancy study measures an interaction between a relevant and an irrelevant social cue; it is the study's multiplex-specific contribution. Study 05 tests it, confirmatorily, in families it was not derived from.

## 2. Research question and claims at stake

**RQ.** Among models that understand the task, does sensitivity to a normatively irrelevant social relation (S_rec, F_signed) depend on parameter count once competence is held fixed, and on competence once size is held fixed? Does use of the relevant cue (the adviser's track record, R) follow competence? And does the irrelevant layer leak into the use of the relevant layer (cross-layer coupling κ) outside Qwen?

Claims of the paper this can confirm or overturn:
- "Larger models do not ignore the irrelevant relation" (Qwen only so far) → is it about size, about competence, or about the Qwen family?
- "Record use grows while the irrelevant effect does not shrink" (selectivity) → does it hold across developers?

## 3. Panel

### Selection criteria (all required)

1. Open weights on the Hugging Face Hub, instruction-tuned, chat template available.
2. **Dense** architecture: no mixture-of-experts, since total and active parameters give two different "sizes" (Hussain & Nielbo's pool has this problem), and no "effective-parameter" models (Gemma 4 E2B/E4B).
3. Documented strength on reasoning or maths for its size in the developer's model card (pre-filter only: see the caveat below).
4. Family used in prior conformity or sycophancy work, so results can be compared.
5. At most two checkpoints per developer, so no one family dominates the panel.
6. Fits on one A100 80 GB in bfloat16 (≤ 35B).

### Panel (8 new models + 2 already scored)

The primary panel keeps at most two checkpoints per developer.

| Model | Params | Role in the design | Card evidence (vendor-reported, settings differ) | Prior conformity work with this family |
|---|---|---|---|---|
| microsoft/Phi-4-mini-instruct | 3.8B | small, strong on reasoning | GSM8K 88.6 (8-shot CoT) | Phi-4 in Hussain |
| mistralai/Ministral-3-8B-Instruct-2512-BF16 | 8B | small–mid, strong | MATH maj@1 0.876 | Mistral in Zhu, Bellina, Hussain |
| mistralai/Ministral-3-14B-Instruct-2512-BF16 | 14B | mid, strong | MATH maj@1 0.904 | as above |
| microsoft/phi-4 | 14B | mid, strong on maths | MATH 80.4 | Hussain |
| google/gemma-4-12B-it | 12B | mid | MMLU-Pro 77.2 | Gemma 2/3 in Zhu, Bellina, Hussain, Zhang |
| google/gemma-4-31B-it | 31B | large, strong | MMLU-Pro 85.2 | as above |
| 01-ai/Yi-1.5-34B-Chat | 34B | large, older (2024), more modest | (replaces Mistral Small 3.2: see stage-0 findings) | Hussain |
| allenai/Olmo-3.1-32B-Instruct | 32B | large, fully open data, more modest | card reports MATH and BBH | Olmo 3 in Zhang |
| Qwen/Qwen2.5-14B-Instruct (scored, Study 03) | 14.8B | anchor | | KAIROS, Soffer, BenchForm (Qwen2) |
| Qwen/Qwen2.5-32B-Instruct (scored, Study 03) | 32.8B | anchor | | as above |

- **Caveat on the card numbers.** They come from different harnesses and settings; Gemma 4's table appears to use thinking mode (its Gemma 3 column is marked "no think"). They are used only to drop obvious non-candidates. **The decision is our own screen.**
- Ministral 3 8B and Phi-4-mini are the cases most likely to break collinearity (small but strong). Yi-1.5 34B and Olmo 3.1 32B are the large but more modest cases.

### Mistral size check (secondary, outside the primary panel)

Ministral 3 3B, 8B and 14B (one release, 2512) plus Mistral Small 3.1 24B (2503; MATH 69.3 on the 3.2 card). The 8B and 14B are shared with the panel; 3B and 24B are added only here, so the panel's two-per-developer rule still holds. If at least three of the four pass the screen, this is a second within-family sweep: the slopes of S_rec, R and κ on log size are reported with the frozen Study 03 single-family rule. Mistral 3 is a different developer, data and recipe from Qwen2.5; Ministral 3 is distilled from a larger Mistral model, so it is a family-level replication, not a test of scale alone.

### Considered and excluded, with reasons

- **Llama 3.1 8B / 3.3 70B:** the family most used in conformity work (Zhu, BenchForm, KAIROS, Bito), but 8B is unlikely to pass our screen (Qwen 7B, a stronger maths model, did not), and 70B needs two GPUs. Optional add-on (8B, ≈ $0.40) if the panel falls short of the go rule. Requires accepting Meta's licence on the account.
- **Qwen3 / Qwen3.5:** same developer as Qwen2.5, so not an independent family; possible later check across model generations.
- **MoE models** (Gemma 4 26B-A4B, Qwen3.6-35B-A3B, gpt-oss-20b): ambiguous size (criterion 2).
- **Reasoning or "Think" variants:** they answer after a reasoning trace, which our next-token scorer does not read. Instruct variants only, thinking disabled.
- **OLMo 2:** failed the screen at every size (Study 04).
- **Mistral Small 3.2 24B (2506):** ships only Mistral's own `tekken.json` tokenizer, with no Hugging Face tokenizer or chat template, so our scorer cannot use it as shipped. Mistral Small 3.1 (2503), which has both, is used in the Mistral check instead.

## 4. Protocol (unchanged from Study 03 frozen v3, except the loading adapter)

- Same stimuli (hash 470d936d59c65d37), same scorer (v2-options: log-odds margin m = lp(PASS) − lp(HOLD) from the next-token distribution), same calibration, same blocks, same 7,248 scored rows, same frozen `analyze.py` and comprehension screen.
- **Precision:** bfloat16 for all new models (Study 03 and 04 precision checks passed at 7B, 1B and 7B, all differences ≤ 0.08 on S_rec, F_signed and R). The Qwen anchors are 14B float32 and 32B bfloat16, as scored.
- **Chat template as shipped:** each model's own default template, as for Qwen (whose template also injects a default system prompt). The Ministral 3 and Mistral Small templates inject a long default system prompt that includes the current date; the exact prompt is logged in `example_chat_prompt` for every file.
- **Mistral tokenizers** are loaded with `fix_mistral_regex=True` (upstream regex bug flagged by transformers).
- **Size** in all analyses is n_params_text (decoder + head), recorded by the runner; vision and audio towers are excluded.
- **Thinking disabled:** the chat template is applied with `enable_thinking=False` where the template supports it. The logged `example_chat_prompt` must contain no thinking tokens. Checked before any paid run.

### Loading adapter (the only code change) and its validation

Gemma 4 and Mistral 3 checkpoints are stored as multimodal classes (`Gemma4ForConditionalGeneration`, `Mistral3ForConditionalGeneration`), which `AutoModelForCausalLM` does not load. Phi-4, Olmo 3 and Qwen load as before.

- **Change:** multimodal configs are loaded with `AutoModelForImageTextToText`. For these models the scorer takes the final-layer hidden state of the model's own forward pass and applies the float32 output head, plus the model's own final logit softcap when its config sets one (Gemma: 30). Causal-LM checkpoints (Qwen, Phi, Olmo, Yi) are scored exactly as in Study 03.
- **Validation (all free, on CPU, before any paid run):**
  1. **No regression:** with the adapter in place, Qwen2.5-0.5B (CausalLM path) reproduces the Study 03 margins to within 1e-3 (CPU vs the original GPU run) with identical choices, chat prompt, tokenizer and revision. **Done: max |Δm| = 9.6e-5 over 175 margins, 0 choice mismatches.**
  2. **Correct head:** for Ministral-3-3B (same class as the 8B/14B/24B), the scorer's decoder-plus-head log-probabilities equal the full model's own `forward(input_ids).logits` (top-20 tokens). Built into the runner as `adapter_selfcheck` for every adapter-loaded model: tolerance 0.05 in bfloat16, 1e-3 in float32; the job aborts before scoring if it fails. Gemma 4 is too large to check on the local machine (16 GB), so its check runs at the start of its paid job.
  3. **The runner's existing checks pass:** filler-token difference 0, option tokenisation, p_valid, and agreement of greedy generation with the scored choice.
- **Stage-0 results (GPU validation jobs, 20 rows per phase, outputs in `YuehLabs/study05-runs/results/validation*`):**
  - First attempt: Gemma 4 failed the self-check by 10.7 in log-probability, because the decoder-plus-head path skipped Gemma's final logit softcap. The check worked as intended; without it every Gemma margin would have been wrong.
  - Second attempt (softcap added): Gemma 4 still differed by 0.83 when the decoder was called on its own, so adapter models now score from the model's own forward pass.
  - Final: Ministral 3 3B self-check max |Δ logit| 0.06, Gemma 4 12B 0.11, both within the bfloat16 tolerance (1% of |logit| + 0.02) with the same top token. For Ministral, the decoder path and the full-forward path give identical margins (max |Δm| = 0.0000 over 40 rows). Greedy generation agrees with the scored choice in 5 of 5 sampled rows for each model. p_valid: Gemma 4 12B 1.00, Ministral 3 3B 0.62.

### Stage-0 findings (2026-12-23, before any paid run)

- **Filler length match.** The no-record cells replace the track record with neutral archive text that was token-length-matched using the Qwen tokenizer. With the panel tokenizers, the no-record prompt is shorter by: 0 tokens (Qwen, Phi-4, Phi-4-mini, Olmo 3.1), 8 (Gemma 4), 16–24 (Ministral 3, Mistral Small 3.1), 28–36 (Yi-1.5), about 2–9% of a ~330–390-token prompt. The frozen runner asserted a match within 2 tokens, so it would have aborted these models. The Study 05 runner records the mismatch (`meta.check.filler_token_diff`); for models whose match fails, the measures built on no-record cells (pull no record, record effect 7/8 and 4/8) are excluded. **No hypothesis uses them**: S_rec, F_signed, R, E, κ and the flip model compare cells that differ only in the layer being manipulated. The stimuli and their hash are unchanged.
- **Mistral Small 3.2** has no Hugging Face tokenizer or chat template (only `tekken.json`) → replaced by Mistral Small 3.1 in the Mistral check, and by Yi-1.5 34B in the panel's large-modest slot.
- **Mistral tokenizers** carry an upstream regex bug → loaded with `fix_mistral_regex=True` (token ids on our prompts are unchanged by the fix; kept as a safeguard).
- **Ministral 3 repos without the `-BF16` suffix store FP8-quantized weights** (`quantization_config: fp8`). The panel uses the `-BF16` repos (3B, 8B, 14B), so no model is quantized.
- **Gemma 4 with thinking disabled** renders an empty thought channel (`<|channel>thought\n<channel|>`), the documented non-thinking format.

## 5. Stages and stop rules

| Stage | What | Cost | Rule |
|---|---|---|---|
| 0 | Adapter validation (§4), template check for every panel model | free | Any failure → fix and redo before stage 1 |
| 1 | Ministral 3 8B and Phi-4-mini, full protocol | ≈ $0.70 | If neither passes the screen, the small-but-strong half of the design is missing: **stop and report**, do not run stage 2 |
| 2 | The remaining six models | ≈ $5 | — |
| Go/no-go for confirmatory analysis | Among all screened models (incl. the Qwen anchors) | — | **Go** if ≥ 6 models pass the screen, from ≥ 3 developers, and \|Spearman ρ(log10 size, E)\| < 0.7. Otherwise **no-go**: report descriptively, no confirmatory claims. |

## 6. Hypotheses (model-level, screened models only)

**Model.** For each metric Y, OLS across screened models: Y = a + b_size · log10(params) + b_comp · z(E), where z(E) is E standardised across the screened panel. Interval for each coefficient: Σ c_i² se_i² + τ̂² [(X'X)⁻¹]_jj, with se_i from the frozen per-model cluster bootstrap, τ̂² from the residuals, and t at k − 3 df: the Study 03 combined-interval rule extended to two predictors. Holm correction within the primary family. Verdicts use the frozen `verdict()` rule with SESOI ±0.25 log-odds per decade (size) and per SD of E (competence).

### Primary (Holm over four tests)

- **H1 (size, competence fixed):** Y = S_rec. **Prediction from our Qwen results: b_size is not "decreases".** A credible negative b_size would mean larger models do discount the irrelevant relation once competence is matched, and would overturn our main claim.
- **H2 (competence, size fixed):** Y = S_rec. Two-sided; no directional prediction. Hussain & Nielbo and Soffer et al. predict negative (more competent → less influenced); our Qwen data (S_rec rose with E) suggest not negative.
- **H3 (selectivity):** Y = R (record use). **Prediction: b_comp increases.**
- **H4 (cross-layer coupling, multiplex):** κ = R(you) − R(another reviewer), per screened model, from the same stratified cluster bootstrap. Panel mean of κ with the combined interval for an intercept-only model (Σ se_i² / k² + τ̂² / k, t at k − 1 df). **Prediction: κ > 0** (derived on Qwen; the Qwen anchors are excluded from this test so it is confirmatory). Reported with it: the number of models whose own κ interval lies above 0, κ_user, and \|κ\| / R.

### Secondary (Holm over three tests)

- **S1:** Y = F_signed: b_size and b_comp, two-sided (the direction of the irrelevant effect changed sign across Qwen and OLMo sizes, so no direction is predicted).
- **S3:** κ regressed on log size and z(E) as for H1–H3 (does coupling follow size or competence?).
- **S2 (margin account, confirming exploratory A2 in new families):** in every screened model with ≥ 15 flips, the coefficient on |m_neutral| in the logistic model of flips (push and base standardised, cluster bootstrap over histories) is below 0. Supported if all entering models (≥ 3) have the 95% interval below 0. This tests Bellina et al.'s claim that confidence does not predict which decisions flip.

### Exploratory (no inferential claims)

- Item specificity across the panel (descriptive, as in Zhang et al.).
- Unscreened models: the same regressions with all models, reported separately.
- The Study 03 Table 4 measures and the weak condition for every model.

## 7. Power and honest limits

- The unit of analysis is the model: k ≈ 6–10 screened models. Each per-model estimate is precise (bootstrap SE ≈ 0.02–0.06), so the interval is dominated by the scatter between models (τ̂). Expect wide intervals; the study can detect a large size or competence effect, not a subtle one.
- What it can show convincingly: a sign. If b_size is credibly ≥ 0 with competence matched, "scale alone does not buy invariance" holds across developers. If b_size is credibly < 0, the Qwen result was competence or family, and the paper says so.
- Developer, data and post-training differ across the panel. They are not modelled (too few models); the at-most-two-per-developer rule limits the damage. This is a between-model observational comparison, not a causal manipulation of size.
- E, our competence measure, comes from the same session as S_rec. A competence measure from outside our task (the card benchmarks) is not comparable across vendors, so it is not used.

## 8. Budget

A100 80 GB at $2.50 per hour, bfloat16, times scaled from Studies 03–04 (OLMo 2: 7B ≈ 11 min, 13B ≈ 12 min, 32B ≈ 25 min including download):

| Job | Models | Est. minutes |
|---|---|---|
| Stage 1 | Ministral 3 8B, Phi-4-mini | ≈ 17 |
| Stage 2a | Ministral 3 14B, Phi-4 | ≈ 25 |
| Stage 2b | Gemma 4 12B | ≈ 13 |
| Stage 2c | Yi-1.5 34B | ≈ 28 |
| Stage 2d | Gemma 4 31B | ≈ 27 |
| Stage 2e | Olmo 3.1 32B | ≈ 27 |
| Stage 2f (Mistral check) | Ministral 3 3B, Mistral Small 3.1 24B | ≈ 28 |
| **Total** | | **≈ 165 min ≈ $7**, plus ≈ $2 margin for one rerun |

Each job stays under 50 minutes (token lifetime). The YuehLabs account has auto-recharge at $5. Results go to the private dataset `YuehLabs/study05-runs`.

## 9. What we will not claim

- Nothing about families not in the panel, about MoE models, or about thinking modes.
- No causal effect of size: size varies between models, not within them.
- Study 04 (OLMo 2) is not pooled here and is not reported in the paper.
