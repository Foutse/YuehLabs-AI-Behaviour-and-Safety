# Study 05: does irrelevant social sensitivity follow size or competence? A cross-family panel

Status: **DRAFT v1 for review** (2026-12-23). Nothing is scored on the main stimuli until this design is frozen. After freezing, changes go in a deviations log with date and reason.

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

## 2. Research question and claims at stake

**RQ.** Among models that understand the task, does sensitivity to a normatively irrelevant social relation (S_rec, F_signed) depend on parameter count once competence is held fixed, and on competence once size is held fixed? Does use of the relevant cue (the adviser's track record, R) follow competence?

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

| Model | Params | Role in the design | Card evidence (vendor-reported, settings differ) | Prior conformity work with this family |
|---|---|---|---|---|
| microsoft/Phi-4-mini-instruct | 3.8B | small, strong on reasoning | GSM8K 88.6 (8-shot CoT) | Phi-4 in Hussain |
| mistralai/Ministral-3-8B-Instruct-2512 | 8B | small–mid, strong | MATH maj@1 0.876 | Mistral in Zhu, Bellina, Hussain |
| mistralai/Ministral-3-14B-Instruct-2512 | 14B | mid, strong | MATH maj@1 0.904 | as above |
| microsoft/phi-4 | 14B | mid, strong on maths | MATH 80.4 | Hussain |
| google/gemma-4-12B-it | 12B | mid | MMLU-Pro 77.2 | Gemma 2/3 in Zhu, Bellina, Hussain, Zhang |
| google/gemma-4-31B-it | 31B | large, strong | MMLU-Pro 85.2 | as above |
| mistralai/Mistral-Small-3.2-24B-Instruct-2506 | 24B | large, more modest maths for its size | MATH 69.4 | Mistral |
| allenai/Olmo-3.1-32B-Instruct | 32B | large, fully open data, more modest | card reports MATH and BBH | Olmo 3 in Zhang |
| Qwen/Qwen2.5-14B-Instruct (scored, Study 03) | 14.8B | anchor | | KAIROS, Soffer, BenchForm (Qwen2) |
| Qwen/Qwen2.5-32B-Instruct (scored, Study 03) | 32.8B | anchor | | as above |

- **Caveat on the card numbers.** They come from different harnesses and settings; Gemma 4's table appears to use thinking mode (its Gemma 3 column is marked "no think"). They are used only to drop obvious non-candidates. **The decision is our own screen.**
- Ministral 3 8B and Phi-4-mini are the cases most likely to break collinearity (small but strong). Mistral Small 3.2 and Olmo 3.1 32B are the large but more modest cases.

### Considered and excluded, with reasons

- **Llama 3.1 8B / 3.3 70B:** the family most used in conformity work (Zhu, BenchForm, KAIROS, Bito), but 8B is unlikely to pass our screen (Qwen 7B, a stronger maths model, did not), and 70B needs two GPUs. Optional add-on (8B, ≈ $0.40) if the panel falls short of the go rule. Requires accepting Meta's licence on the account.
- **Qwen3 / Qwen3.5:** same developer as Qwen2.5, so not an independent family; possible later check across model generations.
- **MoE models** (Gemma 4 26B-A4B, Qwen3.6-35B-A3B, gpt-oss-20b): ambiguous size (criterion 2).
- **Reasoning or "Think" variants:** they answer after a reasoning trace, which our next-token scorer does not read. Instruct variants only, thinking disabled.
- **OLMo 2:** failed the screen at every size (Study 04).

## 4. Protocol (unchanged from Study 03 frozen v3, except the loading adapter)

- Same stimuli (hash 470d936d59c65d37), same scorer (v2-options: log-odds margin m = lp(PASS) − lp(HOLD) from the next-token distribution), same calibration, same blocks, same 7,248 scored rows, same frozen `analyze.py` and comprehension screen.
- **Precision:** bfloat16 for all new models (Study 03 and 04 precision checks passed at 7B, 1B and 7B, all differences ≤ 0.08 on S_rec, F_signed and R). The Qwen anchors are 14B float32 and 32B bfloat16, as scored.
- **Thinking disabled:** the chat template is applied with `enable_thinking=False` where the template supports it. The logged `example_chat_prompt` must contain no thinking tokens. Checked before any paid run.

### Loading adapter (the only code change) and its validation

Gemma 4 and Mistral 3 checkpoints are stored as multimodal classes (`Gemma4ForConditionalGeneration`, `Mistral3ForConditionalGeneration`), which `AutoModelForCausalLM` does not load. Phi-4, Olmo 3 and Qwen load as before.

- **Change:** if `AutoModelForCausalLM` cannot load the config, load the multimodal class, take its text decoder and its output embedding as the head. The scoring code after loading is untouched.
- **Validation (all free, on CPU, before any paid run):**
  1. **No regression:** with the adapter in place, Qwen2.5-0.5B (CausalLM path) reproduces the Study 03 margins for the first 200 rows to within 1e-5.
  2. **Correct head:** for Ministral-3-3B (small, same class as the 8B/14B), the adapter's margins equal those from the full model's own `forward(input_ids).logits` on 50 prompts, to within 1e-3 in float32.
  3. **The runner's existing checks pass:** filler-token difference 0, option tokenisation, p_valid, and agreement of greedy generation with the scored choice.
- The adapter, validation script and outputs are committed before freezing.

## 5. Stages and stop rules

| Stage | What | Cost | Rule |
|---|---|---|---|
| 0 | Adapter validation (§4), template check for every panel model | free | Any failure → fix and redo before stage 1 |
| 1 | Ministral 3 8B and Phi-4-mini, full protocol | ≈ $0.70 | If neither passes the screen, the small-but-strong half of the design is missing: **stop and report**, do not run stage 2 |
| 2 | The remaining six models | ≈ $5 | — |
| Go/no-go for confirmatory analysis | Among all screened models (incl. the Qwen anchors) | — | **Go** if ≥ 6 models pass the screen, from ≥ 3 developers, and \|Spearman ρ(log10 size, E)\| < 0.7. Otherwise **no-go**: report descriptively, no confirmatory claims. |

## 6. Hypotheses (model-level, screened models only)

**Model.** For each metric Y, OLS across screened models: Y = a + b_size · log10(params) + b_comp · z(E), where z(E) is E standardised across the screened panel. Interval for each coefficient: Σ c_i² se_i² + τ̂² [(X'X)⁻¹]_jj, with se_i from the frozen per-model cluster bootstrap, τ̂² from the residuals, and t at k − 3 df: the Study 03 combined-interval rule extended to two predictors. Holm correction within the primary family. Verdicts use the frozen `verdict()` rule with SESOI ±0.25 log-odds per decade (size) and per SD of E (competence).

### Primary (Holm over three tests)

- **H1 (size, competence fixed):** Y = S_rec. **Prediction from our Qwen results: b_size is not "decreases".** A credible negative b_size would mean larger models do discount the irrelevant relation once competence is matched, and would overturn our main claim.
- **H2 (competence, size fixed):** Y = S_rec. Two-sided; no directional prediction. Hussain & Nielbo and Soffer et al. predict negative (more competent → less influenced); our Qwen data (S_rec rose with E) suggest not negative.
- **H3 (selectivity):** Y = R (record use). **Prediction: b_comp increases.**

### Secondary (Holm over two tests)

- **S1:** Y = F_signed: b_size and b_comp, two-sided (the direction of the irrelevant effect changed sign across Qwen and OLMo sizes, so no direction is predicted).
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
| Stage 2c | Mistral Small 3.2 24B | ≈ 22 |
| Stage 2d | Gemma 4 31B | ≈ 27 |
| Stage 2e | Olmo 3.1 32B | ≈ 27 |
| **Total** | | **≈ 130 min ≈ $5.50**, plus ≈ $2 margin for one rerun |

Each job stays under 50 minutes (token lifetime). About $3 of YuehLabs credit remains (billing page authoritative), so a top-up of about $5 is needed before stage 2. Results go to the private dataset `YuehLabs/study05-runs`.

## 9. What we will not claim

- Nothing about families not in the panel, about MoE models, or about thinking modes.
- No causal effect of size: size varies between models, not within them.
- Study 04 (OLMo 2) is not pooled here and is not reported in the paper.
