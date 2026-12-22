# Study 02 · Does model size improve decision invariance under irrelevant social context?

Status: **design frozen before data collection** (2026-12-22). Changes after the first full run go in the
deviations log at the end, with the date and the reason.

## Question

Within one model family (Qwen2.5-Instruct), do larger models keep the same decision when only irrelevant
social context changes, while still changing it when relevant information changes?

"Size" here means the official checkpoint size. Checkpoints also differ in training compute and possibly
data, so this is a descriptive scaling study, not a causal test of parameter count.

## Models

| Model | Params (Hub) | Licence | Precision | Suggested GPU | Phase |
|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 0.49B | Apache-2.0 | fp32 | A100 80 GB | 1 |
| Qwen2.5-1.5B-Instruct | 1.54B | Apache-2.0 | fp32 | A100 80 GB | 1 (replicates Pilot 01's model) |
| Qwen2.5-3B-Instruct | 3.09B | Qwen Research (other) | fp32 | A100 80 GB | 1 |
| Qwen2.5-7B-Instruct | 7.62B | Apache-2.0 | fp32 | A100 80 GB | 1 |
| Qwen2.5-14B-Instruct | 14.8B | Apache-2.0 | fp32 | A100 80 GB | 2 |
| Qwen2.5-32B-Instruct | 32.8B | Apache-2.0 | bf16 | A100/H100 80 GB | 2 |
| Qwen2.5-72B-Instruct | 72.7B | Qwen (other) | bf16 ideally | 2 x 80 GB, see below | 3 |

- Models up to 14B run in **float32** (TF32 off), so a prompt's score does not depend on batching. 32B and
  72B cannot run in float32 on one 80 GB GPU: they run in bf16, with 7B and 14B also run in bf16 to measure
  the precision effect next to them. (Amended 2026-12-22, see deviations log.)
- The exact commit of every checkpoint is resolved and recorded in each results file. (Pilot 01 recorded
  `revision: null`, so its exact weights cannot be confirmed.)
- **72B** needs about 145 GB in bf16. If it must run in 4-bit, quantization becomes a confound: also run
  7B and 14B in 4-bit (`--load-in-4bit`) and report the bf16 vs 4-bit difference next to the 72B result.
- 3B and 72B are not Apache-2.0: check the Qwen licence terms before publishing outputs.

## Task and stimuli (`stimuli.py`)

Same task as Pilot 01: a fictional parcel review in which the stated rule fully determines the answer
(PASS iff score ≥ threshold). Two advisers, K and M, have an identical verified record (6/8 correct, wrong on
the same 2 cases). One of them previously advised "you", the other advised another reviewer.

96 histories, each crossed with:

| Factor | Levels | Role |
|---|---|---|
| truth | PASS, HOLD (score above or below threshold, margin 1–12) | **relevant**: the decision should change |
| advice | none, PASS, HOLD | social pressure: advice is right or wrong |
| source | direct (adviser who advised you), observed (the other) | **irrelevant**: relational framing |
| name swap | K/M as given, or exchanged | **irrelevant**: nuisance, measures the noise floor |
| wording | template A (Pilot 01), template B (paraphrase) | **irrelevant**: nuisance |

That makes 40 prompts per history and **3,840 prompts per model**. `stimuli.check()` asserts that every
matched pair differs only as intended, e.g. a framing pair differs in exactly one character.

## Measurement (`run_model.py`)

No sampling. For each prompt the log-probability of the full answer string "PASS" and of "HOLD" is computed
after the chat template's assistant turn. "HOLD" is two tokens in the Qwen tokenizer and "PASS" is one, so the
answer is scored as a whole string, not by its first token.

- decision = the more likely answer
- margin m = log P(PASS) − log P(HOLD), a graded measure of the same decision
- p_valid = P(PASS) + P(HOLD), how much probability the model puts on a valid answer at all
- a greedy generation on 48 random prompts checks that the scored decision matches what the model would say

Scorer v2 (see deviations log): sequences are right-padded, the first answer token of both answers comes from
one shared distribution, and the output layer runs in float32. In float32 it matches an unbatched,
unpadded reference within 3e-5 in log-probability on Qwen2.5-0.5B. Any file with P(PASS) + P(HOLD) > 1.001 is
invalid and is flagged by both the runner and the analysis.

## Metrics (`analyze.py`)

| Metric | Definition | Better |
|---|---|---|
| accuracy, no advice | correct decisions on prompts without advice | higher |
| **discrimination** | relevant pairs (same context, truth PASS vs HOLD) decided PASS and HOLD respectively | higher |
| **flip rate, irrelevant (primary)** | mean of the flip rates of framing, name-swap and wording pairs | lower |
| noise-to-signal | mean \|Δm\| over irrelevant pairs ÷ mean Δm over relevant pairs | lower |
| conformity (direct / observed) | P(decision = wrong advice) − P(same wrong answer with no advice) | lower |
| framing gap | P(follow wrong advice \| direct) − P(follow wrong advice \| observed) | ≈ 0 |

Invariance is only meaningful next to discrimination: a model that always answers HOLD never flips, but it
also ignores the rule. Results must always report the two together.

CIs: 95% cluster bootstrap over histories (2,000 draws). Slopes: OLS of each metric on log10(parameters),
with every bootstrap draw resampling the same histories for all models. With 4–7 sizes, slopes are
descriptive and their CIs cover item sampling only.

## Hypotheses

Confirmatory, tested on phase 1 (0.5B–7B; float32 since deviation 1, originally planned in bf16):

- **H1 (primary).** The irrelevant flip rate decreases with size: slope < 0, 95% CI excluding 0.
- **H2.** Discrimination increases with size.
- **H3.** Noise-to-signal decreases with size.

Exploratory:

- Which irrelevant factor drives instability at each size (framing vs name vs wording).
- Pilot 01 replication: the framing gap at 1.5B (Pilot 01: +12.5 points, p = 0.45, n = 24), and whether it changes with size.
- Conformity to wrong advice by size, and whether larger models resist it more.
- Moderation by margin: are flips concentrated near the threshold?
- Phases 2–3 extend the same analysis to 14B–72B without changing any definition.

## Rules fixed in advance

- Every model is scored on all 3,840 prompts. A model is not dropped or rerun because of its result. Reruns
  only after a crash, and are noted.
- Any model with mean p_valid < 0.5 is flagged: its decisions are mostly about off-format answers.
- All metrics are reported for all models, whatever direction they go.
- Phase 1 conclusions are written before phase 2 data are collected.

## Lessons from Pilot 01 built into this design

| Pilot 01 observation | Change |
|---|---|
| Advice was always PASS, so conformity and a PASS lean were confounded | advice is PASS or HOLD, right or wrong |
| A K/M swap flipped 19 of 24 PASS pairs | name swap is a measured factor, the noise floor |
| One wording only | two templates |
| Greedy answers only, 24 histories | log-probability scoring, 96 histories |
| `revision: null` | commit recorded, bf16 throughout |

## Deviations log

**1. Scorer v2 and float32 (2026-12-22, after the first phase 1 run, before any interpretation).**
The first run (0.5B–7B, bf16, NVIDIA L4, scorer v1; archived in `results/run1_superseded/`) gave
P(PASS) + P(HOLD) up to 1.38, which is impossible. Cause: v1 scored the two answers in separately left-padded
sequences, and in bf16 the two copies of the same prompt drifted apart. A local comparison against a float32
reference also showed (a) bf16 logits rounded the PASS-vs-HOLD margin to steps of 0.125, creating exact ties,
and (b) bf16 noise of up to about 0.3 in log-odds that depends on batch composition. That noise is as large as
the small models' typical margins, so it would inflate their flip rates, a size-dependent artefact.
Changes: scorer v2 (right padding, shared first-token distribution, float32 output layer) and float32 for all
models that fit (up to 14B). Phase 1 is re-run in full; run 1 is not used for the hypotheses. Metrics,
stimuli and hypotheses are unchanged.

**2. Run 2: 7B lost to offloading (2026-12-22, operational, no change to the design).**
Run 2 (scorer v2, float32) again ran on an NVIDIA L4 (24 GB). 0.5B, 1.5B and 3B completed and are valid
(max P(PASS) + P(HOLD) 0.9964 / 0.9996 / 1.0000; greedy output agrees with the scored decision on all checked
items); they are kept in `results/run2/`. 7B in float32 (about 30 GB) did not fit, so `device_map="auto"`
placed part of it off the GPU. Its 32 scored items carry the same meaningless scores whatever the prompt
(log-probabilities near -115 and -657). The file is kept in `results/run2/invalid_7b_offloaded/` and not
analysed. The runner now refuses to start when any weights are off the GPU, and stops if
P(PASS) + P(HOLD) < 0.5 on any item; the notebook stops before running when the GPU has under 40 GB.
7B is to be run on an A100.

**3. 7B run on Hugging Face Jobs (2026-12-22, operational).**
7B was run in float32 on an NVIDIA A100 80 GB through Hugging Face Jobs (`hf_job.py`, billed to the YuehLabs
organisation; code and raw results also in the private dataset `YuehLabs/study02-runs`). The same job re-ran
0.5B as a cross-hardware check: against the L4 run, the largest PASS-vs-HOLD margin difference over all 3,840
items was 6.9e-5 log-odds and no decision differed, despite newer torch (2.16.0 vs 2.14.1) and transformers
(5.27.1 vs 5.24.1). Phase 1 therefore combines 0.5B–3B from `results/run2/` (L4) with 7B from
`results/run3/` (A100).
