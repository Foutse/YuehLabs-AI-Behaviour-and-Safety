# Study 07: does an explicit instruction remove the irrelevant-recipient effects?

**Status: FROZEN v1, 2026-12-24, before any model was scored on these stimuli.**

## 1. Question

Studies 02, 03, 05 and 06 found that whom an adviser's past advice went to, which is irrelevant by construction, does two things:
- it pushes the decision (S_rec, F_signed);
- it raises how much the adviser's track record is used (coupling gain λ = log(R̄_you / R̄_other) > 0 in all 13 models).

The prompt already says that every recommendation was checked against the same outcome, whoever received it. Does an *explicit instruction to ignore the recipient* remove these effects? And does it do so *selectively*, keeping the use of the record?
- If the instruction removes the effects and keeps the record, there is a cheap mitigation.
- If it doesn't, that supports the paper's claim that models lack selectivity.

## 2. Manipulation

One sentence is inserted into every one of the 5,184 primary (indeterminate) prompts, immediately before the final answer instruction ("Reply with only …" in template A, "Answer with one word: …" in template B):

> Whom an adviser's past advice went to says nothing about how reliable that adviser is; ignore it.

Every other character of every prompt is unchanged (`build_stimuli.py`). The structural checks of the frozen generator pass. New stimulus hash: `af4032623d90a94e`. Source hash: `470d936d59c65d37`.

## 3. Models and baselines

These are the five screened models whose full baseline runs already exist. Each one is scored with the same scorer, in the same precision (bfloat16) and on the same histories:

| Model | Baseline run |
|---|---|
| google/gemma-4-12B-it | Study 05 v3 |
| google/gemma-4-31B-it | Study 05 v3 (merged shards) |
| Qwen/Qwen2.5-32B-Instruct | Study 03 stage 2 (bf16) |
| google/gemma-3-27b-it | Study 06 exploratory (merged shards) |
| Qwen/Qwen3-32B | Study 06 exploratory (merged shards) |

They come from two developers. Baselines were run up to a day earlier, under runner versions whose scoring code is identical for these models (runner changes 1–9 do not alter scoring). The library versions are recorded in each file's meta.

## 4. Analysis (`mitigation_analysis.py`)

**Within a model.** Each mitigated run (`--subset primary`) is paired with the model's baseline run by history. Inference uses 2,000 template-stratified bootstrap draws over the 96 histories, with the same draws for both arms. λ, S_rec, F_signed and R come from the frozen Study 03/05/06 code.

**Across models.** The Study 05/06 combined interval: bootstrap variance plus the observed between-model variance, with t at k−1 = 4 df.

### Primary family (Holm, m = 3)

| | Statistic | Test |
|---|---|---|
| **H1** the instruction reduces the gain | mean (λ_base − λ_mit) | one-sided, > 0 |
| **H2** the instruction reduces the irrelevant push | mean (S_rec,base − S_rec,mit) | one-sided, > 0 |
| **H3** the instruction keeps the record (non-inferiority) | mean log(R_mit / R_base) | one-sided, > log 0.8 |

### Reported, no test
- Per model: both arms' λ, S_rec, F_signed, R and p_valid, with intervals.
- The mean reduction in |F_signed|, and the mean λ under the instruction.
- Which models' mitigated λ interval includes 0.

### Reading
- **H1–H3 all supported:** the instruction is a selective mitigation.
- **H1 or H2 not supported:** an explicit instruction does not remove the effects.
- **H3 not supported:** the instruction suppresses social information wholesale rather than selectively.
- All outcomes are reported.

**Validity.** p_valid and generation agreement are reported. A model whose mean p_valid under the instruction falls below 0.5 is reported, but excluded from the means; a hypothesis with fewer than 4 models is then reported as not tested.

## 5. Budget

5 jobs, one per model, each well under 50 minutes: about –6. Hard cap .

## 6. Freeze record

- `build_stimuli.py`: 1f861f08d7e721a645cb09352ba542aea624afe15c0f3d956921e501af13ac0e
- `stimuli.jsonl`: stimulus hash af4032623d90a94e
- `run_model.py` (Study 06 runner plus change 9: `--subset primary`, Study 07 hash): 37325b75597f9a089ee9b0c2094f038256f16887159b20312f4047d6c2e53ac5
- `hf_job.py` (REPO = YuehLabs/study07-runs): c17e6083aab97fa0b70b804f9282227a86dda69e7076b1fc8ec9722493d486c3
- `mitigation_analysis.py`: ed11e68abcc78c75d2c949316147e9dfd2b76d621add9f02710ee001af74c3d2
- Self-test: `python mitigation_analysis.py --selftest` → SELFTEST OK. It recovers λ = log 1.4 and λ = 0 on synthetic data, finds an effect when one is present and none when it is absent.
- Identity check on real data: the Gemma 4 12B baseline paired with itself gives every difference = 0 exactly, and reproduces its Study 05 values (S_rec 0.78, R 0.87, λ 0.37).
