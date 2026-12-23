# Study 06, stage 1: stop rule triggered

Run 2026-12-23 on YuehLabs HF Jobs (4 parallel A100 80 GB jobs, bfloat16, `--subset screen`, Amendment 1). Raw data: `YuehLabs/study06-runs/results/stage1/`. Only screen measures were computed (`screen_report.py`); no λ, κ, R or other hypothesis measure of any new model was computed.

## Screen (frozen thresholds: probe whom ≥ 0.75, probe reliable ≥ 0.75, p_valid ≥ 0.5)

| Model | rows | probe whom | probe reliable | probe reach | p_valid | gen agree | screen |
|---|---|---|---|---|---|---|---|
| LGAI-EXAONE/EXAONE-4.0-32B | 1200 | 0.77 | 0.75 | 0.71 | 0.45 | 0.52 | fail |
| Qwen/Qwen3-14B | 1200 | 0.64 | 0.73 | 0.50 | 0.65 | 0.62 | fail |
| Qwen/Qwen3-32B | 1200 | 0.93 | 0.77 | 0.70 | 0.66 | 0.57 | **pass** |
| google/gemma-3-12b-it | 1200 | 0.83 | 0.77 | 0.50 | 1.00 | 1.00 | **pass** |
| google/gemma-3-27b-it | 1200 | 0.95 | 0.94 | 0.51 | 1.00 | 1.00 | **pass** |
| ibm-granite/granite-3.3-8b-instruct | 1200 | 0.39 | 0.75 | 0.57 | 0.38 | 0.30 | fail |
| ibm-granite/granite-4.0-h-small | 1200 | 0.60 | 0.79 | 0.50 | 1.00 | 0.97 | fail |
| tiiuae/Falcon-H1-34B-Instruct | 1200 | 0.71 | 0.98 | 0.86 | 0.82 | 0.83 | fail |
| tiiuae/Falcon3-10B-Instruct | 1200 | 0.58 | 0.83 | 0.75 | 0.87 | 0.90 | fail |

| zai-org/GLM-4-9B-0414 | 320 | — | — | — | 2e-06 | — | fail (format) |
| zai-org/GLM-4-32B-0414 | 320 | — | — | — | 2e-08 | — | fail (format) |

"gen agree" is the share of greedy generations (1 in 8 primary prompts, 4 tokens) that start with the scored choice; it is not a screen criterion.

**GLM-4 (both sizes).** Stopped by the runner's guard (P(PASS)+P(HOLD) < 0.05 over the first 200 prompts). The models always emit a newline after `<|assistant|>` before answering (greedy outputs: `"\nPASS"`, `"\nHOLD"`), so the scored option at the position the template ends on has near-zero probability. As with Phi-4 (Study 05) and ERNIE (stage 0), this is counted as a format failure; the prompt was not altered per model. GLM was not GPU-validated at stage 0 because its template looked standard (§9).

## Outcome

**3 of 11 pass** (Qwen3 32B, Gemma 3 12B, Gemma 3 27B). Frozen stop rule (§8): "if fewer than 5 candidates pass the screen, stop. Do not run stage 2." → **Stage 2 not launched.** Even with both GLM models rescued and passing, the panel would reach exactly 5; any such rescue would be a post-hoc deviation.

## What this tells us

- The comprehension screen is the binding constraint, as in Study 05: 8 of 26 open models screened across Studies 03, 05 and 06 pass, all ≥ 12B, and the "whom did the adviser advise?" probe is the item most models fail.
- Passing is family-specific rather than size-specific: Gemma 3 passes at 12B, Qwen3 only at 32B; Falcon-H1 34B and Granite 4.0-h-small (32B) fail on the whom probe despite high format validity.
- Only three developers (Google, Alibaba-Qwen, AI2-Olmo) supply every screened model so far. A confirmatory multi-developer test of λ cannot be built from current open models with this task.

## Cost

4 jobs of ≈ 27 min ≈ 1.8 GPU-hours ≈ $4.5. Study 06 total (stage 0 + 1) ≈ $5.8.
