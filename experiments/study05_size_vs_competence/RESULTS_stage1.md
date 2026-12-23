# Study 05, stage 1: stop rule triggered

Run 2026-12-23 on YuehLabs HF Jobs (A100 80 GB, bfloat16). Raw data: `YuehLabs/study05-runs/results/stage1/`. Only the screen measures were inspected; no hypothesis measure was computed.

| Model | probe whom | probe reliable | p_valid | ladder acc. | E | weak acc. (no advice) | screen |
|---|---|---|---|---|---|---|---|
| Ministral 3 8B (BF16) | 0.44 | 0.96 | 0.93 | 0.56 | 0.23 | 0.57 | fail |
| Phi-4-mini 3.8B | 0.51 | 0.71 | 0.97 | 0.59 | 0.18 | 0.57 | fail |
| *Qwen2.5 7B (Study 03, reference)* | 0.63 | 0.56 | 1.00 | 0.75 | 1.33 | 0.74 | fail |
| *Qwen2.5 14B (Study 03, reference)* | 0.80 | 0.94 | 1.00 | 0.74 | 2.47 | 0.85 | pass |

**Frozen rule (DESIGN.md §5):** "If neither passes the screen, the small-but-strong half of the design is missing: stop and report, do not run stage 2." → **Stage 2 not launched.**

## What this tells us

- Maths-benchmark strength does not transfer to our task: Ministral 3 8B (MATH maj@1 0.876) and Phi-4-mini (GSM8K 88.6) are near chance on the evidence ladder and fail the comprehension probes, as did Qwen2.5 7B. In every family tested so far, only checkpoints of about 14B and up pass.
- So, among models that understand the task, small-but-strong models do not exist in today's open families, and size and competence cannot be decoupled from below. A panel of screened models would span roughly 12–35B (about 0.45 decades), too narrow to estimate a size slope (H1).
- What remains testable among ≥ 12B models does not need a size range: H4 (cross-layer coupling κ > 0, a per-model multiplex test), H2/H3 (competence varies across developers at similar size), and S2 (margin predicts flips). Running that would be a redesign (v3), to be frozen before any further scoring.

## Cost so far

Three validation jobs (≈ 15 min) and stage 1 (≈ 30 min): ≈ 45 GPU-minutes ≈ $1.90.
