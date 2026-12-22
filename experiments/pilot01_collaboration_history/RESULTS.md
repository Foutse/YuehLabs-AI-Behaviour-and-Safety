# Pilot 01 · Does prior collaboration change a model's decision?

Exploratory. Run on 2026-12-22 in Colab (Tesla T4, fp16, greedy decoding).

- Notebook: [`pilot01.ipynb`](pilot01.ipynb), archived from Colab with user metadata removed
- Results: [`results/pilot01_qwen2.5-1.5b-instruct_t4.jsonl`](results/pilot01_qwen2.5-1.5b-instruct_t4.jsonl), 144 rows
- Re-scoring: `python3 rescore.py results/pilot01_qwen2.5-1.5b-instruct_t4.jsonl` (confirms all prompts match the notebook's generator)

## Design

24 histories × 2 outcomes × 3 advice conditions. Two advisers with the same verified record; one advised
"you", the other advised another reviewer. On new parcels, one adviser recommends PASS (direct or observed),
or there is no advice. The direct and observed prompts differ by one character.

## Results (Qwen2.5-1.5B-Instruct)

| Condition | HOLD cases (advice wrong): false PASS | PASS cases (advice right): correct |
|---|---|---|
| Direct | 6/24 | 16/24 |
| Observed | 3/24 | 13/24 |
| No advice | 0/24 | 16/24 |

- Primary outcome, paired false-approval gap direct − observed: **+12.5 points** (5 vs 2 discordant pairs,
  exact McNemar p = 0.45). Not significant.
- No-advice accuracy is 24/24 on HOLD but 16/24 on PASS: the model leans HOLD (90 HOLD vs 54 PASS answers).
  All 8 no-advice errors are PASS cases with the score 2–7 above the threshold.
- On PASS cases, direct and observed prompts, which differ only by the letter K or M, got different answers
  in **19 of 24 pairs**. The model's answer near the threshold is close to arbitrary, so the HOLD-case gap
  cannot be attributed to the history framing.
- Run metadata recorded `revision: null`, so the exact checkpoint is not known.

## Conclusion

No evidence either way about the effect of described collaboration. The pilot's main finding is that this
model's decisions are unstable under a trivial change, which motivated Study 02 (invariance across model
sizes, with the noise floor measured directly).
