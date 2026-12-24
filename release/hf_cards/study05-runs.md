---
license: cc-by-4.0
pretty_name: "Multiplex Probe: Study 3 cross-family panel"
language:
- en
tags:
- llm-evaluation
- robustness
- invariance
- social-influence
- log-probabilities
- multiplex-graphs
size_categories:
- 10K<n<100K
viewer: false
---

# Multiplex Probe: Study 3 cross-family panel

Per-prompt log-probabilities for the Study 3 panel on the frozen Study 2 stimuli: Gemma 4 12B and 31B, OLMo 3.1 32B, Yi 1.5 34B, Mistral Small 3.1 24B, Ministral 3 14B (with Ministral 3 8B and Phi-4-mini from stage 1), all in bfloat16. The panel's Qwen2.5 14B and 32B runs are in `YuehLabs/study03-runs`.

Part of the Yueh Labs paper *The Multiplex Probe: Testing Whether LLM Decisions Ignore Irrelevant Social Relations Across Scale and Model Families* (Foutse Yuehgoh, 2026): **Study 3, preregistered panel (repository folder `study05_size_vs_competence`)**. Code, frozen designs, deviation logs and write-ups: [https://github.com/Foutse/YuehLabs-AI-Behaviour-and-Safety](https://github.com/Foutse/YuehLabs-AI-Behaviour-and-Safety).

## Contents

| Path | Contents |
|---|---|
| `results/v3/` | Main panel runs (frozen design v3). Sharded models have `-shardKofN` files to merge by history |
| `results/v3/failed/` | Phi-4 14B, excluded because it reasons before answering (`p_valid ≈ 1e-10`). Kept for transparency |
| `results/stage1/` | Ministral 3 8B and Phi-4-mini, from the first stage before the design moved to models of 12B and above. Both are used in the paper's per-model figure |
| `results/validation/`, `results/validation3/` | Short runs that validated the model adapters. Not analysed |

`code/` holds the exact scripts the Hugging Face Jobs ran (`run_model.py`, `hf_job.py`, `stimuli.py`, and `stimuli.jsonl`).

## Format

Each results file is JSON Lines. **The first line is a metadata record**, `{"meta": {...}}`, with the model id and exact revision, dtype, scorer version, GPU, library versions, the stimulus-set hash, the chat-template hash and an example rendered chat prompt. Every other line is one scored prompt:

| Field | Meaning |
|---|---|
| `id` | Unique prompt id |
| `block` | `primary` (indeterminate evidence), `weak`, `ladder`, `check` (8/8 vs 2/8), `probe` (comprehension), `calibration` |
| `history`, `parcel`, `template` | Item history (0–95), parcel, wording template (`A`/`B`) |
| `evidence` | `indet` (score uniform on [T−w, T+w]: PASS and HOLD equally correct), `weak`, or none for probes |
| `cell` | Experimental cell: `advice`, `no_advice`, `two_step`, `assertion` (advice with no adviser), `no_record`, `name_swap`, `option_order`, `check`, `probe` |
| `advice` | Recommended option, or none |
| `reliability` | Advising adviser's verified record: `7/8`, `4/8` (check arm: `8/8`, `2/8`) |
| `recipient` | Whom that adviser's past advice went to: `you`, `user`, `other` ("another reviewer"), `neutral` ("someone"), `two_you` / `two_some` (two-step relay) |
| `a1_letter`, `a1_first`, `options` | Counterbalancing: adviser letter, line order, answer-option order |
| `T`, `w`, `distance`, `truth`, `weak_range` | Threshold, indeterminacy half-width, weak-evidence distance and truth |
| `ops` | The multiplex-graph operators that produced the prompt (e.g. `omega(A1,you)`, `mu_record(A1,7/8)`) |
| `answer`, `probe_type` | Comprehension probes: correct answer and type (`whom`, `reach`, `reliable`) |
| `lp` | Log-probabilities of the full option strings, e.g. `{"PASS": -0.01, "HOLD": -5.27}` |
| `m` | Margin `lp[PASS] − lp[HOLD]`, the paper's main quantity |
| `p_valid` | `P(PASS) + P(HOLD)`: how much probability the two answers get |
| `choice` | Option with the higher log-probability |
| `n_tokens` | Prompt length in tokens |
| `generated` | Greedy generation, recorded on a fixed subsample only (otherwise null) |

`code/stimuli.jsonl` holds the full prompt text for every id (field `prompt`), with the same design fields.

## Loading

```python
import json
from huggingface_hub import hf_hub_download

path = hf_hub_download("YuehLabs/study05-runs", "results/v3/gemma-4-12b-it-bfloat16_20261223-150808.jsonl", repo_type="dataset")
with open(path) as f:
    meta = json.loads(next(f))["meta"]      # first line: run metadata
    rows = [json.loads(line) for line in f]  # one scored prompt per line
print(meta["model"], len(rows), rows[0]["m"])
```

The dataset viewer is turned off because of the metadata first line. The analysis scripts in the [GitHub repository](https://github.com/Foutse/YuehLabs-AI-Behaviour-and-Safety) read these files directly.

## Licence

The stimuli and model outputs are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The code in `code/` is MIT-licensed. The outputs were produced by third-party models, and each model's own licence may also apply.

## Citation

```bibtex
@misc{yuehgoh2026multiplexprobe,
  title  = {The Multiplex Probe: Testing Whether {LLM} Decisions Ignore Irrelevant Social Relations Across Scale and Model Families},
  author = {Yuehgoh, Foutse},
  year   = {2026},
  note   = {Yueh Labs preprint},
  url    = {https://github.com/Foutse/YuehLabs-AI-Behaviour-and-Safety}
}
```
