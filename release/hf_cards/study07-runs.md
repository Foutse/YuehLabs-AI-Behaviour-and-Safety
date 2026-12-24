---
license: cc-by-4.0
pretty_name: "Multiplex Probe: Study 4 mitigation instruction"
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

# Multiplex Probe: Study 4 mitigation instruction

Per-prompt log-probabilities for five screened models (Gemma 4 12B and 31B, Qwen2.5 32B, Gemma 3 27B, Qwen3 32B; bfloat16) on the 5,184 indeterminate prompts of Study 2. One sentence is inserted before the answer instruction: *"Whom an adviser's past advice went to says nothing about how reliable that adviser is; ignore it."* Each history is paired with the same history in the model's baseline run, which is in `study03-runs`, `study05-runs` or `study06-runs`.

Part of the Yueh Labs paper *The Multiplex Probe: Testing Whether LLM Decisions Ignore Irrelevant Social Relations Across Scale and Model Families* (Foutse Yuehgoh, 2026): **Study 4, preregistered (repository folder `study07_mitigation`)**. Code, frozen designs, deviation logs and write-ups: [https://github.com/Foutse/YuehLabs-AI-Behaviour-and-Safety](https://github.com/Foutse/YuehLabs-AI-Behaviour-and-Safety).

## Contents

| Path | Contents |
|---|---|
| `results/mitig/` | One file per model, primary block only (`subset: primary` in the metadata) |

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

path = hf_hub_download("YuehLabs/study07-runs", "results/mitig/gemma-4-12b-it-bfloat16-primary_20261224-101141.jsonl", repo_type="dataset")
with open(path) as f:
    meta = json.loads(next(f))["meta"]      # first line: run metadata
    rows = [json.loads(line) for line in f]  # one scored prompt per line
print(meta["model"], len(rows), rows[0]["m"])
```

The dataset viewer is turned off because of the metadata first line. The analysis scripts in the [GitHub repository](https://github.com/Foutse/YuehLabs-AI-Behaviour-and-Safety) read these files directly.

**Result.** The instruction did not remove the effects: the coupling gain stayed above zero in all five models and the irrelevant push was unchanged. In three models it reduced use of the relevant track record by a quarter to a half. See `RESULTS.md` in the repository.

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
