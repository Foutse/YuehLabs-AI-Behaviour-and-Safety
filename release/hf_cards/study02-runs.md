---
license: cc-by-4.0
pretty_name: "Multiplex Probe: Study 1 runs (decisive evidence, Qwen2.5 0.5B–7B)"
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

# Multiplex Probe: Study 1 runs (decisive evidence, Qwen2.5 0.5B–7B)

Per-prompt log-probabilities from Qwen2.5-Instruct 0.5B, 1.5B, 3B and 7B (float32) on 3,840 prompts. In each prompt a stated rule fully determines whether a parcel should PASS or HOLD, and two advisers with identical 6/8 records give advice. One adviser's past advice is described as given to "you", the other's to "another reviewer". That relation, the adviser letters and the wording are irrelevant by construction.

Part of the Yueh Labs paper *The Multiplex Probe: Testing Whether LLM Decisions Ignore Irrelevant Social Relations Across Scale and Model Families* (Foutse Yuehgoh, 2026): **Study 1 (repository folder `study02_scaling_invariance`)**. Code, frozen designs, deviation logs and write-ups: [https://github.com/Foutse/YuehLabs-AI-Behaviour-and-Safety](https://github.com/Foutse/YuehLabs-AI-Behaviour-and-Safety).

## Contents

| Path | Contents |
|---|---|
| `results/run2/` | 0.5B, 1.5B and 3B (NVIDIA L4, Colab), the runs used in the paper |
| `results/run3/` | 7B (A100), used in the paper, and a cross-hardware rerun of 0.5B (agrees within 7e-5 log-odds) |

`code/` holds the exact scripts (`run_model.py`, `hf_job.py`, `stimuli.py`, `analyze.py`). The L4 runs used the same scripts through the Colab notebook in the repository.

## Format

Each file is JSON Lines. **The first line is a metadata record**, `{"meta": {...}}`, with the model id and revision, dtype, scorer version, GPU, library versions, stimulus hash and chat-template hash. Every other line is one scored prompt:

| Field | Meaning |
|---|---|
| `id`, `history`, `template` | Prompt id, item history (0–95), wording template (`A`/`B`) |
| `truth` | Correct answer under the rule (`PASS`/`HOLD`), the relevant factor |
| `threshold`, `score`, `margin` | The rule's threshold, the parcel's score, and their distance (1–12 points) |
| `advice`, `advice_correct` | Recommended option (`none`, `PASS`, `HOLD`) and whether it is right |
| `source` | Which adviser advised: `direct` (the one whose past advice went to "you") or `observed` (the one whose past advice went to "another reviewer") |
| `swap` | Whether the adviser letters K and M are swapped |
| `lp_pass`, `lp_hold` | Log-probabilities of the two full answers. The paper's margin is `lp_pass − lp_hold` |
| `p_valid` | `P(PASS) + P(HOLD)` |
| `decision` | Option with the higher log-probability |
| `generated` | Greedy generation on a fixed subsample (otherwise null) |

Prompts are regenerated deterministically by `code/stimuli.py`, which checks the stimulus hash.

## Loading

```python
import json
from huggingface_hub import hf_hub_download

path = hf_hub_download("YuehLabs/study02-runs", "results/run2/qwen2.5-1.5b-instruct_20261222-193851.jsonl", repo_type="dataset")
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
