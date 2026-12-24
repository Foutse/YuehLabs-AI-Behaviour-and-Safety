---
license: cc-by-4.0
pretty_name: "Multiplex Probe: abandoned OLMo 2 size sweep (not used in the paper)"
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

# Multiplex Probe: abandoned OLMo 2 size sweep (not used in the paper)

Runs of the Study 2 protocol on OLMo-2-Instruct 1B, 7B, 13B and 32B, meant as a second-family size sweep. The sweep was abandoned: the checkpoints were too weak on the task (comprehension and evidence use) for their results to be informative. The runs are published for completeness, so that the full record of the work is available. Do not read them as evidence about irrelevant-relation effects.

Part of the Yueh Labs paper *The Multiplex Probe: Testing Whether LLM Decisions Ignore Irrelevant Social Relations Across Scale and Model Families* (Foutse Yuehgoh, 2026): **not used in the paper; reported only in its compute statement (repository folder `study04_second_family`)**. Code, frozen designs, deviation logs and write-ups: [https://github.com/Foutse/YuehLabs-AI-Behaviour-and-Safety](https://github.com/Foutse/YuehLabs-AI-Behaviour-and-Safety).

## Contents

| Path | Contents |
|---|---|
| `results/jobA1/`, `results/jobA2/`, `results/jobB/` | 1B, 7B, 13B, 32B in bfloat16 |
| `results/jobC/`, `results/jobD/` | 1B and 7B (two shards) in float32, for the precision comparison |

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

path = hf_hub_download("YuehLabs/study04-runs", "results/jobB/olmo-2-0325-32b-instruct-bfloat16_20261223-123357.jsonl", repo_type="dataset")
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
