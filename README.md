# YuehLabs · AI Behaviour and Safety

Exploring the foundations of intelligence through behavioural invariance, adaptability and social dynamics,
with the goal of understanding, anticipating and mitigating maladaptive behaviours in autonomous AI systems.

## Studies

| Study | Question | Status |
|---|---|---|
| [Pilot 01](experiments/pilot01_collaboration_history/RESULTS.md) | Does a described history of prior collaboration change a model's decision? | Done (exploratory, inconclusive) |
| [Study 02](experiments/study02_scaling_invariance/DESIGN.md) | Does increasing model size improve decision invariance under irrelevant social context? | Design frozen, phase 1 ready to run |

## Layout

```
experiments/
  pilot01_collaboration_history/   notebook, results, re-scoring script, RESULTS.md
  study02_scaling_invariance/
    DESIGN.md        pre-registered design, metrics and hypotheses
    stimuli.py       builds and checks the 3,840 matched prompts (standard library only)
    run_model.py     scores every prompt with one model on a GPU, writes results/*.jsonl
    analyze.py       metrics, cluster-bootstrap CIs and size trends (standard library only)
    run_study02.ipynb  Colab runner
    results/         one JSONL file per model run
tests/               checks that need no GPU
```

## Running

Without a GPU (any Python 3.8+):

```
python3 experiments/study02_scaling_invariance/stimuli.py     # build and check stimuli
python3 -m unittest discover -s tests -v                      # design and metric checks on mock models
```

Models run on a GPU, normally in Colab: open `experiments/study02_scaling_invariance/run_study02.ipynb`,
choose an L4 or A100 runtime, add a GitHub token as the Colab secret `GH_TOKEN` (the repo is private), and
run all. Or on any CUDA machine:

```
pip install -r requirements.txt
python experiments/study02_scaling_invariance/run_model.py --model Qwen/Qwen2.5-0.5B-Instruct --limit 40   # smoke test
python experiments/study02_scaling_invariance/run_model.py --model Qwen/Qwen2.5-0.5B-Instruct
python experiments/study02_scaling_invariance/analyze.py experiments/study02_scaling_invariance/results/*.jsonl
```

Smoke-test files (`--limit`) are incomplete: keep them out of `results/` or delete them before analysis.
