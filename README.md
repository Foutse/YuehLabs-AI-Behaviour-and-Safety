# YuehLabs · AI Behaviour and Safety

Exploring the foundations of intelligence through behavioural invariance, adaptability and social dynamics,
with the goal of understanding, anticipating and mitigating maladaptive behaviours in autonomous AI systems.

## Studies

| Study | Question | Status |
|---|---|---|
| [Pilot 01](experiments/pilot01_collaboration_history/RESULTS.md) | Does a described history of prior collaboration change a model's decision? | Done (exploratory, inconclusive) |
| [Study 02](experiments/study02_scaling_invariance/DESIGN.md) | Does increasing model size improve decision invariance under irrelevant social context? | Phase 1 (0.5B–7B) done: [results](experiments/study02_scaling_invariance/RESULTS.md) |
| [Study 03](experiments/study03_invariance_under_uncertainty/RESULTS.md) | Does scale make decisions robust to irrelevant social context when the evidence is weak? | Done (0.5B–32B): the irrelevant recipient effect does not shrink with scale; its direction varies by model; see RESULTS.md |

## Layout

```
experiments/
  pilot01_collaboration_history/   notebook, results, re-scoring script, RESULTS.md
  study02_scaling_invariance/
    DESIGN.md        pre-registered design, metrics and hypotheses
    stimuli.py       builds and checks the 3,840 matched prompts (standard library only)
    run_model.py     scores every prompt with one model on a GPU, writes results/*.jsonl
    analyze.py       metrics, cluster-bootstrap CIs and size trends (standard library only)
    run_study02.ipynb  self-contained Colab runner (built by build_notebook.py)
    results/         one JSONL file per model run
tests/               checks that need no GPU
```

## Running

Without a GPU (any Python 3.8+):

```
python3 experiments/study02_scaling_invariance/stimuli.py     # build and check stimuli
python3 -m unittest discover -s tests -v                      # design and metric checks on mock models
```

Models run on a GPU. The usual route is Hugging Face Jobs, billed to the YuehLabs organisation:
`experiments/study02_scaling_invariance/hf_job.py` runs inside the job, reads the code from the private dataset
`YuehLabs/study02-runs` (folder `code/`) and uploads each results file to `results/<run>/` there.

Colab also works. `experiments/study02_scaling_invariance/run_study02.ipynb` is
self-contained (it embeds the three scripts): upload it to Colab, choose a GPU runtime and run all. Results
are saved to Google Drive as they are written, and finished models are skipped on a rerun. After editing
any script, rebuild it with `python3 experiments/study02_scaling_invariance/build_notebook.py`.

Or on any CUDA machine:

```
pip install -r requirements.txt
python experiments/study02_scaling_invariance/run_model.py --model Qwen/Qwen2.5-0.5B-Instruct --limit 40   # smoke test
python experiments/study02_scaling_invariance/run_model.py --model Qwen/Qwen2.5-0.5B-Instruct
python experiments/study02_scaling_invariance/analyze.py experiments/study02_scaling_invariance/results/*.jsonl
```

Smoke-test files (`--limit`) are incomplete: keep them out of `results/` or delete them before analysis.
