# YuehLabs · AI Behaviour and Safety

Exploring the foundations of intelligence through behavioural invariance, adaptability and social dynamics,
with the goal of understanding, anticipating and mitigating maladaptive behaviours in autonomous AI systems.

## Paper

*The Multiplex Probe: Testing Whether LLM Decisions Ignore Irrelevant Social Relations Across Scale and Model Families* (Foutse Yuehgoh, Yueh Labs, preprint). The LaTeX source is in [`paper/`](paper/) (`main.tex`). `python paper/make_arxiv.py` builds the arXiv source package.

## Studies

Each study folder holds its frozen design (`DESIGN.md`, committed before any model was scored), code and write-up. Raw per-prompt outputs, and the exact code each job ran, are in the public Hugging Face datasets listed in the table.

| Folder | Paper | Question | Data |
|---|---|---|---|
| [pilot01](experiments/pilot01_collaboration_history/RESULTS.md) | — | Does a described history of prior collaboration change a decision? (exploratory, inconclusive) | — |
| [study02](experiments/study02_scaling_invariance/RESULTS.md) | Study 1 | When the evidence decides, do larger models ignore an irrelevant relation? | [study02-runs](https://huggingface.co/datasets/YuehLabs/study02-runs) |
| [study03](experiments/study03_invariance_under_uncertainty/RESULTS.md) | Study 2 | When the evidence runs out, does scale reduce the irrelevant effect? | [study03-runs](https://huggingface.co/datasets/YuehLabs/study03-runs) |
| [study04](experiments/study04_second_family/RESULTS.md) | — | Second family (OLMo) size sweep: abandoned, models too weak on the task | [study04-runs](https://huggingface.co/datasets/YuehLabs/study04-runs) |
| [study05](experiments/study05_size_vs_competence/RESULTS.md) | Study 3 | Cross-family panel: size vs competence, coupling | [study05-runs](https://huggingface.co/datasets/YuehLabs/study05-runs) |
| [study06](experiments/study06_coupling_gain/RESULTS_explore.md) | Study 3 | Coupling gain λ on fresh models (stopped at screen; 3 exploratory runs) | [study06-runs](https://huggingface.co/datasets/YuehLabs/study06-runs) |
| [study07](experiments/study07_mitigation/RESULTS.md) | Study 4 | Does an instruction to ignore the relation remove its effects? | [study07-runs](https://huggingface.co/datasets/YuehLabs/study07-runs) |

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
`experiments/study02_scaling_invariance/hf_job.py` runs inside the job, reads the code from the dataset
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

## Licence

Code: [MIT](LICENSE). Stimuli, model outputs, designs, write-ups and paper text: [CC BY 4.0](LICENSE-DATA.md). The Yueh Labs logos are excluded from both licences.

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

