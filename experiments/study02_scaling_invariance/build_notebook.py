"""Build run_study02.ipynb: a self-contained Colab notebook that embeds stimuli.py, run_model.py and analyze.py.

Run after changing any of those files:  python3 experiments/study02_scaling_invariance/build_notebook.py
tests/test_study02.py fails if the notebook is out of date.
"""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
EMBED = ("stimuli.py", "run_model.py", "analyze.py")


def md(s):
    return dict(cell_type="markdown", metadata={}, source=s)


def code(s):
    return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s)


def build():
    cells = [
        md("# YuehLabs · Study 02\n"
           "**Does model size improve decision invariance under irrelevant social context?**\n\n"
           "1. **Runtime → Change runtime type → GPU A100.** Models run in float32; 7B needs about 35 GB, "
           "so an L4 or T4 can only run 0.5B–3B.\n"
           "   Use the same GPU type for every model you want to compare.\n"
           "2. **Runtime → Run all.** Allow Google Drive access when asked: results are saved to "
           "`MyDrive/YuehLabs/study02_results_v2` as they are written.\n"
           "3. If Colab disconnects, run all again: finished models are skipped.\n\n"
           "Design, metrics and hypotheses: `DESIGN.md` in the repo."),
        code("MODELS = [\n"
             "    \"Qwen/Qwen2.5-0.5B-Instruct\",\n"
             "    \"Qwen/Qwen2.5-1.5B-Instruct\",\n"
             "    \"Qwen/Qwen2.5-3B-Instruct\",\n"
             "    \"Qwen/Qwen2.5-7B-Instruct\",\n"
             "]\n"
             "BATCH_SIZE = 16         # for an 80 GB A100; lower to 8 or 4 if you get an out-of-memory error\n"
             "SAVE_TO_DRIVE = True    # False: results stay on the Colab machine until downloaded"),
    ]
    for name in EMBED:
        cells.append(code(f"%%writefile {name}\n" + (HERE / name).read_text()))
    cells += [
        code("import glob, os, torch\n"
             "assert torch.cuda.is_available(), 'No GPU: Runtime -> Change runtime type -> GPU'\n"
             "GPU = torch.cuda.get_device_name()\n"
             "DTYPE = 'float32'   # see DESIGN.md: bf16 scores depended on batching\n"
             "GB = torch.cuda.get_device_properties(0).total_memory / 2**30\n"
             "if GB < 40 and any('7B' in m for m in MODELS):\n"
             "    raise SystemExit(f'STOP: this runtime has a {GPU} ({GB:.0f} GB). 7B in float32 needs about 35 GB. '\n"
             "                     'Runtime -> Change runtime type -> A100 GPU, then run again.')\n"
             "if SAVE_TO_DRIVE:\n"
             "    from google.colab import drive\n"
             "    drive.mount('/content/drive')\n"
             "    OUT = '/content/drive/MyDrive/YuehLabs/study02_results_v2'\n"
             "else:\n"
             "    OUT = '/content/study02_results_v2'\n"
             "os.makedirs(OUT, exist_ok=True)\n"
             "print(f'GPU: {GPU} ({GB:.0f} GB)  dtype: {DTYPE}  results: {OUT}')"),
        code("# Check the stimuli, then a 40-prompt smoke test on the smallest model (kept apart from real results)\n"
             "!python stimuli.py | head -1\n"
             "!python run_model.py --model {MODELS[0]} --dtype {DTYPE} --limit 40 --generate-check 8 --out-dir /content/smoke"),
        code("# Full runs: 3,840 prompts per model. A model with a complete results file in OUT is skipped.\n"
             "def done(model):\n"
             "    slug = model.split('/')[-1].lower()\n"
             "    for p in glob.glob(f'{OUT}/{slug}_*.jsonl'):\n"
             "        with open(p) as f:\n"
             "            if sum(1 for _ in f) == 3841:\n"
             "                return p\n"
             "\n"
             "for m in MODELS:\n"
             "    if done(m):\n"
             "        print('already done:', done(m))\n"
             "        continue\n"
             "    !python run_model.py --model {m} --dtype {DTYPE} --batch-size {BATCH_SIZE} --out-dir {OUT}"),
        code("files = [done(m) for m in MODELS if done(m)]\n"
             "print(len(files), 'complete result files')\n"
             "ARGS = ' '.join(files)\n"
             "!python analyze.py {ARGS} --out {OUT}/summary.md"),
        code("# Download everything as one zip\n"
             "!cd {OUT}/.. && zip -q -r /content/study02_results_v2.zip study02_results_v2\n"
             "from google.colab import files as colab_files\n"
             "colab_files.download('/content/study02_results_v2.zip')"),
    ]
    return dict(nbformat=4, nbformat_minor=0, cells=cells,
                metadata=dict(colab=dict(provenance=[], gpuType="A100"), accelerator="GPU",
                              kernelspec=dict(name="python3", display_name="Python 3"),
                              language_info=dict(name="python")))


def render():
    return json.dumps(build(), indent=1) + "\n"


if __name__ == "__main__":
    (HERE / "run_study02.ipynb").write_text(render())
    print("wrote", HERE / "run_study02.ipynb")
