"""Entry point for a Hugging Face Job (GPU): run models, upload each results file as soon as it is done.

The job mounts the code read-only from the private dataset repo (code/ folder) and uploads results to
results/<RUN>/ in the same repo with the job's HF_TOKEN. Usage inside the job:

    python /code/hf_job.py --run run3 --models Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-7B-Instruct
"""
import argparse
import pathlib
import subprocess
import sys

from huggingface_hub import HfApi

REPO = "YuehLabs/study02-runs"
HERE = pathlib.Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--dtype", default="float32")
    a = ap.parse_args()
    api, out = HfApi(), pathlib.Path("/tmp/results")
    out.mkdir(exist_ok=True)
    for m in a.models:
        before = set(out.glob("*.jsonl"))
        r = subprocess.run([sys.executable, str(HERE / "run_model.py"), "--model", m, "--dtype", a.dtype,
                            "--batch-size", str(a.batch_size), "--out-dir", str(out)])
        for p in sorted(set(out.glob("*.jsonl")) - before):
            # A failed run is uploaded too (under failed/), so it can be inspected; it is never analysed.
            dest = f"results/{a.run}/{'' if r.returncode == 0 else 'failed/'}{p.name}"
            api.upload_file(path_or_fileobj=str(p), path_in_repo=dest, repo_id=REPO, repo_type="dataset",
                            commit_message=f"{a.run}: {m} (exit {r.returncode})")
            print("uploaded", dest, flush=True)
        if r.returncode != 0:
            sys.exit(f"{m} failed with exit code {r.returncode}; later models not run")
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
