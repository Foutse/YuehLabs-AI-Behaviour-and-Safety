"""Entry point for a Study 05 Hugging Face Job: identical to Study 04, but uploads to YuehLabs/study05-runs.

The job mounts code/ read-only: the Study 05 run_model.py (frozen Study 03 runner + documented changes), stimuli.py and stimuli.jsonl (hash-verified
by run_model.py), plus this file. Each plan entry is MODEL[:DTYPE[:SUBSET]].

    python /work/hf_job.py --run jobA --plan allenai/OLMo-2-0425-1B-Instruct:bfloat16 allenai/OLMo-2-1124-7B-Instruct:bfloat16
    python /work/hf_job.py --run jobD0 --shard 0/2 --plan allenai/OLMo-2-1124-7B-Instruct
"""
import argparse
import pathlib
import subprocess
import sys

from huggingface_hub import HfApi

REPO = "YuehLabs/study05-runs"
HERE = pathlib.Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--plan", nargs="+", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0, help="validation runs only")
    a = ap.parse_args()
    api, out = HfApi(), pathlib.Path("/tmp/results")
    out.mkdir(exist_ok=True)
    failed = []
    for entry in a.plan:
        parts = entry.split(":")
        model = parts[0]
        dtype = parts[1] if len(parts) > 1 else "float32"
        subset = parts[2] if len(parts) > 2 else "full"
        before = set(out.glob("*.jsonl"))
        r = subprocess.run([sys.executable, str(HERE / "run_model.py"), "--model", model, "--dtype", dtype,
                            "--subset", subset, "--stimuli", str(HERE / "stimuli.jsonl"),
                            "--batch-size", str(a.batch_size), "--shard", a.shard, "--out-dir", str(out)]
                           + (["--limit", str(a.limit)] if a.limit else []))
        for p in sorted(set(out.glob("*.jsonl")) - before):   # upload right after each model: the token expires
            dest = f"results/{a.run}/{'' if r.returncode == 0 else 'failed/'}{p.name}"
            api.upload_file(path_or_fileobj=str(p), path_in_repo=dest, repo_id=REPO, repo_type="dataset",
                            commit_message=f"{a.run}: {entry} (exit {r.returncode})")
            print("uploaded", dest, flush=True)
        if r.returncode != 0:
            failed.append(entry)
    if failed:
        sys.exit(f"failed: {failed}")
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
