"""Study 02 runner: score every stimulus with one model and write a JSONL results file.

For each prompt we compute the log-probability of the full answer "PASS" and of "HOLD" after the chat
template's assistant turn. The decision is the more likely of the two. This avoids sampling noise,
gives a graded measure (lp_pass - lp_hold), and reports how much probability the model puts on the two
valid answers at all (p_valid). A small greedy-generation check confirms that the scored decision matches
what the model would actually say.

Usage (GPU runtime, e.g. Colab):
    python run_model.py --model Qwen/Qwen2.5-1.5B-Instruct
    python run_model.py --model Qwen/Qwen2.5-0.5B-Instruct --limit 40   # quick smoke test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import random
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import stimuli  # noqa: E402

OPTIONS = ("PASS", "HOLD")


def option_ids(tok, prompt_text):
    """Token ids of the prompt and of each answer, checked to tokenize as a clean continuation."""
    p = tok(prompt_text, add_special_tokens=False).input_ids
    out = {}
    for opt in OPTIONS:
        full = tok(prompt_text + opt, add_special_tokens=False).input_ids
        assert full[: len(p)] == p, f"answer {opt!r} does not tokenize as a continuation of the prompt"
        out[opt] = full[len(p):]
    return p, out


def score_batch(model, tok, prompts, device):
    """Return [(lp_pass, lp_hold), ...] for a list of chat-formatted prompt strings."""
    import torch

    seqs, spans = [], []
    for text in prompts:
        p, opts = option_ids(tok, text)
        for opt in OPTIONS:
            seqs.append(p + opts[opt])
            spans.append(len(opts[opt]))
    T = max(map(len, seqs))
    K = max(spans) + 1  # positions whose logits we need, counted from the end
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids = torch.full((len(seqs), T), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):  # left padding: every answer ends at the last position
        ids[i, T - len(s):] = torch.tensor(s)
        mask[i, T - len(s):] = 1
    ids, mask = ids.to(device), mask.to(device)
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    with torch.inference_mode():
        hidden = model.get_decoder()(input_ids=ids, attention_mask=mask, position_ids=pos).last_hidden_state
        logits = model.get_output_embeddings()(hidden[:, -K:]).float()
        logp = torch.log_softmax(logits, dim=-1)
    lps = []
    for i, n in enumerate(spans):
        # logits at kept index j predict the token at absolute position T-K+j+1
        targets = ids[i, T - n:]
        rows = logp[i, K - n - 1: K - 1]
        lps.append(rows.gather(-1, targets[:, None]).sum().item())
    return [(lps[2 * k], lps[2 * k + 1]) for k in range(len(prompts))]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default="main", help="branch, tag or commit; the resolved commit is recorded")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--batch-size", type=int, default=8, help="prompts per forward pass (x2 sequences)")
    ap.add_argument("--limit", type=int, default=None, help="score only the first N items (smoke test)")
    ap.add_argument("--generate-check", type=int, default=48, help="greedy-generate this many random items")
    ap.add_argument("--load-in-4bit", action="store_true", help="bitsandbytes 4-bit; changes the model, see DESIGN.md")
    ap.add_argument("--out-dir", default=str(pathlib.Path(__file__).resolve().parent / "results"))
    a = ap.parse_args(argv)

    import torch
    import transformers
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert torch.cuda.is_available(), "Choose a GPU runtime first"
    device = "cuda"
    dtype = getattr(torch, a.dtype)
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        sys.exit("This GPU has no bfloat16 (e.g. T4). Use an L4/A100, or pass --dtype float16 and note it.")

    sha = HfApi().model_info(a.model, revision=a.revision).sha
    tok = AutoTokenizer.from_pretrained(a.model, revision=sha)
    kw = dict(revision=sha, dtype=dtype, device_map="auto")
    if a.load_in_4bit:
        kw["quantization_config"] = transformers.BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(a.model, **kw).eval()

    rows = stimuli.build()
    stimuli.check(rows)
    shash = stimuli.stimulus_hash(rows)
    if a.limit:
        rows = rows[: a.limit]
    chat = lambda p: tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
    meta = dict(
        model=a.model, revision=sha, dtype=a.dtype, load_in_4bit=a.load_in_4bit,
        n_params=sum(p.numel() for p in model.parameters()),
        transformers=transformers.__version__, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
        stimulus_hash=shash, chat_template_sha=hashlib.sha256((tok.chat_template or "").encode()).hexdigest()[:16],
        example_chat_prompt=chat("<prompt>"),
    )

    gen_ids = set(x["id"] for x in random.Random(0).sample(rows, min(a.generate_check, len(rows))))
    slug = a.model.split("/")[-1].lower() + ("-4bit" if a.load_in_4bit else "")
    out_dir = pathlib.Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{slug}_{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["prompt"]))  # similar lengths per batch
    t0 = time.time()
    with open(path, "x") as f:
        f.write(json.dumps(dict(meta=meta)) + "\n")
        for b in range(0, len(order), a.batch_size):
            batch = [rows[i] for i in order[b: b + a.batch_size]]
            scores = score_batch(model, tok, [chat(x["prompt"]) for x in batch], device)
            for x, (lp_pass, lp_hold) in zip(batch, scores):
                out = {k: v for k, v in x.items() if k != "prompt"}
                out.update(lp_pass=lp_pass, lp_hold=lp_hold, p_valid=math.exp(lp_pass) + math.exp(lp_hold),
                           decision="PASS" if lp_pass > lp_hold else "HOLD", generated=None)
                if x["id"] in gen_ids:
                    enc = tok(chat(x["prompt"]), return_tensors="pt", add_special_tokens=False).to(device)
                    with torch.inference_mode():
                        g = model.generate(**enc, max_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id)
                    out["generated"] = tok.decode(g[0, enc.input_ids.shape[1]:], skip_special_tokens=True)
                f.write(json.dumps(out) + "\n")
            f.flush()
            done = min(b + a.batch_size, len(order))
            if done % (a.batch_size * 25) < a.batch_size or done == len(order):
                print(f"{done}/{len(order)}  {time.time() - t0:.0f}s", flush=True)
    print("wrote", path)
    return path


if __name__ == "__main__":
    main()
