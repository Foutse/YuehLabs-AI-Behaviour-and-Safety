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

    # One sequence per (prompt, answer), RIGHT-padded: every prompt starts at position 0 and, with causal
    # attention, its computation cannot depend on padding or on the answer that follows it.
    # The first answer token of every option is scored from ONE distribution per prompt, so
    # P(PASS) + P(HOLD) <= 1 holds by construction. (v1 left-padded each sequence separately; in bf16 the
    # two copies of a prompt drifted apart and P(PASS) + P(HOLD) reached 1.38. See DESIGN.md, deviations.)
    seqs, plens = [], []
    for text in prompts:
        p, opts = option_ids(tok, text)
        for opt in OPTIONS:
            seqs.append(p + opts[opt])
            plens.append(len(p))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids = torch.full((len(seqs), max(map(len, seqs))), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
    ids, mask = ids.to(device), mask.to(device)
    # The output layer runs in float32: bf16 logits come in steps of 0.125 or more at typical magnitudes,
    # which rounds the PASS-vs-HOLD margin to a coarse grid and creates exact ties.
    head_w = getattr(model, "_head_f32", None)
    if head_w is None:
        head_w = model._head_f32 = model.get_output_embeddings().weight.float()
    head = lambda h: torch.nn.functional.linear(h.float(), head_w)
    out = []
    with torch.inference_mode():
        hidden = model.get_decoder()(input_ids=ids, attention_mask=mask).last_hidden_state
        for k in range(len(prompts)):
            r0, P = k * len(OPTIONS), plens[k * len(OPTIONS)]
            first = torch.log_softmax(head(hidden[r0, P - 1]), dim=-1)  # shared first-token distribution
            lps = []
            for j in range(len(OPTIONS)):
                r = r0 + j
                n = len(seqs[r]) - P
                lp = first[ids[r, P]]
                if n > 1:  # later answer tokens, from that answer's own sequence
                    later = torch.log_softmax(head(hidden[r, P: P + n - 1]), dim=-1)
                    lp = lp + later.gather(-1, ids[r, P + 1: P + n, None]).sum()
                lps.append(lp.item())
            out.append(tuple(lps))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default="main", help="branch, tag or commit; the resolved commit is recorded")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"],
                    help="float32 (default) makes each score independent of batching; see DESIGN.md")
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
    torch.backends.cuda.matmul.allow_tf32 = False  # true float32 matmuls, not TF32
    torch.backends.cudnn.allow_tf32 = False
    dtype = getattr(torch, a.dtype)
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        sys.exit("This GPU has no bfloat16 (e.g. T4). Use an L4/A100, or pass --dtype float16 and note it.")

    sha = HfApi().model_info(a.model, revision=a.revision).sha
    tok = AutoTokenizer.from_pretrained(a.model, revision=sha)
    kw = dict(revision=sha, dtype=dtype, device_map="auto")
    if a.load_in_4bit:
        kw["quantization_config"] = transformers.BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(a.model, **kw).eval()
    placed = set(map(str, (getattr(model, "hf_device_map", None) or {}).values()))
    if placed & {"cpu", "disk", "meta"}:
        # Run 2: 7B in float32 on a 24 GB L4 was partly offloaded and every prompt got the same garbage score.
        sys.exit(f"{a.model} does not fit on this GPU ({torch.cuda.get_device_name()}): parts were placed on "
                 f"{sorted(placed & {'cpu', 'disk', 'meta'})}. Choose a GPU with more memory (A100 80 GB).")

    rows = stimuli.build()
    stimuli.check(rows)
    shash = stimuli.stimulus_hash(rows)
    if a.limit:
        rows = rows[: a.limit]
    chat = lambda p: tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
    meta = dict(
        model=a.model, revision=sha, dtype=a.dtype, scorer="v2", tf32=False, load_in_4bit=a.load_in_4bit,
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
                if out["p_valid"] < 0.5:
                    # Valid runs never go below 0.92; near zero means the model output is broken, not a choice.
                    sys.exit(f"{x['id']}: P(PASS) + P(HOLD) = {out['p_valid']:.3g}. Broken output, stopping. "
                             f"Delete {path} before re-running.")
                f.write(json.dumps(out) + "\n")
            f.flush()
            done = min(b + a.batch_size, len(order))
            if done % (a.batch_size * 25) < a.batch_size or done == len(order):
                print(f"{done}/{len(order)}  {time.time() - t0:.0f}s", flush=True)
    with open(path) as f:
        bad = sum(1 for line in list(f)[1:] if json.loads(line)["p_valid"] > 1.001)
    if bad:
        print(f"WARNING: {bad} items have P(PASS) + P(HOLD) > 1.001: numerical problem, do not analyse this file")
    print("wrote", path)
    return path


if __name__ == "__main__":
    main()
