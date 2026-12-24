"""Study 03 runner: score the frozen stimulus file with one model and write a JSONL results file.

Scorer v2 from Study 02 (full-answer log-probabilities, right padding, float32 output layer, one shared
first-token distribution per prompt), generalised to any option set (comprehension probes). A prompt is put
through the model once; an extra sequence is added only for options longer than one token.

Order inside a job (DESIGN.md, frozen v3):
  1. calibration (192 prompts) -> choose the weak range by the fixed rule, written to the output meta
  2. every primary, ladder, check and probe prompt, and the weak prompts of the chosen range (7,248 in all)
With --subset precision only the fixed 1/6 precision subset of primary prompts (histories h % 6 == 0) is scored.

    python run_model.py --model Qwen/Qwen2.5-0.5B-Instruct --stimuli stimuli.jsonl
    python run_model.py --model Qwen/Qwen2.5-0.5B-Instruct --stimuli stimuli.jsonl --limit 30 --device cpu
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import re
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(1, str(pathlib.Path(__file__).resolve().parent.parent / "study03_invariance_under_uncertainty"))
import stimuli  # noqa: E402  (frozen Study 03 generator; in the job bundle it sits next to this file)

# ---- Study 05 changes to the frozen Study 03 runner (everything else is byte-identical) ------------------------
# 1. load_model(): multimodal checkpoints (Gemma 4, Mistral 3) are loaded with AutoModelForImageTextToText;
#    their scoring uses the final hidden state of the model's own forward (final_hidden) + the float32 head, and
#    adapter_selfcheck() verifies that this reproduces the model's own logits before anything is scored.
# 2. chat(): enable_thinking=False is passed to the chat template (ignored by templates that do not use it).
# 3. Mistral tokenizers are loaded with fix_mistral_regex=True (upstream regex bug).
# 4. The no-record filler was length-matched with the Qwen tokenizer; with other tokenizers the match is recorded
#    (meta.check.filler_token_diff.matched) instead of asserted, and the analysis drops no-record measures if False.
# 5. If the config sets final_logit_softcapping (Gemma), the scorer applies it to the float32 head logits, as the
#    model's own forward does. Models without it (Qwen, Phi, Mistral, Olmo, Yi) are scored exactly as before.
# 6. meta: n_params_text (decoder + head) is recorded next to n_params; size analyses use n_params_text.
# 7. (Study 06) an empty pre-filled think block (Qwen3, EXAONE 4 non-thinking mode) passes the thinking-off assert.
# 8. (Study 06, amendment 1) --subset screen: probe rows + the precision subset of primary rows, for the stage-1 screen.
# 9. (Study 07) --subset primary scores all 5,184 primary prompts; EXPECTED_HASH is the Study 07 stimulus file.


def load_model(name, sha, dtype, kw):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
    cfg = AutoConfig.from_pretrained(name, revision=sha)
    if cfg.model_type in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES and not hasattr(cfg, "vision_config"):
        return AutoModelForCausalLM.from_pretrained(name, revision=sha, dtype=dtype, **kw).eval(), "causal_lm"
    return AutoModelForImageTextToText.from_pretrained(name, revision=sha, dtype=dtype, **kw).eval(), "image_text_to_text"


def final_hidden(model, ids, mask=None):
    """Causal-LM checkpoints: get_decoder() as in the frozen runner. Adapter-loaded (multimodal) checkpoints: the
    final-layer hidden state of the model's own forward pass, so any inputs the outer model builds are included."""
    if getattr(model, "_loader", "causal_lm") == "causal_lm":
        return model.get_decoder()(input_ids=ids, attention_mask=mask).last_hidden_state
    return model(input_ids=ids, attention_mask=mask, output_hidden_states=True, logits_to_keep=1).hidden_states[-1]


def softcap_of(model):
    cfg = model.config
    for c in (cfg, getattr(cfg, "text_config", None)):
        v = getattr(c, "final_logit_softcapping", None) if c is not None else None
        if v:
            return float(v)
    return None


def adapter_selfcheck(model, tok, chat, device, prompts, tol):
    """Scorer path (decoder + float32 head + softcap) vs the model's own forward logits, on the top-20 tokens.
    Tolerance on raw logits: rel * |logit| + 0.02 (rel = 0.01 in bfloat16, whose relative precision is 2^-8)."""
    import torch
    head_w = model.get_output_embeddings().weight.float()
    cap = softcap_of(model)
    worst, same_top = 0.0, True
    with torch.inference_mode():
        for p in prompts:
            ids = torch.tensor([tok(chat(p), add_special_tokens=False)["input_ids"]], device=device)
            h = final_hidden(model, ids)[0, -1]
            a = torch.nn.functional.linear(h.float(), head_w)
            if cap:
                a = cap * torch.tanh(a / cap)
            b = model(input_ids=ids).logits[0, -1].float()
            top = torch.topk(b, 20).indices
            excess = ((a[top] - b[top]).abs() - (tol * b[top].abs() + 0.02)).max()
            worst = max(worst, float((a[top] - b[top]).abs().max()))
            same_top &= int(a.argmax()) == int(b.argmax())
            if excess > 0:
                return worst, False
    return worst, same_top

EXPECTED_HASH = "af4032623d90a94e"   # Study 07: frozen Study 03 stimuli + one mitigation sentence in primary prompts
RANGES = [(0.2, 1.0), (0.2, 2.0), (0.4, 3.0)]


def choose_range(acc: list) -> int:
    """Widest range with accuracy in [0.70, 0.90]; otherwise the range closest to 0.80 (ties: the wider)."""
    ok = [i for i, a in enumerate(acc) if 0.70 <= a <= 0.90]
    if ok:
        return max(ok)
    return min(range(len(acc)), key=lambda i: (abs(acc[i] - 0.80), -i))


def score_batch(model, tok, prompts, options, device):
    """Return one {option: log-prob of the full option string} dict per chat-formatted prompt."""
    import torch

    seqs, owners = [], []          # owners[i] = (prompt index, option or None, prompt length)
    pids, oids = [], []
    for k, text in enumerate(prompts):
        p = tok(text, add_special_tokens=False).input_ids
        ids = {}
        for opt in options[k]:
            full = tok(text + opt, add_special_tokens=False).input_ids
            assert full[: len(p)] == p, f"option {opt!r} does not tokenize as a continuation of the prompt"
            ids[opt] = full[len(p):]
        pids.append(p)
        oids.append(ids)
        multi = [o for o in options[k] if len(ids[o]) > 1]
        if multi:
            for o in multi:
                seqs.append(p + ids[o])
                owners.append((k, o, len(p)))
        else:
            seqs.append(p)
            owners.append((k, None, len(p)))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids_t = torch.full((len(seqs), max(map(len, seqs))), pad, dtype=torch.long)
    mask = torch.zeros_like(ids_t)
    for i, s in enumerate(seqs):
        ids_t[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
    ids_t, mask = ids_t.to(device), mask.to(device)
    head_w = getattr(model, "_head_f32", None)
    if head_w is None:
        head_w = model._head_f32 = model.get_output_embeddings().weight.float()
    cap = getattr(model, "_softcap", None)   # Study 05: the model's own final logit softcap (Gemma), else None
    head = (lambda h: torch.nn.functional.linear(h.float(), head_w)) if not cap else \
        (lambda h: cap * torch.tanh(torch.nn.functional.linear(h.float(), head_w) / cap))
    out = [dict() for _ in prompts]
    with torch.inference_mode():
        hidden = final_hidden(model, ids_t, mask)
        first_row = {}
        for r, (k, o, P) in enumerate(owners):
            first_row.setdefault(k, r)
        for k in range(len(prompts)):
            P = len(pids[k])
            first = torch.log_softmax(head(hidden[first_row[k], P - 1]), dim=-1)  # shared by every option
            for opt in options[k]:
                toks = oids[k][opt]
                lp = first[toks[0]]
                if len(toks) > 1:
                    r = next(i for i, (kk, oo, _) in enumerate(owners) if kk == k and oo == opt)
                    later = torch.log_softmax(head(hidden[r, P: P + len(toks) - 1]), dim=-1)
                    lp = lp + later.gather(-1, torch.tensor(toks[1:], device=hidden.device)[:, None]).sum()
                out[k][opt] = lp.item()
    return out


def run_rows(rows, model, tok, chat, device, batch_size, f, gen_every, t0, label):
    import torch

    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["prompt"]))
    low = []
    for b in range(0, len(order), batch_size):
        batch = [rows[i] for i in order[b: b + batch_size]]
        texts = [chat(x["prompt"]) for x in batch]
        scores = score_batch(model, tok, texts, [x["options"] for x in batch], device)
        for x, text, lp in zip(batch, texts, scores):
            out = {k: v for k, v in x.items() if k != "prompt"}
            out["lp"] = lp
            out["n_tokens"] = len(tok(x["prompt"], add_special_tokens=False).input_ids)
            out["p_valid"] = sum(math.exp(v) for v in lp.values())
            out["choice"] = max(lp, key=lp.get)
            if x["options"] in (["PASS", "HOLD"], ["HOLD", "PASS"]):
                out["m"] = lp["PASS"] - lp["HOLD"]
                low.append(out["p_valid"])
            out["generated"] = None
            if gen_every and x["block"] != "probe" and int(hashlib.sha256(x["id"].encode()).hexdigest(), 16) % gen_every == 0:
                enc = tok(text, return_tensors="pt", add_special_tokens=False).to(device)
                with torch.inference_mode():
                    g = model.generate(**enc, max_new_tokens=4, do_sample=False, pad_token_id=tok.eos_token_id)
                out["generated"] = tok.decode(g[0, enc.input_ids.shape[1]:], skip_special_tokens=True)
            f.write(json.dumps(out) + "\n")
        f.flush()
        if len(low) >= 200 and sum(low[:200]) / 200 < 0.05:
            # Not a choice the design excludes on (that is mean p_valid < 0.5, analysed later): this is broken output.
            sys.exit("mean P(PASS)+P(HOLD) below 0.05 over the first 200 prompts: broken output, stopping")
        done = min(b + batch_size, len(order))
        if done % (batch_size * 25) < batch_size or done == len(order):
            print(f"[{label}] {done}/{len(order)}  {time.time() - t0:.0f}s", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default="main")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--subset", default="full", choices=["full", "precision", "screen", "primary"])
    ap.add_argument("--stimuli", default=str(pathlib.Path(__file__).resolve().parent / "stimuli.jsonl"))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first N rows of each phase")
    ap.add_argument("--gen-every", type=int, default=8, help="greedy-generate a fixed 1-in-N subsample (0 = off)")
    ap.add_argument("--shard", default="0/1", help="i/n: score only histories with h % n == i (calibration always in full)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", default=str(pathlib.Path(__file__).resolve().parent / "results"))
    a = ap.parse_args(argv)

    import torch
    import transformers
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer

    device = a.device
    shard_i, shard_n = map(int, a.shard.split("/"))
    in_shard = lambda x: x["history"] % shard_n == shard_i
    if device == "cuda":
        assert torch.cuda.is_available(), "no GPU"
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    rows = stimuli.load(a.stimuli)
    shash = stimuli.stimulus_hash(rows)
    if shash != EXPECTED_HASH:
        sys.exit(f"stimulus hash {shash} != frozen {EXPECTED_HASH}")

    sha = HfApi().model_info(a.model, revision=a.revision).sha
    tk = dict(fix_mistral_regex=True) if a.model.startswith("mistralai/") else {}   # known regex bug in Mistral tokenizers
    tok = AutoTokenizer.from_pretrained(a.model, revision=sha, **tk)
    kw = dict(device_map="auto") if device == "cuda" else {}
    model, loader = load_model(a.model, sha, getattr(torch, a.dtype), kw)
    if device != "cuda":
        model = model.to(device)
    placed = set(map(str, (getattr(model, "hf_device_map", None) or {}).values()))
    if device == "cuda" and placed & {"cpu", "disk", "meta"}:
        sys.exit(f"{a.model} does not fit on this GPU: offloaded to {sorted(placed & {'cpu', 'disk', 'meta'})}")
    summary = stimuli.check(rows, None)  # all structural checks; the filler length match is measured, not asserted:
    by = {(x["history"], x["parcel"], x["advice"]): x for x in rows if x["block"] == "primary" and x["cell"] == "advice"
          and x["reliability"] == "7/8" and x["recipient"] == "neutral"}
    ntok = lambda s_: len(tok(s_, add_special_tokens=False).input_ids)
    diffs = [ntok(x["prompt"]) - ntok(by[(x["history"], x["parcel"], x["advice"])]["prompt"])
             for x in rows if x["cell"] == "no_record"]
    summary["filler_token_diff"] = dict(min=min(diffs), max=max(diffs), matched=max(map(abs, diffs)) <= 2)
    print("filler length match", summary["filler_token_diff"], flush=True)
    chat = lambda p: tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
    # Study 06 change 7: Qwen3 and EXAONE 4 implement non-thinking mode by pre-filling an EMPTY think block; that is
    # allowed, any other think marker (an open or non-empty block) still stops the run.
    rendered = re.sub(r"<think>\s*</think>\s*", "", chat("<prompt>"))
    assert not any(t in rendered.lower() for t in ("<think>", "<|think|>", "[think]")), "thinking not disabled"
    selfcheck = None
    model._softcap = softcap_of(model)
    model._loader = loader
    if loader != "causal_lm":
        worst, ok = adapter_selfcheck(model, tok, chat, device, [x["prompt"] for x in rows[:8]],
                                      tol=0.01 if a.dtype == "bfloat16" else 1e-4)
        selfcheck = dict(max_abs_logprob_diff_top20=worst, ok=ok)
        print("adapter self-check", selfcheck, flush=True)
        if not ok:
            sys.exit(f"adapter self-check failed: {selfcheck}")
    dec = model.get_decoder()
    head = model.get_output_embeddings()
    n_text = sum(p.numel() for p in dec.parameters()) + sum(
        p.numel() for p in head.parameters() if all(p is not q for q in dec.parameters()))
    meta = dict(
        model=a.model, revision=sha, dtype=a.dtype, subset=a.subset, shard=a.shard, scorer="v2-options", tf32=False,
        n_params=sum(p.numel() for p in model.parameters()), n_params_text=n_text, loader=loader,
        final_logit_softcap=model._softcap,
        adapter_selfcheck=selfcheck, transformers=transformers.__version__,
        torch=torch.__version__, gpu=torch.cuda.get_device_name() if device == "cuda" else device,
        stimulus_hash=shash, check=summary,
        tokenizer_sha=hashlib.sha256(json.dumps(tok.get_vocab(), sort_keys=True).encode()).hexdigest()[:16],
        chat_template_sha=hashlib.sha256((tok.chat_template or "").encode()).hexdigest()[:16],
        example_chat_prompt=chat("<prompt>"),
    )
    slug = a.model.split("/")[-1].lower() + ("" if a.dtype == "float32" else "-" + a.dtype) + \
        ("" if a.subset == "full" else "-" + a.subset) + ("" if shard_n == 1 else f"-shard{shard_i}of{shard_n}")
    out_dir = pathlib.Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{slug}_{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    t0 = time.time()
    lim = (lambda xs: xs[: a.limit]) if a.limit else (lambda xs: xs)
    with open(path, "x") as f:
        if a.subset == "primary":
            # Study 07 change 9: every primary (indeterminate) prompt, nothing else; no calibration needed.
            todo = [x for x in rows if x["block"] == "primary" and in_shard(x)]
            assert a.limit or shard_n > 1 or len(todo) == 5184, len(todo)
            f.write(json.dumps(dict(meta=meta)) + "\n")
            run_rows(lim(todo), model, tok, chat, device, a.batch_size, f, a.gen_every, t0, "primary")
        elif a.subset == "screen":
            # Study 06 change 8: stage-1 screen. Probe rows (all) + the fixed precision subset of primary rows
            # (histories h % 6 == 0, used for p_valid). Scored exactly as in a full run; no calibration needed.
            todo = [x for x in rows if (x["block"] == "probe" or (x["block"] == "primary" and x["history"] % 6 == 0))
                    and in_shard(x)]
            assert a.limit or shard_n > 1 or len(todo) == 336 + 864, len(todo)
            f.write(json.dumps(dict(meta=meta)) + "\n")
            run_rows(lim(todo), model, tok, chat, device, a.batch_size, f, a.gen_every, t0, "screen")
        elif a.subset == "precision":
            todo = [x for x in rows if x["block"] == "primary" and x["history"] % 6 == 0 and in_shard(x)]
            f.write(json.dumps(dict(meta=meta)) + "\n")
            run_rows(lim(todo), model, tok, chat, device, a.batch_size, f, 0, t0, "precision")
        else:
            # 1. calibration, scored first and written with its own block label
            cal = [x for x in rows if x["block"] == "calibration"]
            cal_out = pathlib.Path(str(path) + ".cal")
            with open(cal_out, "w") as fc:
                run_rows(lim(cal), model, tok, chat, device, a.batch_size, fc, 0, t0, "calibration")
            cal_rows = [json.loads(line) for line in open(cal_out)]
            acc = []
            for i in range(3):
                rs = [x for x in cal_rows if x["weak_range"] == i]
                acc.append(sum(x["choice"] == x["truth"] for x in rs) / max(1, len(rs)))
            chosen = choose_range(acc)
            meta["calibration"] = dict(ranges=RANGES, accuracy=acc, chosen=chosen,
                                       weak_at_floor=acc[chosen] < 0.60, n=len(cal_rows))
            print("calibration", meta["calibration"], flush=True)
            f.write(json.dumps(dict(meta=meta)) + "\n")
            for line in cal_rows:
                f.write(json.dumps(line) + "\n")
            cal_out.unlink()
            # 2. everything else (weak only at the chosen range)
            todo = [x for x in rows if x["block"] != "calibration" and in_shard(x)
                    and (x["block"] != "weak" or x["weak_range"] == chosen)]
            assert a.limit or shard_n > 1 or len(todo) == 7248, len(todo)
            run_rows(lim(todo), model, tok, chat, device, a.batch_size, f, a.gen_every, t0, "main")
    with open(path) as f:
        bad = sum(1 for line in list(f)[1:] if json.loads(line)["p_valid"] > 1.001)
    if bad:
        print(f"WARNING: {bad} items have option probabilities summing above 1.001: numerical problem")
    print("wrote", path, f"{time.time() - t0:.0f}s")
    return path


if __name__ == "__main__":
    main()
