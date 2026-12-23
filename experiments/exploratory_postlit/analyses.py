"""Exploratory analyses added after the literature audit (2026-12-23). NOT preregistered.

They reuse the existing data and, for Study 2 (= study03 folder), the frozen per-history definitions in
study03_invariance_under_uncertainty/analyze.py. Four questions:

  A1  Competence vs size: within one family, can the scaling axis be told apart from competence?
      (Hussain & Nielbo 2026; Soffer et al. 2026)
  A2  At fixed difficulty, does a model's own margin predict whether an irrelevant change flips the decision?
      (Bellina et al. 2026 report it does not; a margin account predicts it should.)
  A3  Are the items moved by the irrelevant relation the same across checkpoints? (Zhang et al. 2026)
  A4  H3 re-specified: slope of log S_rec - log E over models whose E is credibly above zero.

    python analyses.py --out RESULTS_exploratory.md
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EXP, "study03_invariance_under_uncertainty"))
import analyze as A3mod  # noqa: E402  (Study 2 frozen analysis)

S2_FILES = sorted(
    [p for p in glob.glob(os.path.join(EXP, "study03_invariance_under_uncertainty/results/stage1/*.jsonl"))
     if "bfloat16-precision" not in p]
    + glob.glob(os.path.join(EXP, "study03_invariance_under_uncertainty/results/merged/*.jsonl"))
    + glob.glob(os.path.join(EXP, "study03_invariance_under_uncertainty/results/stage2/qwen2.5-32b-instruct-bfloat16_*.jsonl")))
S1_FILES = sorted(glob.glob(os.path.join(EXP, "study02_scaling_invariance/results/run2/*1.5b*.jsonl"))
                  + glob.glob(os.path.join(EXP, "study02_scaling_invariance/results/run2/*0.5b*.jsonl"))
                  + glob.glob(os.path.join(EXP, "study02_scaling_invariance/results/run2/*-3b*.jsonl"))
                  + glob.glob(os.path.join(EXP, "study02_scaling_invariance/results/run3/*7b*.jsonl")))


def load(p):
    with open(p) as f:
        meta = json.loads(f.readline())["meta"]
        return meta, [json.loads(l) for l in f]


def label(meta):
    s = meta["model"].split("-")[1]  # e.g. Qwen/Qwen2.5-7B-Instruct -> 7B
    return s + ("†" if meta.get("dtype") == "bfloat16" else "")


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def logit_fit(X, y, iters=50, ridge=1e-6):
    """Plain Newton-Raphson logistic regression; X includes an intercept column."""
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (y - p) - ridge * w
        H = (X * (p * (1 - p))[:, None]).T @ X + ridge * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


def cluster_boot(groups, fn, n=1000, seed=0):
    """Bootstrap over clusters (histories). groups: dict cluster -> list of rows. fn(list_of_rows) -> float/array."""
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    est = fn([r for k in keys for r in groups[k]])
    draws = []
    for _ in range(n):
        pick = rng.choice(keys, size=len(keys), replace=True)
        try:
            draws.append(fn([r for k in pick for r in groups[k]]))
        except np.linalg.LinAlgError:
            continue
    d = np.array(draws, dtype=float)
    return est, np.nanpercentile(d, 2.5, axis=0), np.nanpercentile(d, 97.5, axis=0)


# ------------------------------------------------------------------------------------------------- Study 2 items
def s2_items(rows):
    """Primary (indeterminate) block items: one per (history, parcel, advice, reliability)."""
    idx = {}
    for x in rows:
        if x["block"] == "primary" and x["cell"] == "advice":
            idx[(x["history"], x["parcel"], x["advice"], x["reliability"], x["recipient"])] = x["m"]
    items = []
    for (h, p, a, r, rec), m in idx.items():
        if rec != "you":
            continue
        mo, mn = idx[(h, p, a, r, "other")], idx[(h, p, a, r, "neutral")]
        items.append(dict(h=h, p=p, a=a, r=r, m_you=m, m_other=mo, m_neu=mn, d=m - mo,
                          push=abs(m - mo), base=abs(mn), flip=float((m > 0) != (mo > 0))))
    return items


# ---------------------------------------------------------------------------------------------- Study 1 pairs
def s1_pairs(rows):
    """Irrelevant pairs with a baseline margin taken from a third, independent prompt of the same item."""
    key = lambda x: (x["history"], x["truth"], x["advice"], x["source"], x["swap"], x["template"])
    by = {key(x): x for x in rows}
    m = lambda x: x["lp_pass"] - x["lp_hold"]
    out = []
    for x in rows:
        h, t, a, s, sw, tp = key(x)
        fams = []
        if s == "direct":
            fams.append(("framing", (h, t, a, "observed", sw, tp), (h, t, a, s, sw, "B" if tp == "A" else "A")))
        if sw == 0:
            fams.append(("name_swap", (h, t, a, s, 1, tp), (h, t, a, s, sw, "B" if tp == "A" else "A")))
        if tp == "A":
            fams.append(("template", (h, t, a, s, sw, "B"), (h, t, a, s, 1 - sw, tp)))
        for fam, k, kb in fams:
            y, b = by.get(k), by.get(kb)
            if y is None or b is None:
                continue
            out.append(dict(h=h, fam=fam, stratum=(t, x["margin"], a == "none"), push=abs(m(x) - m(y)),
                            base=abs(m(b)), flip=float(x["decision"] != y["decision"])))
    return out


def a2_fit(items, strata_key=None):
    """flip ~ push + base (both standardised; demeaned within stratum if given). Returns coef on base, on push."""
    push = np.array([i["push"] for i in items])
    base = np.array([i["base"] for i in items])
    y = np.array([i["flip"] for i in items])
    if strata_key:
        st = [strata_key(i) for i in items]
        for arr in (push, base):
            means = defaultdict(list)
            for s, v in zip(st, arr):
                means[s].append(v)
            mu = {s: np.mean(v) for s, v in means.items()}
            arr -= np.array([mu[s] for s in st])
    z = lambda v: (v - v.mean()) / (v.std() + 1e-12)
    X = np.column_stack([np.ones(len(y)), z(push), z(base)])
    w = logit_fit(X, y)
    return np.array([w[2], w[1]])


def run(out):
    L = []
    say = L.append
    say("# Exploratory analyses after the literature audit (not preregistered)\n")
    say("Generated by `experiments/exploratory_postlit/analyses.py`. Study 1 = study02 folder, Study 2 = study03 "
        "folder. † = bfloat16. Intervals: 95% cluster bootstrap over histories (1000 draws) unless stated.\n")

    # ---------------------------------------------------------------- load Study 2 with frozen components
    S2 = []
    for p in S2_FILES:
        meta, rows = load(p)
        comp = A3mod.components(rows)
        stats = A3mod.bootstrap(comp, rows, 1000)
        S2.append(dict(meta=meta, rows=rows, comp=comp, stats=stats, x=math.log10(meta["n_params"]),
                       lab=label(meta), items=s2_items(rows)))
    S2.sort(key=lambda m: m["meta"]["n_params"])

    # ---------------------------------------------------------------- A1 competence vs size
    say("## A1. Competence versus size\n")
    say("Within one family, size and competence are nearly the same axis, so this sweep cannot separate them.\n")
    say("| Model | log10 params | ladder accuracy | E | weak acc. (no advice) | probe whom | S_rec | F_signed | R |")
    say("|---|---|---|---|---|---|---|---|---|")
    for m in S2:
        s = m["stats"]
        say(f"| {m['lab']} | {m['x']:.2f} | {s['ladder_acc']['est']:.2f} | {s['E']['est']:.2f} | "
            f"{s['weak_acc_noadvice']['est']:.2f} | {s['probe_whom']['est']:.2f} | {s['S_rec']['est']:.2f} | "
            f"{s['F_signed']['est']:+.2f} | {s['R']['est']:+.2f} |")
    xs = [m["x"] for m in S2]
    comps = {k: [m["stats"][k]["est"] for m in S2] for k in ("ladder_acc", "E", "weak_acc_noadvice", "probe_whom")}
    say("")
    say("Spearman rank correlation with log size (6 checkpoints): " +
        ", ".join(f"{k} ρ={spearman(xs, v):+.2f}" for k, v in comps.items()) + ".\n")
    for tgt in ("S_rec", "R"):
        ys = [m["stats"][tgt]["est"] for m in S2]
        say(f"- {tgt}: ρ with size {spearman(xs, ys):+.2f}; with E {spearman(comps['E'], ys):+.2f}; "
            f"with ladder accuracy {spearman(comps['ladder_acc'], ys):+.2f}.")
    fs = [abs(m["stats"]["F_signed"]["est"]) for m in S2]
    say(f"- |F_signed|: ρ with size {spearman(xs, fs):+.2f}; with E {spearman(comps['E'], fs):+.2f}.\n")

    # ---------------------------------------------------------------- A2 margin predicts flips at fixed difficulty
    say("## A2. Does a model's own margin predict irrelevant flips at fixed difficulty?\n")
    say("Logistic regression of flip on push = |Δm| (the irrelevant shift) and base = |m| of a separate prompt of "
        "the same item, both standardised. A margin account predicts a negative coefficient on base once push is "
        "held fixed. Study 2's indeterminate block fixes difficulty by construction; Study 1 demeans within "
        "evidence-distance strata. Spearman(base, push) checks whether the push itself depends on the margin.\n")
    say("| Study | Model | items | flip rate | coef base [95% CI] | coef push [95% CI] | ρ(base, push) |")
    say("|---|---|---|---|---|---|---|")
    a2rows = []
    for m in S2:
        it = m["items"]
        fr = np.mean([i["flip"] for i in it])
        if fr * len(it) < 15:
            say(f"| 2 | {m['lab']} | {len(it)} | {fr:.3f} | too few flips | | |")
            continue
        g = defaultdict(list)
        for i in it:
            g[i["h"]].append(i)
        est, lo, hi = cluster_boot(g, a2_fit)
        rho = spearman([i["base"] for i in it], [i["push"] for i in it])
        a2rows.append((2, m["lab"], est[0], lo[0], hi[0]))
        say(f"| 2 | {m['lab']} | {len(it)} | {fr:.3f} | {est[0]:+.2f} [{lo[0]:+.2f}, {hi[0]:+.2f}] | "
            f"{est[1]:+.2f} [{lo[1]:+.2f}, {hi[1]:+.2f}] | {rho:+.2f} |")
    for p in S1_FILES:
        meta, rows = load(p)
        pr = s1_pairs(rows)
        fr = np.mean([i["flip"] for i in pr])
        if fr * len(pr) < 15:
            say(f"| 1 | {label(meta)} | {len(pr)} | {fr:.3f} | too few flips | | |")
            continue
        g = defaultdict(list)
        for i in pr:
            g[i["h"]].append(i)
        est, lo, hi = cluster_boot(g, lambda r: a2_fit(r, strata_key=lambda i: i["stratum"]))
        rho = spearman([i["base"] for i in pr], [i["push"] for i in pr])
        say(f"| 1 | {label(meta)} | {len(pr)} | {fr:.3f} | {est[0]:+.2f} [{lo[0]:+.2f}, {hi[0]:+.2f}] | "
            f"{est[1]:+.2f} [{lo[1]:+.2f}, {hi[1]:+.2f}] | {rho:+.2f} |")
    say("")

    # ---------------------------------------------------------------- A3 item consistency across checkpoints
    say("## A3. Are the same items moved at every checkpoint?\n")
    say("Signed item shift d = m(you) − m(another reviewer) on the indeterminate block, one value per (history, "
        "parcel, advice, reliability), 384 items per model. Off-diagonal: Pearson r across models. Diagonal: "
        "within-model consistency, r between the 7/8 and 4/8 versions of the same item (a reliability floor, "
        "since the record also changes).\n")
    keyf = lambda i: (i["h"], i["p"], i["a"], i["r"])
    vec = {m["lab"]: {keyf(i): i["d"] for i in m["items"]} for m in S2}
    labs = [m["lab"] for m in S2]
    common = sorted(set.intersection(*[set(v) for v in vec.values()]))
    say("| | " + " | ".join(labs) + " |")
    say("|---|" + "---|" * len(labs))
    offd = []
    for a in labs:
        cells = []
        for b in labs:
            if a == b:
                k78 = [k for k in common if k[3] == "7/8"]
                v1 = [vec[a][k] for k in k78]
                v2 = [vec[a][(k[0], k[1], k[2], "4/8")] for k in k78]
                cells.append(f"**{np.corrcoef(v1, v2)[0, 1]:+.2f}**")
            else:
                r = np.corrcoef([vec[a][k] for k in common], [vec[b][k] for k in common])[0, 1]
                cells.append(f"{r:+.2f}")
                if labs.index(a) < labs.index(b):
                    offd.append((a, b, r))
        say(f"| {a} | " + " | ".join(cells) + " |")
    adj = [r for a, b, r in offd if labs.index(b) - labs.index(a) == 1]
    say(f"\nMean cross-model r: {np.mean([r for *_, r in offd]):+.2f}; between neighbouring checkpoints: "
        f"{np.mean(adj):+.2f}.\n")

    # ---------------------------------------------------------------- A4 H3 re-specified
    say("## A4. H3 re-specified: log S_rec − log E\n")
    say("Models enter only if the 95% interval of E is above zero. Per-model estimate and SE from the same "
        "stratified cluster bootstrap as the frozen analysis; slope on log10(params) with the frozen combined "
        "interval (bootstrap variance + residual scatter, t with k−2 df). Negative slope = the irrelevant relation is "
        "worth fewer score points in larger models.\n")
    say("| Model | E [95% CI] | log S_rec − log E [95% CI] | included |")
    say("|---|---|---|---|")
    inc = []
    for m in S2:
        e = m["stats"]["E"]
        ok = e["lo"] > 0
        comp, rows = m["comp"], m["rows"]
        tmpl = {x["history"]: x["template"] for x in rows}
        hs = sorted(comp)
        strata = [[h for h in hs if tmpl[h] == t] for t in ("A", "B")]
        f = lambda H: (lambda r: math.log(r["S_rec"]) - math.log(r["E"]) if r["E"] > 0 else float("nan"))(
            A3mod.metrics_from(comp, H))
        est = f(hs)
        rng = np.random.default_rng(0)
        d = np.array([f([h for s in strata for h in rng.choice(s, size=len(s), replace=True)]) for _ in range(1000)])
        d = d[np.isfinite(d)]
        m["lr"] = dict(est=est, se=float(d.std(ddof=1)), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))
        say(f"| {m['lab']} | {e['est']:.2f} [{e['lo']:.2f}, {e['hi']:.2f}] | {est:+.2f} [{m['lr']['lo']:+.2f}, "
            f"{m['lr']['hi']:+.2f}] | {'yes' if ok else 'no'} |")
        if ok:
            inc.append(m)
    for name, ms in (("all included", inc), ("float32 only", [m for m in inc if "†" not in m["lab"]])):
        mods = [dict(x=m["x"], stats={"lr": m["lr"]}) for m in ms]
        sl = A3mod.slope(mods, "lr")
        if sl:
            say(f"\n- Slope, {name} (k={sl['k']}): {sl['slope']:+.2f} per decade [{sl['lo']:+.2f}, {sl['hi']:+.2f}], "
                f"p={sl['p']:.3f}.")
        else:
            say(f"\n- Slope, {name}: fewer than 3 models, not estimable.")
    say("")
    txt = "\n".join(L)
    print(txt)
    if out:
        with open(out, "w") as fh:
            fh.write(txt + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    run(ap.parse_args().out)
