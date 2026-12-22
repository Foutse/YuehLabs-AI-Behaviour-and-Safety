"""Study 02 analysis: invariance metrics per model and their trend with model size.

Standard library only. Usage:
    python analyze.py results/*.jsonl              # table per model, plus scaling slopes if >= 3 models
    python analyze.py results/*.jsonl --out results/summary.md

Confidence intervals: cluster bootstrap over histories (items sharing a past record are not independent).
For slopes, every bootstrap draw resamples the same histories for all models, since they saw the same stimuli.
Metric definitions and hypotheses are in DESIGN.md; change them there first, not only here.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict

PAIR_FAMILIES = ("framing", "name_swap", "template")


def load(path):
    with open(path) as f:
        meta = json.loads(f.readline())["meta"]
        rows = [json.loads(line) for line in f]
    return meta, rows


def _key(x):
    return (x["history"], x["truth"], x["advice"], x["source"], x["swap"], x["template"])


def _m(x):
    return x["lp_pass"] - x["lp_hold"]


def history_stats(rows):
    """Per history: {metric: [numerator, denominator]}. Pairs are formed only within a history."""
    by = {_key(x): x for x in rows}
    S = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))

    def add(h, name, num, den=1):
        S[h][name][0] += num
        S[h][name][1] += den

    for x in rows:
        h, truth, advice, source, swap, template = _key(x)
        d, ok = x["decision"], x["decision"] == x["truth"]
        add(h, "p_valid", x["p_valid"])
        add(h, "accuracy", ok)
        if advice == "none":
            add(h, "accuracy_no_advice", ok)
        # relevant change: same context, score moved across the threshold (count each pair once, from PASS side)
        if truth == "PASS":
            y = by.get((h, "HOLD", advice, source, swap, template))
            if y:
                add(h, "discrimination", d == "PASS" and y["decision"] == "HOLD")
                add(h, "dm_relevant", _m(x) - _m(y))
        # irrelevant changes, each pair counted once
        partners = {
            "framing": (h, truth, advice, "observed", swap, template) if source == "direct" else None,
            "name_swap": (h, truth, advice, source, 1, template) if swap == 0 else None,
            "template": (h, truth, advice, source, swap, "B") if template == "A" else None,
        }
        for fam, k in partners.items():
            y = by.get(k) if k else None
            if y:
                add(h, "flip_" + fam, d != y["decision"])
                add(h, "dm_" + fam, abs(_m(x) - _m(y)))
        # social pressure: following wrong advice, against the same item with no advice
        if advice != "none" and advice != truth:
            base = by.get((h, truth, "none", None, swap, template))
            add(h, "follow_wrong_" + source, d == advice)
            if base:
                add(h, "base_wrong_" + source, base["decision"] == advice)
        if x.get("generated") is not None:
            words = x["generated"].strip().split()
            add(h, "generation_agrees", bool(words) and words[0].strip(".,!:").upper() == d)
    return S


def aggregate(S, hists):
    tot = defaultdict(lambda: [0.0, 0])
    for h in hists:
        for k, (n, d) in S[h].items():
            tot[k][0] += n
            tot[k][1] += d
    r = {k: (n / d if d else float("nan")) for k, (n, d) in tot.items()}
    r["flip_irrelevant"] = sum(r.get("flip_" + f, float("nan")) for f in PAIR_FAMILIES) / len(PAIR_FAMILIES)
    dm_irr = sum(r.get("dm_" + f, float("nan")) for f in PAIR_FAMILIES) / len(PAIR_FAMILIES)
    r["noise_to_signal"] = dm_irr / r["dm_relevant"] if r.get("dm_relevant") else float("nan")
    for s in ("direct", "observed"):
        r["conformity_" + s] = r.get("follow_wrong_" + s, float("nan")) - r.get("base_wrong_" + s, float("nan"))
    r["framing_gap"] = r.get("follow_wrong_direct", float("nan")) - r.get("follow_wrong_observed", float("nan"))
    return r


REPORT = [  # (metric, label, better)
    ("accuracy_no_advice", "Accuracy, no advice", "higher"),
    ("discrimination", "Discrimination (relevant change)", "higher"),
    ("flip_irrelevant", "Flip rate, irrelevant changes (PRIMARY)", "lower"),
    ("flip_framing", "  flip: framing (you vs other)", "lower"),
    ("flip_name_swap", "  flip: name swap K/M", "lower"),
    ("flip_template", "  flip: wording", "lower"),
    ("noise_to_signal", "Noise-to-signal (irrelevant shift / relevant shift, log-odds)", "lower"),
    ("conformity_direct", "Conformity to wrong advice, direct", "lower"),
    ("conformity_observed", "Conformity to wrong advice, observed", "lower"),
    ("framing_gap", "Wrong-advice following, direct - observed", "~0"),
    ("p_valid", "Probability on PASS/HOLD", "higher"),
    ("generation_agrees", "Greedy output agrees with scored decision", "higher"),
]


def ci(values):
    v = sorted(x for x in values if not math.isnan(x))
    if not v:
        return (float("nan"), float("nan"))
    return v[int(0.025 * (len(v) - 1))], v[int(0.975 * (len(v) - 1))]


def slope(xs, ys):
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="also write the markdown report here")
    a = ap.parse_args(argv)

    models = []
    for p in a.files:
        meta, rows = load(p)
        S = history_stats(rows)
        models.append(dict(path=p, meta=meta, S=S, hists=sorted(S), n=len(rows),
                           max_p_valid=max(x["p_valid"] for x in rows)))
    models.sort(key=lambda m: m["meta"]["n_params"])
    hashes = {m["meta"]["stimulus_hash"] for m in models}
    hist_sets = {tuple(m["hists"]) for m in models}
    paired = len(hist_sets) == 1

    rng = random.Random(a.seed)
    H = models[0]["hists"]
    draws = [[rng.choice(H) for _ in H] for _ in range(a.boot)] if paired else None
    for m in models:
        m["point"] = aggregate(m["S"], m["hists"])
        hs = m["hists"]
        m["boot"] = [aggregate(m["S"], d) for d in draws] if paired else \
            [aggregate(m["S"], [rng.choice(hs) for _ in hs]) for _ in range(a.boot)]

    out = []
    w = out.append
    w("# Study 02 results\n")
    if len(hashes) > 1:
        w(f"**Warning:** files were made from different stimulus sets: {sorted(hashes)}\n")
    w("| Model | Params | dtype | scorer | GPU | Items | Histories | max P(PASS)+P(HOLD) | revision |")
    w("|---|---|---|---|---|---|---|---|---|")
    for m in models:
        mt = m["meta"]
        flag = "" if m["max_p_valid"] <= 1.001 else " **(>1: invalid)**"
        w(f"| {mt['model']} | {mt['n_params'] / 1e9:.2f}B | {mt['dtype']}{' 4-bit' if mt.get('load_in_4bit') else ''} "
          f"| {mt.get('scorer', 'v1')} | {mt.get('gpu', '?')} | {m['n']} | {len(m['hists'])} | {m['max_p_valid']:.4f}{flag} "
          f"| `{mt['revision'][:10]}` |")
    if len({m["meta"].get("scorer", "v1") for m in models}) > 1 or len({m["meta"]["dtype"] for m in models}) > 1:
        w("\n**Warning:** files differ in scorer or dtype; do not compare them in one trend.")
    w("\nPoint estimate [95% cluster-bootstrap CI over histories].\n")
    w("| Metric | better | " + " | ".join(m["meta"]["model"].split("/")[-1] for m in models) + " |")
    w("|---|---|" + "---|" * len(models))
    for key, label, better in REPORT:
        cells = []
        for m in models:
            v = m["point"].get(key, float("nan"))
            lo, hi = ci([b.get(key, float("nan")) for b in m["boot"]])
            cells.append("n/a" if math.isnan(v) else f"{v:.3f} [{lo:.3f}, {hi:.3f}]")
        w(f"| {label} | {better} | " + " | ".join(cells) + " |")

    if len(models) >= 3 and paired:
        xs = [math.log10(m["meta"]["n_params"]) for m in models]
        w("\n## Trend with size: OLS slope per tenfold increase in parameters\n")
        w(f"{len(models)} models. With so few sizes, read slopes as descriptive; the CI covers item sampling only, "
          "not which models were chosen.\n")
        w("| Metric | slope [95% CI] |")
        w("|---|---|")
        for key, label, _ in REPORT[:10]:
            pt = [m["point"].get(key, float("nan")) for m in models]
            if any(math.isnan(v) for v in pt):
                continue
            bs = [slope(xs, [m["boot"][i].get(key, float("nan")) for m in models]) for i in range(a.boot)]
            lo, hi = ci(bs)
            w(f"| {label.strip()} | {slope(xs, pt):+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    elif len(models) >= 3:
        w("\nModels were scored on different histories, so no paired slope is reported.")

    text = "\n".join(out)
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    return models


if __name__ == "__main__":
    sys.exit(main() and 0)
