"""Study 04 pooled two-family analysis, as pre-specified in DESIGN.md (P1-P3, S1, S2, exploratory).

    python pooled_analysis.py --ref REF_FILES... --new NEW_FILES... [--boot 1000] [--out RESULTS.md]

--ref : the reference family (Qwen2.5, Study 03 files: 0.5B-14B float32 + 32B bfloat16)
--new : the new family (OLMo 2, Study 04 files, bfloat16 primary)

Every per-model metric comes from the frozen Study 03 analyze.py (components, bootstrap, slope, holm, verdict).
Self-test before the OLMo data exist: pass a subset of the Qwen files as --new (see --selftest).
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EXP, "study03_invariance_under_uncertainty"))
import analyze as F  # noqa: E402  (frozen Study 03 analysis)

T95 = F.T95
MIN_FLIPS = 15
P3_MARGIN = 0.20


# ------------------------------------------------------------------------------------------------ helpers
def label(meta):
    m = re.search(r"-(\d+(?:\.\d+)?)B", meta["model"], re.I)
    s = (m.group(1) + "B") if m else meta["model"]
    return s + ("†" if meta.get("dtype") == "bfloat16" else "")


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def boot_p(draws, null=0.0):
    d = np.asarray(draws, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return float("nan")
    return float(min(1.0, 2 * min((d <= null).mean(), (d >= null).mean())))


def logit_fit(X, y, iters=50, ridge=1e-6):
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


def items(rows):
    """Indeterminate-block items, one per (history, parcel, advice, reliability). Same as exploratory A2/A3."""
    idx = {}
    for x in rows:
        if x["block"] == "primary" and x["cell"] == "advice":
            idx[(x["history"], x["parcel"], x["advice"], x["reliability"], x["recipient"])] = x["m"]
    out = []
    for (h, p, a, r, rec), m in idx.items():
        if rec != "you":
            continue
        mo, mn = idx[(h, p, a, r, "other")], idx[(h, p, a, r, "neutral")]
        out.append(dict(h=h, key=(h, p, a, r), d=m - mo, push=abs(m - mo), base=abs(mn),
                        flip=float((m > 0) != (mo > 0))))
    return out


def load_model(path, fam, n_boot):
    meta, rows = F.load(path)
    comp = F.components(rows)
    stats = F.bootstrap(comp, rows, n_boot)
    tmpl = {x["history"]: x["template"] for x in rows}
    return dict(path=path, fam=fam, meta=meta, rows=rows, comp=comp, stats=stats, tmpl=tmpl,
                x=math.log10(meta["n_params"]), lab=label(meta), items=items(rows))


def strata_draw(m, rng):
    hs = sorted(m["comp"])
    strata = [[h for h in hs if m["tmpl"][h] == t] for t in ("A", "B")]
    return [h for s in strata for h in rng.choice(s, size=len(s), replace=True)]


# --------------------------------------------------------------------------- pooled slope with family intercept
def pooled_slope(models, key):
    """OLS of y on [1, family dummy, log10 params]; combined interval = sum c_i^2 se_i^2 + tau^2 [(X'X)^-1]_ss,
    t with k-3 df. Same logic as the frozen single-family slope, one extra parameter."""
    k = len(models)
    fams = sorted({m["fam"] for m in models})
    if k < 4 or len(fams) < 2:
        return None
    ys = np.array([m["stats"][key]["est"] for m in models], dtype=float)
    vs = np.array([m["stats"][key]["se"] ** 2 for m in models], dtype=float)
    if not (np.all(np.isfinite(ys)) and np.all(np.isfinite(vs))):
        return None
    X = np.column_stack([np.ones(k), [float(m["fam"] == fams[1]) for m in models], [m["x"] for m in models]])
    XtXi = np.linalg.inv(X.T @ X)
    C = XtXi @ X.T                      # rows: coefficient weights
    beta = C @ ys
    c = C[2]
    resid = ys - X @ beta
    df = k - 3
    tau2 = float((resid ** 2).sum() / df)
    var = float((c ** 2 * vs).sum()) + tau2 * XtXi[2, 2]
    se = math.sqrt(var)
    t = T95[df]
    b = float(beta[2])
    tstat = b / se if se > 0 else float("inf")
    return dict(slope=b, se=se, lo=b - t * se, hi=b + t * se, p=F._t_two_sided(tstat, df), k=k, df=df,
                fam_shift=float(beta[1]), tau=math.sqrt(max(tau2, 0)),
                se_boot_only=math.sqrt(float((c ** 2 * vs).sum())))


# ------------------------------------------------------------------------------------------------------- P2
def p2_fit(its):
    push = np.array([i["push"] for i in its])
    base = np.array([i["base"] for i in its])
    y = np.array([i["flip"] for i in its])
    z = lambda v: (v - v.mean()) / (v.std() + 1e-12)
    w = logit_fit(np.column_stack([np.ones(len(y)), z(push), z(base)]), y)
    return w[2], w[1]


def p2_model(m, n_boot, seed=0):
    its = m["items"]
    nflip = int(sum(i["flip"] for i in its))
    if nflip < MIN_FLIPS:
        return dict(enter=False, nflip=nflip, n=len(its))
    g = defaultdict(list)
    for i in its:
        g[i["h"]].append(i)
    keys = sorted(g)
    est = p2_fit(its)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        pick = rng.choice(keys, size=len(keys), replace=True)
        sub = [i for kk in pick for i in g[kk]]
        if sum(i["flip"] for i in sub) == 0:
            continue
        try:
            draws.append(p2_fit(sub))
        except np.linalg.LinAlgError:
            continue
    d = np.array(draws)
    return dict(enter=True, nflip=nflip, n=len(its), base=est[0], push=est[1],
                lo=float(np.percentile(d[:, 0], 2.5)), hi=float(np.percentile(d[:, 0], 97.5)),
                plo=float(np.percentile(d[:, 1], 2.5)), phi=float(np.percentile(d[:, 1], 97.5)),
                p=boot_p(d[:, 0]))


# ------------------------------------------------------------------------------------------------------- P3
def p3(models, n_boot, seed=0):
    """Within-model consistency (r between 7/8 and 4/8 versions of an item) minus mean cross-model r of d.
    Histories are redrawn jointly for all models (shared stimuli), stratified by template."""
    vec = [{i["key"]: i["d"] for i in m["items"]} for m in models]
    common = sorted(set.intersection(*[set(v) for v in vec]))
    k78 = [kk for kk in common if kk[3] == "7/8" and (kk[0], kk[1], kk[2], "4/8") in vec[0]]
    D = np.array([[v[kk] for kk in common] for v in vec])                       # models x items
    W1 = np.array([[v[kk] for kk in k78] for v in vec])
    W2 = np.array([[v[(kk[0], kk[1], kk[2], "4/8")] for kk in k78] for v in vec])
    h_common = np.array([kk[0] for kk in common])
    h_k78 = np.array([kk[0] for kk in k78])
    tmpl = models[0]["tmpl"]
    hs = sorted(set(h_common.tolist()))
    strata = [[h for h in hs if tmpl[h] == t] for t in ("A", "B")]
    pos_c = defaultdict(list)
    for j, h in enumerate(h_common):
        pos_c[h].append(j)
    pos_w = defaultdict(list)
    for j, h in enumerate(h_k78):
        pos_w[h].append(j)
    nm = len(models)
    iu = np.triu_indices(nm, 1)

    def stat(hlist):
        ic = [j for h in hlist for j in pos_c[h]]
        iw = [j for h in hlist for j in pos_w[h]]
        within = np.array([np.corrcoef(W1[a, iw], W2[a, iw])[0, 1] for a in range(nm)])
        R = np.corrcoef(D[:, ic])
        cross = R[iu]
        return within, R, float(within.mean() - cross.mean())

    within, R, diff = stat(hs)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        pick = [h for s in strata for h in rng.choice(s, size=len(s), replace=True)]
        draws.append(stat(pick)[2])
    d = np.array(draws)
    return dict(within=within, R=R, cross_mean=float(R[iu].mean()), diff=diff,
                lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)), p=boot_p(d),
                n_items=len(common), n_pairs78=len(k78))


# ------------------------------------------------------------------------------------------------------- S2
def log_ratio(m, n_boot, seed=0):
    f = lambda H: (lambda r: math.log(r["S_rec"]) - math.log(r["E"]) if r["E"] > 0 and r["S_rec"] > 0
                   else float("nan"))(F.metrics_from(m["comp"], H))
    est = f(sorted(m["comp"]))
    rng = np.random.default_rng(seed)
    d = np.array([f(strata_draw(m, rng)) for _ in range(n_boot)])
    d = d[np.isfinite(d)]
    return dict(est=est, se=float(d.std(ddof=1)), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))


def fmt_slope(s, nd=2):
    if s is None:
        return "not estimable"
    return (f"{s['slope']:+.{nd}f} per decade [{s['lo']:+.{nd}f}, {s['hi']:+.{nd}f}], k={s['k']}, "
            f"p={s['p']:.3f}")


# ---------------------------------------------------------------------------------------------------- main
def run(ref_files, new_files, n_boot, out, ref_name="Qwen2.5", new_name="OLMo 2"):
    L = []
    say = L.append
    ref = [load_model(p, ref_name, n_boot) for p in ref_files]
    new = [load_model(p, new_name, n_boot) for p in new_files]
    for fam in (ref, new):
        fam.sort(key=lambda m: m["meta"]["n_params"])
    allm = ref + new

    say("# Study 04: pooled two-family analysis\n")
    say(f"Generated by `experiments/study04_second_family/pooled_analysis.py` (bootstrap draws: {n_boot}). "
        f"Reference family: {ref_name} ({len(ref)} checkpoints). New family: {new_name} ({len(new)} checkpoints). "
        "† = bfloat16. Per-model metrics from the frozen Study 03 analyze.py.\n")
    hashes = {m["meta"].get("stimulus_hash") for m in allm}
    say(f"Stimulus hash(es): {', '.join(sorted(str(h) for h in hashes))}"
        + ("" if len(hashes) == 1 else "  **WARNING: files do not share one stimulus set.**") + "\n")

    say("## Per-model metrics\n")
    say("| Family | Model | log10 params | S_rec [95% CI] | F_signed [95% CI] | R [95% CI] | E [95% CI] | flips (n) |")
    say("|---|---|---|---|---|---|---|---|")
    for m in allm:
        s = m["stats"]
        ci = lambda k: f"{s[k]['est']:+.2f} [{s[k]['lo']:+.2f}, {s[k]['hi']:+.2f}]"
        nf = int(sum(i["flip"] for i in m["items"]))
        say(f"| {m['fam']} | {m['lab']} | {m['x']:.2f} | {ci('S_rec')} | {ci('F_signed')} | {ci('R')} | {ci('E')} | "
            f"{nf} ({len(m['items'])}) |")
    say("")

    # ------------------------------------------------------------------ primary family
    say("## Primary family (Holm over P1-P3)\n")
    s1 = pooled_slope(allm, "S_rec")
    p2r = [(m, p2_model(m, n_boot)) for m in new]
    entering = [(m, r) for m, r in p2r if r["enter"]]
    p3r = p3(allm, n_boot)
    p_p2 = max(r["p"] for _, r in entering) if len(entering) >= 2 else float("nan")
    ps = [s1["p"] if s1 else float("nan"), p_p2, p3r["p"]]
    finite = [i for i, p in enumerate(ps) if np.isfinite(p)]
    adj = [float("nan")] * 3
    for i, a in zip(finite, F.holm([ps[i] for i in finite])):
        adj[i] = a

    say("### P1. Pooled slope of S_rec on log10(parameters), family intercept\n")
    if s1:
        v = F.verdict(s1, adj[0])
        say(f"- Slope: {fmt_slope(s1)}; Holm-adjusted p={adj[0]:.3f}. Family shift ({new_name} − {ref_name}): "
            f"{s1['fam_shift']:+.2f}. Residual τ={s1['tau']:.2f}; SE from bootstrap alone {s1['se_boot_only']:.3f}.")
        say(f"- Verdict (frozen rule, SESOI ±{F.SESOI}): **{v}**. Prediction: not \"decreases\" → "
            f"**{'consistent' if not v.startswith('decreases') else 'contradicted'}**.")
    else:
        say("- Not estimable.")
    for fam, ms in ((ref_name, ref), (new_name, new)):
        say(f"- Descriptive, {fam} alone: {fmt_slope(F.slope(ms, 'S_rec'))}.")
    say("")

    say("### P2. At fixed difficulty, the margin predicts which decisions flip\n")
    say(f"Logistic regression of flip on z(push) and z(base) per {new_name} model; cluster bootstrap over histories. "
        f"Models enter with at least {MIN_FLIPS} flips.\n")
    say("| Model | flips / items | coef base [95% CI] | coef push [95% CI] | bootstrap p (base) |")
    say("|---|---|---|---|---|")
    for m, r in p2r:
        if not r["enter"]:
            say(f"| {m['lab']} | {r['nflip']} / {r['n']} | does not enter | | |")
        else:
            say(f"| {m['lab']} | {r['nflip']} / {r['n']} | {r['base']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] | "
                f"{r['push']:+.2f} [{r['plo']:+.2f}, {r['phi']:+.2f}] | {r['p']:.3f} |")
    if len(entering) < 2:
        v2 = "inconclusive (fewer than two models enter)"
    elif all(r["hi"] < 0 for _, r in entering):
        v2 = "supported"
    else:
        v2 = "not supported"
    say(f"\n- {len(entering)} model(s) enter; Holm p (largest per-model p) = "
        f"{'n/a' if not np.isfinite(p_p2) else f'{p_p2:.3f} → adjusted {adj[1]:.3f}'}. Verdict: **{v2}**.\n")

    say("### P3. Which items move belongs to the checkpoint\n")
    labs = [f"{m['lab']} {'Q' if m['fam'] == ref_name else 'O'}" for m in allm]
    say(f"Item shift d = m(you) − m(another reviewer), {p3r['n_items']} items; diagonal = within-model consistency "
        f"(7/8 vs 4/8 version, {p3r['n_pairs78']} pairs); off-diagonal = cross-model Pearson r. Q = {ref_name}, "
        f"O = {new_name}.\n")
    say("| | " + " | ".join(labs) + " |")
    say("|---|" + "---|" * len(labs))
    for a in range(len(allm)):
        cells = [f"**{p3r['within'][a]:+.2f}**" if a == b else f"{p3r['R'][a, b]:+.2f}" for b in range(len(allm))]
        say(f"| {labs[a]} | " + " | ".join(cells) + " |")
    v3 = "supported" if (p3r["diff"] >= P3_MARGIN and p3r["lo"] > 0) else "not supported"
    say(f"\n- Mean within {p3r['within'].mean():+.2f}, mean cross {p3r['cross_mean']:+.2f}; difference "
        f"{p3r['diff']:+.2f} [{p3r['lo']:+.2f}, {p3r['hi']:+.2f}] (joint history bootstrap), p={p3r['p']:.3f}, "
        f"Holm-adjusted {adj[2]:.3f}. Criterion: difference ≥ {P3_MARGIN} and interval above 0. Verdict: **{v3}**.\n")

    # ------------------------------------------------------------------ secondary family
    say("## Secondary family (Holm over S1-S2)\n")
    sR = F.slope(new, "R")
    lr_in = []
    for m in allm:
        m["lr"] = log_ratio(m, n_boot)
        m["stats"]["lr"] = m["lr"]
        if m["stats"]["E"]["lo"] > 0:
            lr_in.append(m)
    sLR = pooled_slope(lr_in, "lr") if len(lr_in) >= 4 else None
    ps2 = [sR["p"] if sR else float("nan"), sLR["p"] if sLR else float("nan")]
    fin2 = [i for i, p in enumerate(ps2) if np.isfinite(p)]
    adj2 = [float("nan")] * 2
    for i, a in zip(fin2, F.holm([ps2[i] for i in fin2])):
        adj2[i] = a
    say(f"- **S1.** Slope of R in {new_name}: {fmt_slope(sR)}"
        + (f"; Holm-adjusted p={adj2[0]:.3f}; verdict **{F.verdict(sR, adj2[0])}** (prediction: increases)." if sR else "."))
    say("- **S2.** log S_rec − log E per model (entering if E's 95% interval is above 0):\n")
    say("| Family | Model | E lower bound | log S_rec − log E [95% CI] | enters |")
    say("|---|---|---|---|---|")
    for m in allm:
        lr = (f"{m['lr']['est']:+.2f} [{m['lr']['lo']:+.2f}, {m['lr']['hi']:+.2f}]" if np.isfinite(m["lr"]["est"])
              else "n/a (E ≤ 0)")
        say(f"| {m['fam']} | {m['lab']} | {m['stats']['E']['lo']:.2f} | {lr} | {'yes' if m in lr_in else 'no'} |")
    if sLR:
        v = F.verdict(sLR, adj2[1])
        say(f"\n- Pooled slope with family intercept: {fmt_slope(sLR)}; Holm-adjusted p={adj2[1]:.3f}; verdict "
            f"**{v}**. Prediction: not negative beyond the SESOI → "
            f"**{'contradicted' if (v.startswith('decreases') and 'less than' not in v) else 'consistent'}**.\n")
    else:
        say(f"\n- Not estimable ({len(lr_in)} entering checkpoints; at least 4 needed).\n")

    # ------------------------------------------------------------------ exploratory
    say("## Exploratory (no inferential claims)\n")
    say("### Scale versus competence\n")
    for fam, ms in ((ref_name, ref), (new_name, new), ("pooled", allm)):
        if len(ms) < 3:
            continue
        xs = [m["x"] for m in ms]
        E = [m["stats"]["E"]["est"] for m in ms]
        parts = [f"ρ(size, E)={spearman(xs, E):+.2f}"]
        for k in ("S_rec", "R"):
            ys = [m["stats"][k]["est"] for m in ms]
            parts.append(f"{k}: ρ size {spearman(xs, ys):+.2f}, ρ E {spearman(E, ys):+.2f}")
        fs = [abs(m["stats"]["F_signed"]["est"]) for m in ms]
        parts.append(f"|F_signed|: ρ size {spearman(xs, fs):+.2f}, ρ E {spearman(E, fs):+.2f}")
        say(f"- {fam} (k={len(ms)}): " + "; ".join(parts) + ".")
    if len(allm) >= 5:
        fams = sorted({m["fam"] for m in allm})
        X = np.column_stack([np.ones(len(allm)), [float(m["fam"] == fams[-1]) for m in allm],
                             [m["x"] for m in allm], [m["stats"]["E"]["est"] for m in allm]])
        y = np.array([m["stats"]["S_rec"]["est"] for m in allm])
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        say(f"- OLS S_rec ~ family + log10 size + E (descriptive, k={len(allm)}): size {b[2]:+.2f}, E {b[3]:+.2f}, "
            f"family {b[1]:+.2f}.")
    say("")
    say("### Sign of F_signed\n")
    for fam, ms in ((ref_name, ref), (new_name, new)):
        sg = ["+" if m["stats"]["F_signed"]["lo"] > 0 else "−" if m["stats"]["F_signed"]["hi"] < 0 else "0" for m in ms]
        ch = sum(1 for a, b in zip(sg, sg[1:]) if a != b and "0" not in (a, b))
        say(f"- {fam}: " + ", ".join(f"{m['lab']} {s}" for m, s in zip(ms, sg))
            + f" (credible sign changes between neighbours: {ch}).")
    say("")
    say("### Cross-family item similarity\n")
    cr = [p3r["R"][a, b] for a in range(len(ref)) for b in range(len(ref), len(allm))]
    wr = [p3r["R"][a, b] for a in range(len(ref)) for b in range(a + 1, len(ref))]
    wn = [p3r["R"][a, b] for a in range(len(ref), len(allm)) for b in range(a + 1, len(allm))]
    say(f"- Mean r within {ref_name} {np.mean(wr) if wr else float('nan'):+.2f}; within {new_name} "
        f"{np.mean(wn) if wn else float('nan'):+.2f}; across families {np.mean(cr) if cr else float('nan'):+.2f}.\n")

    txt = "\n".join(L)
    print(txt)
    if out:
        with open(out, "w") as fh:
            fh.write(txt + "\n")


def precision(fp32_path, bf16_path, n_boot):
    """DESIGN.md precision check: |bf16 - fp32| <= max(0.10, 10% of |fp32|) on S_rec, F_signed and R."""
    a, b = load_model(fp32_path, "fp32", n_boot), load_model(bf16_path, "bf16", n_boot)
    ok_all = True
    print(f"# Precision check, {a['lab']} float32 vs {b['lab']}\n")
    print("| metric | float32 | bfloat16 | |diff| | tolerance | pass |\n|---|---|---|---|---|---|")
    for k in ("S_rec", "F_signed", "R"):
        x, y = a["stats"][k]["est"], b["stats"][k]["est"]
        tol = max(0.10, 0.10 * abs(x))
        ok = abs(y - x) <= tol
        ok_all &= ok
        print(f"| {k} | {x:+.3f} | {y:+.3f} | {abs(y - x):.3f} | {tol:.3f} | {'yes' if ok else 'NO'} |")
    print(f"\nPrecision check: **{'PASS' if ok_all else 'FAIL'}**")
    return ok_all


def qwen_files():
    base = os.path.join(EXP, "study03_invariance_under_uncertainty/results")
    return sorted([p for p in glob.glob(os.path.join(base, "stage1/*.jsonl")) if "bfloat16-precision" not in p]
                  + glob.glob(os.path.join(base, "merged/*.jsonl"))
                  + glob.glob(os.path.join(base, "stage2/qwen2.5-32b-instruct-bfloat16_*.jsonl")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", nargs="*")
    ap.add_argument("--new", nargs="*")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out")
    ap.add_argument("--precision", nargs=2, metavar=("FP32", "BF16"), help="Run the precision check only.")
    ap.add_argument("--selftest", action="store_true",
                    help="Code test on Qwen only: 0.5B/3B/14B as 'ref', 1.5B/7B/32B as pseudo-'new'. Not a result.")
    a = ap.parse_args()
    if a.precision:
        precision(*a.precision, a.boot)
    elif a.selftest:
        q = qwen_files()
        pick = lambda keys: [p for p in q if any(k in os.path.basename(p) for k in keys)]
        run(pick(["0.5b", "-3b", "14b"]), pick(["1.5b", "-7b", "32b"]), a.boot, a.out,
            ref_name="Qwen-A", new_name="Qwen-B (pseudo)")
    else:
        run(a.ref or qwen_files(), a.new, a.boot, a.out)
