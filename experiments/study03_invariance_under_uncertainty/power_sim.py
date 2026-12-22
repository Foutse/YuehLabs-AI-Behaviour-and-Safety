"""Study 03 power simulation, built on Study 02 per-history variability (no GPU, no cost).

Proxy: the Study 02 framing pair ("advised you" vs "advised another reviewer", same advice) stands in for
Study 03's recipient contrast. Study 03 items have no decisive evidence, so the real variances may be larger;
treat the results as a lower bound on the noise.

What is simulated, for a primary scaling slope over six sizes (0.5B-32B) and n histories:
  - item noise: per-history values resampled from Study 02 (keeps the correlation across models, since
    every model sees the same histories); 14B and 32B reuse the 7B residuals;
  - model-level noise: each checkpoint deviates from the true line by N(0, tau), with tau estimated from the
    Study 02 residuals around a linear fit (1.5B-7B). The cluster bootstrap over histories does not see this
    noise, which is the point of DESIGN.md's "slope is descriptive" warning.
Verdicts follow DESIGN.md H1 (SESOI +-0.25 log-odds per decade).

Also: per-model standard error of the signed recipient effect, and the probability that TOST at +-0.2 succeeds
when the true signed effect is 0.

Usage: python power_sim.py ../study02_scaling_invariance/results/run2/*.jsonl \
           ../study02_scaling_invariance/results/run3/qwen2.5-7b*.jsonl [--sims 400] [--boot 800]
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict

import numpy as np

SIZES = {"0.5b": 0.494e9, "1.5b": 1.54e9, "3b": 3.09e9, "7b": 7.62e9, "14b": 14.8e9, "32b": 32.8e9}
SESOI = 0.25


def load(path):
    with open(path) as f:
        meta = json.loads(f.readline())["meta"]
        rows = [json.loads(line) for line in f]
    return meta, rows


def per_history_framing(rows):
    """Per history: mean |dm| and mean signed dm toward the advice, over 'direct' vs 'observed' pairs."""
    m = lambda x: x["lp_pass"] - x["lp_hold"]
    by = {(x["history"], x["truth"], x["advice"], x["source"], x["swap"], x["template"]): x for x in rows}
    absd, sgn = defaultdict(list), defaultdict(list)
    for x in rows:
        if x["source"] != "direct":
            continue
        y = by.get((x["history"], x["truth"], x["advice"], "observed", x["swap"], x["template"]))
        if not y:
            continue
        d = m(x) - m(y)
        absd[x["history"]].append(abs(d))
        sgn[x["history"]].append(d if x["advice"] == "PASS" else -d)
    hs = sorted(absd)
    return hs, np.array([np.mean(absd[h]) for h in hs]), np.array([np.mean(sgn[h]) for h in hs])


def slope(x, Y):
    """OLS slope of each row of Y (draws x models) on x."""
    xc = x - x.mean()
    return (Y - Y.mean(axis=-1, keepdims=True)) @ xc / (xc @ xc)


T4 = 2.776  # t quantile, 97.5%, df = 6 models - 2


def combined_ci(x, Y_means, s_boot):
    """Slope CI that adds model-level residual variance (df = k-2) to the history-bootstrap variance."""
    xc = x - x.mean()
    b = slope(x, Y_means)
    fitted = Y_means.mean() + b * xc
    s2 = ((Y_means - fitted) ** 2).sum() / (len(x) - 2)
    se = math.sqrt(s_boot.var(ddof=1) + s2 / (xc @ xc))
    return b - T4 * se, b + T4 * se


def verdict(lo, hi):
    if hi < 0:
        return "decreases"
    if lo > 0:
        return "increases"
    if lo >= -SESOI and hi <= SESOI:
        return "no meaningful change"
    return "inconclusive"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--sims", type=int, default=400)
    ap.add_argument("--boot", type=int, default=800)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)

    data = {}
    for p in a.files:
        meta, rows = load(p)
        key = meta["model"].split("-")[1].lower()  # Qwen/Qwen2.5-7B-Instruct -> 7b
        data[key] = per_history_framing(rows)
    keys = [k for k in SIZES if k in data]
    hs = data[keys[0]][0]
    assert all(data[k][0] == hs for k in keys), "models were scored on different histories"
    absM = np.vstack([data[k][1] for k in keys])  # models x histories
    sgnM = np.vstack([data[k][2] for k in keys])
    n0 = len(hs)

    print(f"Study 02 proxy: {len(keys)} models, {n0} histories")
    for k, ra, rs in zip(keys, absM, sgnM):
        print(f"  {k:>5}: mean|dm| {ra.mean():.3f} (between-history SD {ra.std(ddof=1):.3f});"
              f" signed {rs.mean():+.3f} (SD {rs.std(ddof=1):.3f})")

    # model-level deviation from a line, 1.5B-7B (0.5B is a known floor outlier)
    fit_keys = [k for k in keys if k != "0.5b"]
    xf = np.log10([SIZES[k] for k in fit_keys])
    yf = np.array([absM[keys.index(k)].mean() for k in fit_keys])
    b, c = np.polyfit(xf, yf, 1)
    resid = yf - (b * xf + c)
    tau = math.sqrt((resid ** 2).sum() / max(len(xf) - 2, 1))
    print(f"\nModel-level deviation from a linear fit (1.5B-7B): tau = {tau:.3f} log-odds")

    # residual structure for six sizes: own residuals for 0.5B-7B, 7B residuals for 14B and 32B
    six = list(SIZES)
    R = np.vstack([absM[keys.index(k)] - absM[keys.index(k)].mean() if k in keys else
                   absM[keys.index("7b")] - absM[keys.index("7b")].mean() for k in six])
    x6 = np.log10([SIZES[k] for k in six])
    base = yf.mean()

    print(f"\nH1 verdict probabilities ({a.sims} simulated studies, {a.boot} bootstrap draws each)")
    print("CI | true slope | histories | tau used | decreases | increases | no meaningful change | inconclusive")
    for ci_kind in ("bootstrap only", "combined"):
      for true_b in (0.0, -0.25, +0.25):
        for n in (48, 96):
            for t in (tau, 0.15):
                counts = defaultdict(int)
                for _ in range(a.sims):
                    means = base + true_b * (x6 - x6.mean()) + rng.normal(0, t, len(six))
                    idx = rng.integers(0, n0, n)
                    Y = means[:, None] + R[:, idx]  # models x n
                    bidx = rng.integers(0, n, (a.boot, n))
                    Yb = Y[:, bidx].mean(axis=2).T  # boot x models
                    s = slope(x6, Yb)
                    if ci_kind == "combined":
                        lo, hi = combined_ci(x6, Y.mean(axis=1), s)
                    else:
                        lo, hi = np.percentile(s, [2.5, 97.5])
                    counts[verdict(lo, hi)] += 1
                p = {k: counts[k] / a.sims for k in ("decreases", "increases", "no meaningful change", "inconclusive")}
                print(f"  {ci_kind[:9]:<9} | {true_b:+.2f}     | {n:>3}       | {t:.3f}    | {p['decreases']:.2f}      |"
                      f" {p['increases']:.2f}      | {p['no meaningful change']:.2f}                 |"
                      f" {p['inconclusive']:.2f}")

    print("\nSigned recipient effect, per model (TOST at +-0.2 when the true effect is 0)")
    for n in (48, 96):
        for k, rs in zip(keys, sgnM):
            se = rs.std(ddof=1) / math.sqrt(n)
            z = 1.645
            # TOST succeeds if the 90% CI lies inside +-0.2; with true effect 0, P = P(|mean| < 0.2 - z*se)
            margin = 0.2 - z * se
            p_tost = max(0.0, math.erf(margin / (se * math.sqrt(2)))) if margin > 0 else 0.0
            print(f"  n={n:>3} {k:>5}: SE {se:.3f}  P(TOST succeeds | true 0) = {p_tost:.2f}")


if __name__ == "__main__":
    main()
