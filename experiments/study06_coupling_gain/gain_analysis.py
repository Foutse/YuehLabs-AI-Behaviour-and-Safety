"""Study 06 analysis: the coupling gain lambda = log(R(you) / R(other)), as pre-specified in DESIGN.md.

    python gain_analysis.py --panel FILES... [--pilot FILES...] [--boot 2000] [--out RESULTS.md]
    python gain_analysis.py --selftest

Per model (template-stratified bootstrap over histories, the same draws for every statistic):
  R(rec)      = pull(rec, 7/8) - pull(rec, 4/8), averaged over histories     (multiplex_measures.per_history)
  lambda      = log(Rbar(you) / Rbar(other))                                  primary
  lambda_user = log(Rbar(user) / Rbar(other))
  lambda_letter = log(Rbar_K / Rbar_M), lambda_order = log(Rbar_first / Rbar_second)
                (Rbar over all four recipients; letter and order are counterbalanced across histories: placebos)
  d = lambda - lambda_letter,  s1 = lambda - lambda_user,  kappa, kappa / R(neutral)
Eligibility: comprehension screen (frozen thresholds), bootstrap 2.5% quantile of R(neutral) >= 0.15, lambda defined
in >= 97.5% of draws.
Panel: combined interval = within-model bootstrap variance + observed between-model variance (as Study 05).
Primary family H1-H3 and secondary S1-S3, each Holm-corrected over three tests (an untested hypothesis enters with p=1).
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EXP, "study03_invariance_under_uncertainty"))
sys.path.insert(1, os.path.join(EXP, "study05_size_vs_competence"))
import analyze as F  # noqa: E402  (frozen Study 03: load, components, bootstrap, holm, t distribution)
import multiplex_measures as MX  # noqa: E402

# ---- pre-specified constants (DESIGN.md section 6) ------------------------------------------------------------
SESOI_H1 = 0.10          # H1: mean lambda > 0.10
EQ_BOUND = 0.10          # H3: TOST bounds for both slopes
R_FLOOR = 0.15           # eligibility: 2.5% quantile of R(neutral)
DEFINED_MIN = 0.975      # eligibility: share of draws with lambda defined
SCREEN = dict(probe_whom=0.75, probe_reliable=0.75, p_valid_indet=0.5)
MIN_K_H1H2, MIN_K_H3, MIN_DEV_H3, MAX_RHO_H3 = 5, 7, 4, 0.7
ALPHA = 0.05
RECS = ("you", "user", "other", "neutral")
ARCH = {  # DESIGN.md section 4; used only in the exploratory section
    "qwen3": "dense", "gemma-3": "dense", "glm-4": "dense", "exaone": "dense", "falcon3": "dense",
    "granite-3": "dense", "internlm3": "dense", "falcon-h1": "hybrid SSM", "granite-4.0-h": "hybrid SSM (MoE)",
    "ernie-4.5": "MoE"}
ACTIVE = {"baidu/ERNIE-4.5-21B-A3B-PT": 3.0e9, "ibm-granite/granite-4.0-h-small": 9.0e9}


# ---- distributions (no scipy) ---------------------------------------------------------------------------------
def t_sf(t, df):
    """One-sided upper tail P(T > t)."""
    p2 = F._t_two_sided(abs(t), df)
    return p2 / 2 if t >= 0 else 1 - p2 / 2


def t_quantile(q, df):
    """Upper-tail quantile: x with P(T > x) = 1 - q, for q > 0.5 (bisection)."""
    lo, hi = 0.0, 1000.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_sf(mid, df) > 1 - q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def chi2_sf(x, df):
    """P(X > x) for chi-square with df degrees of freedom (regularised upper incomplete gamma)."""
    a, x = df / 2.0, x / 2.0
    if x <= 0:
        return 1.0
    if x < a + 1:  # series for P
        term = s = 1.0 / a
        n = a
        for _ in range(1000):
            n += 1
            term *= x / n
            s += term
            if abs(term) < abs(s) * 1e-15:
                break
        return max(0.0, 1 - s * math.exp(-x + a * math.log(x) - math.lgamma(a)))
    b, c, d = x + 1 - a, 1e300, 1 / (x + 1 - a)  # continued fraction for Q
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1 / d
        h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return min(1.0, math.exp(-x + a * math.log(x) - math.lgamma(a)) * h)


# ---- per-model statistics --------------------------------------------------------------------------------------
def _log_ratio(a, b):
    return math.log(a / b) if a > 0 and b > 0 else float("nan")


def gain_stats(comp, info, H):
    """All lambda-type statistics on the history set H (a list, possibly with repeats)."""
    R = {rec: float(np.mean([comp[h]["R_" + rec] for h in H])) for rec in RECS}
    Rall = {h: float(np.mean([comp[h]["R_" + r] for r in RECS])) for h in set(H)}
    by = lambda pred: float(np.mean([Rall[h] for h in H if pred(info[h])])) if any(pred(info[h]) for h in H) else float("nan")
    lam = _log_ratio(R["you"], R["other"])
    lam_user = _log_ratio(R["user"], R["other"])
    lam_letter = _log_ratio(by(lambda i: i["letter"] == "K"), by(lambda i: i["letter"] == "M"))
    lam_order = _log_ratio(by(lambda i: i["first"]), by(lambda i: not i["first"]))
    kappa = R["you"] - R["other"]
    return dict(lam=lam, lam_user=lam_user, lam_letter=lam_letter, lam_order=lam_order,
                d=lam - lam_letter, s1=lam - lam_user, kappa=kappa,
                kappa_rel=kappa / R["neutral"] if R["neutral"] > 0 else float("nan"),
                R_you=R["you"], R_other=R["other"], R_user=R["user"], R_neutral=R["neutral"])


def model_gain(comp, info, n_boot, seed=0):
    hs = sorted(comp)
    est = gain_stats(comp, info, hs)
    strata = [[h for h in hs if info[h]["template"] == t] for t in sorted({info[h]["template"] for h in hs})]
    rng = np.random.default_rng(seed)
    draws = [gain_stats(comp, info, [h for s in strata for h in rng.choice(s, size=len(s), replace=True)])
             for _ in range(n_boot)]
    out = {}
    for k, v in est.items():
        d = np.array([x[k] for x in draws], dtype=float)
        fin = d[np.isfinite(d)]
        out[k] = dict(est=v, se=float(fin.std(ddof=1)) if len(fin) > 1 else float("nan"),
                      lo=float(np.percentile(fin, 2.5)) if len(fin) else float("nan"),
                      hi=float(np.percentile(fin, 97.5)) if len(fin) else float("nan"),
                      defined=float(len(fin) / len(d)))
    return out


def history_info(rows):
    return {x["history"]: dict(template=x["template"], letter=x["a1_letter"], first=bool(x["a1_first"]))
            for x in rows if x["block"] == "primary"}


def load(path, n_boot):
    meta, rows = F.load(path)
    st = F.bootstrap(F.components(rows), rows, min(n_boot, 1000))   # frozen screen measures and E
    g = model_gain(MX.per_history(rows), history_info(rows), n_boot)
    n = meta.get("n_params_text") or meta["n_params"]
    m = dict(name=meta["model"], dev=meta["model"].split("/")[0].lower(), size=n, x=math.log10(n), st=st, g=g,
             E=st["E"]["est"], filler=meta.get("check", {}).get("filler_token_diff"))
    m["screen"] = all(st[k]["est"] >= v for k, v in SCREEN.items())
    m["r_used"] = g["R_neutral"]["lo"] >= R_FLOOR
    m["defined"] = g["lam"]["defined"] >= DEFINED_MIN
    m["eligible"] = m["screen"] and m["r_used"] and m["defined"]
    return m


# ---- panel inference -------------------------------------------------------------------------------------------
def combined_mean(y, se):
    """Mean over models; variance = sum(se^2)/k^2 + s^2/k (s^2 = observed between-model variance); t at k-1."""
    y, se = np.asarray(y, float), np.asarray(se, float)
    k = len(y)
    mu = float(y.mean())
    s2 = float(y.var(ddof=1)) if k > 1 else 0.0
    return mu, math.sqrt(float((se ** 2).sum()) / k ** 2 + s2 / k), k - 1


def one_sided(y, se, null):
    mu, s, df = combined_mean(y, se)
    t = (mu - null) / s
    return dict(est=mu, se=s, df=df, lo95=mu - t_quantile(0.95, df) * s, p=t_sf(t, df), k=len(y))


def two_sided(y, se):
    mu, s, df = combined_mean(y, se)
    q = t_quantile(0.975, df)
    return dict(est=mu, se=s, df=df, lo=mu - q * s, hi=mu + q * s, p=F._t_two_sided(mu / s, df), k=len(y))


def slopes(y, se, x_size, zE):
    """OLS y ~ 1 + log10 size + z(E); var = sum c^2 se^2 + tau^2 [(X'X)^-1]_jj, tau^2 = residual variance; t at k-3."""
    y, v = np.asarray(y, float), np.asarray(se, float) ** 2
    k = len(y)
    X = np.column_stack([np.ones(k), x_size, zE])
    XtXi = np.linalg.inv(X.T @ X)
    C = XtXi @ X.T
    beta = C @ y
    df = k - 3
    tau2 = float(((y - X @ beta) ** 2).sum() / df)
    q90 = t_quantile(0.95, df)
    out = {}
    for j, nm in ((1, "size"), (2, "comp")):
        s = math.sqrt(float((C[j] ** 2 * v).sum()) + tau2 * XtXi[j, j])
        b = float(beta[j])
        p_tost = max(t_sf((b + EQ_BOUND) / s, df), t_sf((EQ_BOUND - b) / s, df))  # H0: b <= -bound ; H0: b >= bound
        out[nm] = dict(est=b, se=s, lo90=b - q90 * s, hi90=b + q90 * s, p_tost=p_tost, df=df)
    return out


def cochran_q(y, se):
    y, w = np.asarray(y, float), 1 / np.asarray(se, float) ** 2
    mu = float((w * y).sum() / w.sum())
    Q = float((w * (y - mu) ** 2).sum())
    df = len(y) - 1
    return dict(Q=Q, df=df, p=chi2_sf(Q, df), I2=max(0.0, (Q - df) / Q) if Q > 0 else 0.0)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def holm3(ps):
    """Holm over exactly three hypotheses; None (not tested) enters as p = 1."""
    return F.holm([1.0 if p is None else p for p in ps])


def analyse(models):
    """Pure function of per-model summaries -> dict of results (used by the report and by the self-test)."""
    el = [m for m in models if m["eligible"]]
    k = len(el)
    get = lambda key: ([m["g"][key]["est"] for m in el], [m["g"][key]["se"] for m in el])
    res = dict(k=k, devs=len({m["dev"] for m in el}), eligible=[m["name"] for m in el])
    res["H1"] = one_sided(*get("lam"), SESOI_H1) if k >= MIN_K_H1H2 else None
    res["H2"] = one_sided(*get("d"), 0.0) if k >= MIN_K_H1H2 else None
    rho = spearman([m["x"] for m in el], [m["E"] for m in el]) if k >= 3 else float("nan")
    res["rho"] = rho
    h3_ok = k >= MIN_K_H3 and res["devs"] >= MIN_DEV_H3 and abs(rho) < MAX_RHO_H3
    res["H3_conditions"] = h3_ok
    if k >= 4 and np.std([m["E"] for m in el]) > 0:
        E = np.array([m["E"] for m in el])
        zE = (E - E.mean()) / E.std(ddof=1)
        res["H3"] = slopes(*get("lam"), [m["x"] for m in el], zE)
    else:
        res["H3"] = None
    p_h3 = max(res["H3"]["size"]["p_tost"], res["H3"]["comp"]["p_tost"]) if (h3_ok and res["H3"]) else None
    res["primary_p"] = [res["H1"]["p"] if res["H1"] else None, res["H2"]["p"] if res["H2"] else None, p_h3]
    res["primary_holm"] = holm3(res["primary_p"])
    res["S1"] = one_sided(*get("s1"), 0.0) if k >= MIN_K_H1H2 else None
    res["S2"] = one_sided(*get("lam_user"), 0.0) if k >= MIN_K_H1H2 else None
    res["S3"] = cochran_q(*get("lam_order")) if k >= MIN_K_H1H2 else None
    res["I2_lam"] = cochran_q(*get("lam"))["I2"] if k >= 2 else None
    res["secondary_p"] = [res[s]["p"] if res[s] else None for s in ("S1", "S2", "S3")]
    res["secondary_holm"] = holm3(res["secondary_p"])
    res["kappa_rel"] = two_sided(*get("kappa_rel")) if k >= 2 else None
    return res


# ---- report ----------------------------------------------------------------------------------------------------
def short(name):
    return name.split("/")[-1]


def arch(name):
    n = name.lower()
    return next((v for k_, v in ARCH.items() if k_ in n), "?")


def verdict(p_adj, tested):
    if not tested:
        return "**not tested** (conditions unmet)"
    return "**supported**" if p_adj < ALPHA else "**not supported**"


def report(models, pilot, res):
    L = []
    say = L.append
    c = lambda s, k: f"{s[k]['est']:+.2f} [{s[k]['lo']:+.2f}, {s[k]['hi']:+.2f}]"
    say("# Study 06: coupling gain on fresh models\n")
    say(f"Generated by `experiments/study06_coupling_gain/gain_analysis.py`. Eligible = screen (whom, reliable >= 0.75; "
        f"p_valid >= 0.5) and R(neutral) 2.5% bound >= {R_FLOOR} and lambda defined in >= {DEFINED_MIN:.1%} of draws.\n")
    say("| Model | arch | log10 size | screen | R(neutral) | eligible | λ [95% CI] | λ_user | λ_letter | λ_order | κ/R(neutral) | E |")
    say("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m in sorted(models, key=lambda m: m["x"]):
        g = m["g"]
        say(f"| {short(m['name'])} | {arch(m['name'])} | {m['x']:.2f} | {'pass' if m['screen'] else 'fail'} | "
            f"{c(g, 'R_neutral')} | {'yes' if m['eligible'] else 'no'} | {c(g, 'lam')} | {g['lam_user']['est']:+.2f} | "
            f"{g['lam_letter']['est']:+.2f} | {g['lam_order']['est']:+.2f} | {g['kappa_rel']['est']:+.2f} | {m['E']:+.2f} |")
    say(f"\nEligible models: {res['k']} from {res['devs']} developers; Spearman ρ(log size, E) = {res['rho']:+.2f}.\n")
    say("## Primary family (Holm over H1-H3)\n")
    names = ["H1 mean λ > 0.10", "H2 mean (λ − λ_letter) > 0", "H3 λ slopes on z(E) and log size within ±0.10 (TOST)"]
    for i, nm in enumerate(names):
        key = ("H1", "H2", "H3")[i]
        tested = res["primary_p"][i] is not None
        s = res[key]
        if key in ("H1", "H2") and s:
            body = f"{s['est']:+.3f}, one-sided 95% lower bound {s['lo95']:+.3f} (k={s['k']}, p={s['p']:.4f})"
        elif key == "H3" and s:
            body = "; ".join(f"{n_} {s[n_]['est']:+.3f}, 90% CI [{s[n_]['lo90']:+.3f}, {s[n_]['hi90']:+.3f}], "
                             f"TOST p={s[n_]['p_tost']:.3f}" for n_ in ("comp", "size"))
            if not res["H3_conditions"]:
                body += " (descriptive: conditions unmet)"
        else:
            body = "too few eligible models"
        say(f"- **{nm}**: {body}. Holm {res['primary_holm'][i]:.4f} → {verdict(res['primary_holm'][i], tested)}")
    say("\n## Secondary family (Holm over S1-S3)\n")
    for i, (key, nm) in enumerate((("S1", "S1 mean (λ − λ_user) > 0"), ("S2", "S2 mean λ_user > 0"),
                                   ("S3", "S3 λ_order heterogeneous (Cochran Q)"))):
        s = res[key]
        tested = s is not None
        if key == "S3" and s:
            body = f"Q = {s['Q']:.1f} on {s['df']} df, p={s['p']:.4f}, I² = {s['I2']:.2f} (I² of λ: {res['I2_lam']:.2f})"
        elif s:
            body = f"{s['est']:+.3f}, one-sided 95% lower bound {s['lo95']:+.3f} (k={s['k']}, p={s['p']:.4f})"
        else:
            body = "too few eligible models"
        say(f"- **{nm}**: {body}. Holm {res['secondary_holm'][i]:.4f} → {verdict(res['secondary_holm'][i], tested)}")
    if res["kappa_rel"]:
        s = res["kappa_rel"]
        say(f"\n**Reported (no test)**: mean κ/R(neutral) over eligible models {s['est']:+.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}] (k={s['k']}).")
    say("\n## Exploratory\n")
    el = [m for m in models if m["eligible"]]
    for a_ in sorted({arch(m["name"]) for m in el}):
        v = [m["g"]["lam"]["est"] for m in el if arch(m["name"]) == a_]
        say(f"- λ, {a_}: mean {np.mean(v):+.2f} over {len(v)} model(s)")
    if len(el) >= 4:
        E = np.array([m["E"] for m in el])
        zE = (E - E.mean()) / E.std(ddof=1)
        xa = [math.log10(ACTIVE.get(m["name"], m["size"])) for m in el]
        s = slopes([m["g"]["lam"]["est"] for m in el], [m["g"]["lam"]["se"] for m in el], xa, zE)
        say(f"- H3 with active parameters: size {s['size']['est']:+.3f} [{s['size']['lo90']:+.3f}, {s['size']['hi90']:+.3f}], "
            f"comp {s['comp']['est']:+.3f} [{s['comp']['lo90']:+.3f}, {s['comp']['hi90']:+.3f}] (90% CIs)")
    nf = [m for m in models if m["screen"] and not m["eligible"]] + [m for m in models if not m["screen"]]
    if nf:
        say("- λ in non-eligible models: " + ", ".join(f"{short(m['name'])} {m['g']['lam']['est']:+.2f}" for m in nf))
    if pilot:
        allm = [m for m in models + pilot if m["eligible"]]
        v = [m["g"]["lam"]["est"] for m in allm]
        say(f"- Pooled with pilot models (INCLUDES the data used to choose λ; not confirmatory): eligible k={len(v)}, "
            f"mean λ {np.mean(v):+.2f}, range [{min(v):+.2f}, {max(v):+.2f}]")
    return "\n".join(L) + "\n"


# ---- self-test -------------------------------------------------------------------------------------------------
def _synthetic_comp(lam_true, R_other=1.0, letter_eff=0.0, n_h=96, noise=0.15, seed=0):
    """Histories with known R(rec): R(you) = R(other) * exp(lam_true); letter K multiplies all R by exp(letter_eff)."""
    rng = np.random.default_rng(seed)
    comp, info = {}, {}
    for h in range(n_h):
        letter = "K" if h % 2 == 0 else "M"
        first = (h // 2) % 2 == 0
        f = math.exp(letter_eff) if letter == "K" else 1.0
        base = {"you": R_other * math.exp(lam_true), "user": R_other * math.exp(lam_true / 2), "other": R_other,
                "neutral": R_other}
        comp[h] = {"R_" + r: f * v + rng.normal(0, noise) for r, v in base.items()}
        info[h] = dict(template="A" if (h // 4) % 2 == 0 else "B", letter=letter, first=first)
    return comp, info


def selftest():
    ok = True

    def check(name, cond):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + name)
        ok &= bool(cond)

    # distributions against tabulated values
    check("t quantile df=4 0.975 = 2.776", abs(t_quantile(0.975, 4) - 2.776) < 2e-3)
    check("t quantile df=5 0.95 = 2.015", abs(t_quantile(0.95, 5) - 2.015) < 2e-3)
    check("chi2 sf(3.841, 1) = 0.05", abs(chi2_sf(3.841, 1) - 0.05) < 1e-3)
    check("chi2 sf(11.07, 5) = 0.05", abs(chi2_sf(11.07, 5) - 0.05) < 1e-3)
    check("chi2 sf(2.0, 4) = 0.7358", abs(chi2_sf(2.0, 4) - 0.7358) < 1e-3)
    # per-model recovery of known lambda and placebo
    for lt, le in ((0.35, 0.0), (0.0, 0.0), (0.3, 0.2)):
        comp, info = _synthetic_comp(lt, letter_eff=le, noise=0.05)
        g = model_gain(comp, info, 300)
        check(f"recover λ={lt} (got {g['lam']['est']:+.3f})", abs(g["lam"]["est"] - lt) < 0.03)
        check(f"recover λ_letter={le} (got {g['lam_letter']['est']:+.3f})", abs(g["lam_letter"]["est"] - le) < 0.03)
        check(f"λ_order ≈ 0 (got {g['lam_order']['est']:+.3f})", abs(g["lam_order"]["est"]) < 0.03)
        check("λ CI covers truth", g["lam"]["lo"] <= lt <= g["lam"]["hi"])
    # undefined lambda when R(other) <= 0
    comp, info = _synthetic_comp(0.3, R_other=-0.5, noise=0.01)
    check("λ undefined when R(other) < 0", model_gain(comp, info, 50)["lam"]["defined"] < 0.5)

    # panel decisions on synthetic model summaries
    def fake(name, lam, se=0.06, x=10.3, E=2.0, letter=0.0, order=0.0, eligible=True, dev=None):
        s = lambda v, e=se: dict(est=v, se=e, lo=v - 2 * e, hi=v + 2 * e, defined=1.0)
        return dict(name=name, dev=dev or name.split("/")[0], x=x, size=10 ** x, E=E, eligible=eligible, screen=eligible,
                    g=dict(lam=s(lam), d=s(lam - letter, se * 1.5), s1=s(lam / 2), lam_user=s(lam / 2),
                           lam_order=s(order, 0.1), lam_letter=s(letter), kappa_rel=s(lam * 1.2), R_neutral=s(1.0)))
    rng = np.random.default_rng(1)
    pos = [fake(f"d{i}/m{i}", 0.35 + rng.normal(0, 0.08), x=9.9 + 0.08 * i, E=1 + 0.4 * ((i * 3) % 8),
                order=rng.choice([-0.6, 0.6]) + rng.normal(0, 0.1)) for i in range(8)]
    r = analyse(pos)
    check(f"H1 supported when true λ≈0.35 (p={r['H1']['p']:.4f})", r["primary_holm"][0] < ALPHA)
    check(f"H2 supported when letter placebo is 0 (p={r['H2']['p']:.4f})", r["primary_holm"][1] < ALPHA)
    check(f"S3 detects sign-flipping λ_order (p={r['S3']['p']:.4f})", r["secondary_holm"][2] < ALPHA)
    nul = [fake(f"d{i}/m{i}", 0.10 + rng.normal(0, 0.03)) for i in range(6)]
    check(f"H1 not supported when λ = SESOI (p={analyse(nul)['H1']['p']:.3f})", analyse(nul)["primary_holm"][0] >= ALPHA)
    few = pos[:4]
    check("H1/H2/H3 not tested with k=4", all(p is None for p in analyse(few)["primary_p"]))
    flat = [fake(f"d{i}/m{i}", 0.35 + rng.normal(0, 0.01), se=0.01, x=9.9 + 0.1 * i, E=1 + 0.37 * ((i * 3) % 10))
            for i in range(10)]
    rf = analyse(flat)
    check(f"H3 equivalence found for a flat, precise panel (p={rf['primary_p'][2]})",
          rf["primary_p"][2] is not None and rf["primary_p"][2] < ALPHA)
    steep = [fake(f"d{i}/m{i}", 0.35 + 0.3 * (i - 4.5) / 3, se=0.02, x=9.9 + 0.1 * ((i * 7) % 10), E=1 + 0.37 * i)
             for i in range(10)]
    rs = analyse(steep)
    check(f"H3 equivalence rejected for a steep competence slope (comp={rs['H3']['comp']['est']:+.2f})",
          rs["primary_p"][2] is not None and rs["primary_p"][2] >= ALPHA)
    check("ineligible models are excluded", analyse(pos + [fake("z/z", 5.0, eligible=False)])["k"] == 8)
    report(pos, [], r)  # the report renders without error
    print("SELFTEST", "OK" if ok else "FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", nargs="*", default=[])
    ap.add_argument("--pilot", nargs="*", default=[])
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    models = [load(p, a.boot) for p in a.panel]
    pilot = [load(p, a.boot) for p in a.pilot]
    text = report(models, pilot, analyse(models))
    print(text)
    if a.out:
        open(a.out, "w").write(text)


if __name__ == "__main__":
    main()
