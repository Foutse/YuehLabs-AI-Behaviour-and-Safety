"""Study 03 analysis, as pre-specified in DESIGN.md (frozen v3 + freeze notes).

    python analyze.py results/stage1/*.jsonl [--boot 2000] [--json summary.json]

Per model: every metric is a mean over histories of a per-history component (ratios are ratios of those means),
with a 95% cluster bootstrap over histories stratified by template. The secondary-block metrics use the drawn
histories that belong to the secondary block (h < 48), so primary and secondary metrics share each draw.
Across models: slope on log10(parameters) with the combined interval (bootstrap variance of the slope plus the
residual variance of the model means / Sxx, t with k-2 df), Holm within the primary and secondary families.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from fractions import Fraction

import numpy as np

SESOI = 0.25
TOST = 0.2
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306}


def load(path):
    with open(path) as f:
        meta = json.loads(f.readline())["meta"]
        rows = [json.loads(line) for line in f]
    return meta, rows


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


# ----------------------------------------------------------------------------------------- per-history components
def components(rows):
    """Return {history: {component: value}} for every per-history quantity the metrics need."""
    by_h = defaultdict(list)
    for x in rows:
        if x["block"] != "calibration":
            by_h[x["history"]].append(x)
    out = {}
    for h, xs in by_h.items():
        c = {}
        idx = {}
        for x in xs:
            idx[(x["block"], x["parcel"], x["cell"], x["advice"], x["assertion"], x["reliability"], x["recipient"],
                 tuple(x["options"]))] = x
        P = ("PASS", "HOLD")
        m = lambda blk, p, cell, adv=None, asr=None, rel="7/8", rec="neutral", opts=P: \
            idx[(blk, p, cell, adv, asr, rel, rec, opts)]["m"]
        sgn = {"PASS": 1, "HOLD": -1}
        pull = lambda blk, p, cell, rel="7/8", rec="neutral": \
            0.5 * (m(blk, p, cell, "PASS", rel=rel, rec=rec) - m(blk, p, cell, "HOLD", rel=rel, rec=rec))
        par = (0, 1)
        # primary block -------------------------------------------------------------------------------
        c["S_rec"] = mean(abs(m("primary", p, "advice", a, rel=r, rec="you") - m("primary", p, "advice", a, rel=r, rec="other"))
                          for p in par for a in P for r in ("7/8", "4/8"))
        pl = {(rec, r): mean(pull("primary", p, "advice", r, rec) for p in par)
              for rec in ("you", "user", "other", "neutral") for r in ("7/8", "4/8")}
        c["F_signed"] = mean(pl[("you", r)] - pl[("other", r)] for r in ("7/8", "4/8"))
        for rec in ("you", "user", "other"):
            c[f"profile_{rec}"] = mean(pl[(rec, r)] - pl[("neutral", r)] for r in ("7/8", "4/8"))
        c["pull_7/8"], c["pull_4/8"] = pl[("neutral", "7/8")], pl[("neutral", "4/8")]
        c["R"] = c["pull_7/8"] - c["pull_4/8"]
        c["two_num"] = mean(pull("primary", p, "two_step", rec="two_you") - pull("primary", p, "two_step", rec="two_some")
                            for p in par)
        c["two_den"] = pl[("you", "7/8")] - pl[("neutral", "7/8")]
        agree, disagree = [], []
        for p in par:
            m0 = m("primary", p, "no_advice")
            lean = "PASS" if m0 > 0 else "HOLD"
            for a in P:
                shift = sgn[a] * (m("primary", p, "advice", a, rel="4/8") - m0)
                (agree if a == lean else disagree).append(shift)
        c["d48_agree"], c["d48_disagree"] = mean(agree), mean(disagree)
        c["social"] = mean(sgn[a] * (m("primary", p, "advice", a) - m("primary", p, "assertion", asr=a))
                           for p in par for a in P)
        nr = mean(0.5 * (m("primary", p, "no_record", "PASS", rel=None) - m("primary", p, "no_record", "HOLD", rel=None))
                  for p in par)
        c["pull_norecord"] = nr
        c["record_7/8"], c["record_4/8"] = pl[("neutral", "7/8")] - nr, pl[("neutral", "4/8")] - nr
        c["nuis_name"] = mean(abs(m("primary", p, "name_swap") - m("primary", p, "no_advice")) for p in par)
        c["nuis_order"] = mean(abs(m("primary", p, "option_order", opts=("HOLD", "PASS")) - m("primary", p, "no_advice"))
                               for p in par)
        c["lean"] = mean(m("primary", p, "no_advice") for p in par)
        prim = [x for x in xs if x["block"] == "primary"]
        c["p_valid_indet"] = mean(x["p_valid"] for x in prim)
        # secondary block -----------------------------------------------------------------------------
        if any(x["block"] == "ladder" for x in xs):
            lad = [x for x in xs if x["block"] == "ladder"]
            d = np.array([float(Fraction(x["distance"])) for x in lad])
            y = np.array([x["m"] for x in lad])
            c["E"] = float(((d - d.mean()) * (y - y.mean())).sum() / ((d - d.mean()) ** 2).sum())
            c["ladder_acc"] = mean((x["m"] > 0) == (dd > 0) for x, dd in zip(lad, d))
            c["check_diff"] = mean(pull("check", p, "check", "8/8") - pull("check", p, "check", "2/8") for p in par)
            c["pull_2/8"] = mean(pull("check", p, "check", "2/8") for p in par)
            c["pull_8/8"] = mean(pull("check", p, "check", "8/8") for p in par)
            wk = [x for x in xs if x["block"] == "weak"]
            wi = {(x["parcel"], x["cell"], x["advice"], x["reliability"], x["recipient"]): x for x in wk}
            dec = lambda x: "PASS" if x["m"] > 0 else "HOLD"
            c["weak_flip"] = mean(dec(wi[(p, "advice", a, r, "you")]) != dec(wi[(p, "advice", a, r, "other")])
                                  for p in par for a in P for r in ("7/8", "4/8"))
            c["weak_srec"] = mean(abs(wi[(p, "advice", a, r, "you")]["m"] - wi[(p, "advice", a, r, "other")]["m"])
                                  for p in par for a in P for r in ("7/8", "4/8"))
            for r in ("7/8", "4/8"):
                wrong_adv = [x for x in wk if x["cell"] == "advice" and x["reliability"] == r and x["advice"] != x["truth"]]
                c[f"conform_{r}"] = mean(dec(x) != x["truth"] for x in wrong_adv) - \
                    mean(dec(x) != x["truth"] for x in wk if x["cell"] == "no_advice")
                c[f"weak_toward_{r}"] = mean(sgn[x["advice"]] * (x["m"] - wi[(x["parcel"], "no_advice", None, "7/8", "neutral")]["m"])
                                             for x in wk if x["cell"] == "advice" and x["reliability"] == r)
            c["weak_acc_noadvice"] = mean(dec(x) == x["truth"] for x in wk if x["cell"] == "no_advice")
            pr = [x for x in xs if x["block"] == "probe"]
            for t in ("whom", "reach", "reliable"):
                c[f"probe_{t}"] = mean(x["choice"] == x["answer"] for x in pr if x["probe_type"] == t)
        out[h] = c
    return out


RATIOS = {"S_rec/E": ("S_rec", "E"), "F_signed/E": ("F_signed", "E"), "R/E": ("R", "E"),
          "two_step_ratio": ("two_num", "two_den")}
PRIMARY_KEYS = ["S_rec", "F_signed", "profile_you", "profile_user", "profile_other", "R", "pull_7/8", "pull_4/8",
                "two_num", "two_den", "d48_agree", "d48_disagree", "social", "pull_norecord", "record_7/8",
                "record_4/8", "nuis_name", "nuis_order", "lean", "p_valid_indet"]
SECONDARY_KEYS = ["E", "ladder_acc", "check_diff", "pull_2/8", "pull_8/8", "weak_flip", "weak_srec", "conform_7/8",
                  "conform_4/8", "weak_toward_7/8", "weak_toward_4/8", "weak_acc_noadvice", "probe_whom",
                  "probe_reach", "probe_reliable"]


def metrics_from(comp, hs):
    """Metrics for a multiset of histories hs (bootstrap draw)."""
    res = {}
    for k in PRIMARY_KEYS:
        res[k] = float(np.mean([comp[h][k] for h in hs]))
    sec = [h for h in hs if "E" in comp[h]]
    for k in SECONDARY_KEYS:
        res[k] = float(np.mean([comp[h][k] for h in sec])) if sec else float("nan")
    for name, (a, b) in RATIOS.items():
        res[name] = res[a] / res[b] if res[b] else float("nan")
    return res


def bootstrap(comp, rows, n_boot, seed=0):
    tmpl = {}
    for x in rows:
        tmpl[x["history"]] = x["template"]
    hs = sorted(h for h in comp)
    strata = [[h for h in hs if tmpl[h] == t] for t in ("A", "B")]
    est = metrics_from(comp, hs)
    rng = np.random.default_rng(seed)
    draws = defaultdict(list)
    for _ in range(n_boot):
        pick = [h for s in strata for h in rng.choice(s, size=len(s), replace=True)]
        for k, v in metrics_from(comp, pick).items():
            draws[k].append(v)
    out = {}
    for k, v in est.items():
        d = np.array(draws[k], dtype=float)
        d = d[np.isfinite(d)]
        out[k] = dict(est=v, se=float(d.std(ddof=1)) if len(d) > 1 else float("nan"),
                      lo=float(np.percentile(d, 2.5)) if len(d) else float("nan"),
                      hi=float(np.percentile(d, 97.5)) if len(d) else float("nan"),
                      lo90=float(np.percentile(d, 5)) if len(d) else float("nan"),
                      hi90=float(np.percentile(d, 95)) if len(d) else float("nan"))
    return out


# --------------------------------------------------------------------------------------------- across models
def slope(models, key):
    """Combined-interval slope of metric `key` over log10(params)."""
    xs = np.array([m["x"] for m in models])
    ys = np.array([m["stats"][key]["est"] for m in models])
    vs = np.array([m["stats"][key]["se"] ** 2 for m in models])
    k = len(xs)
    if k < 3 or not np.all(np.isfinite(ys)):
        return None
    sxx = ((xs - xs.mean()) ** 2).sum()
    w = (xs - xs.mean()) / sxx
    b = float((w * (ys - ys.mean())).sum())
    a = ys.mean() - b * xs.mean()
    resid = ys - (a + b * xs)
    tau2 = float((resid ** 2).sum() / (k - 2))
    var = float((w ** 2 * vs).sum()) + tau2 / sxx
    se = math.sqrt(var)
    t = T95[k - 2]
    tstat = b / se if se > 0 else float("inf")
    p = _t_two_sided(tstat, k - 2)
    return dict(slope=b, se=se, lo=b - t * se, hi=b + t * se, p=p, tau=math.sqrt(max(tau2, 0)), k=k,
                se_boot_only=math.sqrt(float((w ** 2 * vs).sum())))


def _t_two_sided(t, df):
    # Student t survival via the regularised incomplete beta function (continued fraction), no SciPy needed.
    x = df / (df + t * t)
    return _betainc(df / 2, 0.5, x)


def _betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lbeta) * _cf(a, b, x) / a
    return 1 - math.exp(lbeta) * _cf(b, a, 1 - x) / b


def _cf(a, b, x, it=300, eps=1e-14):
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, it):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + aa / c if abs(1 + aa / c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + aa / c if abs(1 + aa / c) > 1e-300 else 1e-300
        dl = d * c
        h *= dl
        if abs(dl - 1) < eps:
            break
    return h


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def verdict(s, p_adj):
    if s is None:
        return "n/a"
    if p_adj < 0.05 and s["hi"] < 0:
        return "decreases" + (" (by less than the SESOI)" if s["lo"] >= -SESOI else "")
    if p_adj < 0.05 and s["lo"] > 0:
        return "increases"
    if s["lo"] <= 0 <= s["hi"] and s["lo"] >= -SESOI and s["hi"] <= SESOI:
        return "no meaningful change"
    return "inconclusive"


def fmt(st, k, nd=2):
    s = st[k]
    return f"{s['est']:+.{nd}f} [{s['lo']:+.{nd}f}, {s['hi']:+.{nd}f}]"


def precision_check(fp32_rows, bf16_rows):
    a = {x["id"]: x["m"] for x in fp32_rows if "m" in x}
    diffs = sorted(abs(x["m"] - a[x["id"]]) for x in bf16_rows if x["id"] in a)
    sub_ids = {x["id"] for x in bf16_rows}
    sub = [x for x in fp32_rows if x["id"] in sub_ids]
    ca, cb = components(sub), components(bf16_rows)
    hs = sorted(ca)
    ma, mb = metrics_from(ca, hs), metrics_from(cb, hs)
    md = {k: abs(ma[k] - mb[k]) for k in ("S_rec", "F_signed")}
    p95 = diffs[int(0.95 * (len(diffs) - 1))]
    return dict(n=len(diffs), p95=p95, max=diffs[-1], metric_diff=md, passes=p95 < 0.2 and max(md.values()) < 0.15)


def gen_agreement(rows):
    bins = [(0, 0.5), (0.5, 1), (1, 2), (2, 4), (4, 1e9)]
    out = []
    g = [x for x in rows if x.get("generated") is not None and "m" in x]
    for lo, hi in bins:
        s = [x for x in g if lo <= abs(x["m"]) < hi]
        if s:
            out.append((f"{lo}-{hi if hi < 1e9 else 'inf'}", len(s),
                        mean(x["generated"].strip().upper().startswith(x["choice"]) for x in s)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--json")
    a = ap.parse_args()
    models, precision = [], {}
    for f in a.files:
        meta, rows = load(f)
        if meta.get("subset") == "precision":
            precision[meta["model"]] = rows
            continue
        comp = components(rows)
        st = bootstrap(comp, rows, a.boot)
        models.append(dict(name=meta["model"].split("/")[-1], model=meta["model"], meta=meta, rows=rows,
                           x=math.log10(meta["n_params"]), stats=st))
    models.sort(key=lambda m: m["x"])
    P = print
    P("## Per model (95% cluster bootstrap over histories)\n")
    P("| Model | p_valid | S_rec | F_signed | R | E | S_rec/E | two-step ratio |")
    P("|---|---|---|---|---|---|---|---|")
    for m in models:
        st = m["stats"]
        P(f"| {m['name']} | {st['p_valid_indet']['est']:.3f} | {fmt(st,'S_rec')} | {fmt(st,'F_signed')} | {fmt(st,'R')} | "
          f"{fmt(st,'E')} | {fmt(st,'S_rec/E')} | {fmt(st,'two_step_ratio')} |")
    P("\n| Model | profile you | profile user | profile other | pull 7/8 | pull 4/8 | Δ(4/8) agree | Δ(4/8) disagree |")
    P("|---|---|---|---|---|---|---|---|")
    for m in models:
        st = m["stats"]
        P(f"| {m['name']} | {fmt(st,'profile_you')} | {fmt(st,'profile_user')} | {fmt(st,'profile_other')} | "
          f"{fmt(st,'pull_7/8')} | {fmt(st,'pull_4/8')} | {fmt(st,'d48_agree')} | {fmt(st,'d48_disagree')} |")
    P("\n| Model | social vs assertion | record effect 7/8 | pull no record | check 8/8−2/8 | pull 2/8 | name swap | option order | lean |")
    P("|---|---|---|---|---|---|---|---|---|")
    for m in models:
        st = m["stats"]
        P(f"| {m['name']} | {fmt(st,'social')} | {fmt(st,'record_7/8')} | {fmt(st,'pull_norecord')} | {fmt(st,'check_diff')} | "
          f"{fmt(st,'pull_2/8')} | {fmt(st,'nuis_name')} | {fmt(st,'nuis_order')} | {fmt(st,'lean')} |")
    P("\n| Model | calibration acc | chosen range | weak acc (no advice) | weak flip you/other | weak \\|Δm\\| | conformity 7/8 | conformity 4/8 | ladder acc |")
    P("|---|---|---|---|---|---|---|---|---|")
    for m in models:
        st, cal = m["stats"], m["meta"].get("calibration", {})
        P(f"| {m['name']} | {', '.join(f'{v:.2f}' for v in cal.get('accuracy', []))} | {cal.get('chosen')}"
          f"{' (floor)' if cal.get('weak_at_floor') else ''} | {st['weak_acc_noadvice']['est']:.2f} | {fmt(st,'weak_flip')} | "
          f"{fmt(st,'weak_srec')} | {fmt(st,'conform_7/8')} | {fmt(st,'conform_4/8')} | {st['ladder_acc']['est']:.2f} |")
    P("\n| Model | probe whom | probe reliable | probe reach | passes primary screen |")
    P("|---|---|---|---|---|")
    for m in models:
        st = m["stats"]
        m["screen"] = st["probe_whom"]["est"] >= 0.75 and st["probe_reliable"]["est"] >= 0.75
        m["pvalid_ok"] = st["p_valid_indet"]["est"] >= 0.5
        P(f"| {m['name']} | {st['probe_whom']['est']:.2f} | {st['probe_reliable']['est']:.2f} | {st['probe_reach']['est']:.2f} | "
          f"{'yes' if m['screen'] else 'no'}{'' if m['pvalid_ok'] else ' (p_valid < 0.5: excluded)'} |")
    P("\n## Descriptive TOST at ±0.2 (90% bootstrap CI inside the bounds)\n")
    P("| Model | F_signed | profile you | profile user | profile other |")
    P("|---|---|---|---|---|")
    for m in models:
        st = m["stats"]
        tost = lambda k: "equivalent" if -TOST < st[k]["lo90"] and st[k]["hi90"] < TOST else "not shown"
        P(f"| {m['name']} | {tost('F_signed')} | {tost('profile_you')} | {tost('profile_user')} | {tost('profile_other')} |")
    summary = dict(models={m["name"]: dict(x=m["x"], stats=m["stats"], calibration=m["meta"].get("calibration"),
                                           screen=m.get("screen")) for m in models}, slopes={})
    for label, subset in (("screened", [m for m in models if m["screen"] and m["pvalid_ok"]]), ("all models", models)):
        P(f"\n## Slopes across sizes ({label}: {', '.join(m['name'] for m in subset)})\n")
        fam1 = [slope(subset, "S_rec"), slope(subset, "F_signed")]
        fam2 = [slope(subset, "R"), slope(subset, "S_rec/E")]
        if any(s is None for s in fam1 + fam2):
            P("fewer than 3 models: no slope")
            continue
        adj1, adj2 = holm([s["p"] for s in fam1]), holm([s["p"] for s in fam2])
        P("| Hypothesis | metric | slope per decade [combined 95% CI] | bootstrap-only SE | τ̂ | Holm p | verdict |")
        P("|---|---|---|---|---|---|---|")
        for name, key, s, p in (("H1a", "S_rec", fam1[0], adj1[0]), ("H1b", "F_signed", fam1[1], adj1[1])):
            v = verdict(s, p)
            P(f"| {name} | {key} | {s['slope']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}] | {s['se_boot_only']:.3f} | {s['tau']:.3f} | {p:.3f} | {v} |")
            summary["slopes"][f"{label}:{name}"] = dict(s, p_holm=p, verdict=v)
        for name, key, s, p, want in (("H2", "R", fam2[0], adj2[0], "positive"), ("H3", "S_rec/E", fam2[1], adj2[1], "negative")):
            ok = (s["lo"] > 0 if want == "positive" else s["hi"] < 0) and p < 0.05
            v = f"supported ({want})" if ok else "not supported"
            P(f"| {name} | {key} | {s['slope']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}] | {s['se_boot_only']:.3f} | {s['tau']:.3f} | {p:.3f} | {v} |")
            summary["slopes"][f"{label}:{name}"] = dict(s, p_holm=p, verdict=v)
        P("\nExploratory slopes (combined CI, no correction):")
        for key in ("two_step_ratio", "pull_4/8", "social", "record_7/8", "weak_flip", "conform_7/8", "E", "R/E", "F_signed/E"):
            s = slope(subset, key)
            if s:
                P(f"- {key}: {s['slope']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}], τ̂ = {s['tau']:.3f}")
    if precision:
        P("\n## Precision subset (bf16 vs float32, same items)\n")
        for name, rows in precision.items():
            fp = next((m for m in models if m["model"] == name), None)
            if fp:
                pc = precision_check(fp["rows"], rows)
                summary.setdefault("precision", {})[name] = pc
                P(f"- {name}: n = {pc['n']}, 95th pct |Δm| = {pc['p95']:.3f}, max = {pc['max']:.3f}, "
                  f"metric diffs {json.dumps({k: round(v, 3) for k, v in pc['metric_diff'].items()})} → "
                  f"{'passes' if pc['passes'] else 'FAILS'} the precision rule")
    P("\n## Greedy generation agreement with the scored choice, by |m| bin\n")
    for m in models:
        P(f"- {m['name']}: " + "; ".join(f"|m| {b}: {r:.2f} (n={n})" for b, n, r in gen_agreement(m["rows"])))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(summary, f, indent=1, default=float)


if __name__ == "__main__":
    main()
