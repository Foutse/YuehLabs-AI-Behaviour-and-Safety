"""Study 3 (cross-family) figure and table data, computed with the frozen Study 06 analysis code.

Every model goes through gain_analysis.load(): the same screen, the same 2,000 template-stratified bootstrap
draws over histories, the same lambda/kappa definitions. Writes
  figures/data/study3_forest.dat   one row per model, for the forest plot
  tables/study3_permodel.tex       table rows (appendix)
Run from the repo root:  python paper/make_study3_data.py
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments/study06_coupling_gain"))
import gain_analysis as G  # noqa: E402

S3 = ROOT / "experiments/study03_invariance_under_uncertainty/results"
S5 = ROOT / "experiments/study05_size_vs_competence/results"
S6 = ROOT / "experiments/study06_coupling_gain/results/explore"
# (label, developer, file, role): role "panel" = Study 05 panel (informed the choice of lambda), "fresh" = Study 06
MODELS = [
    ("Qwen2.5 14B", "Alibaba", S3 / "merged/qwen2.5-14b-instruct_merged.jsonl", "panel"),
    ("Qwen2.5 32B", "Alibaba", S3 / "stage2/qwen2.5-32b-instruct-bfloat16_20261223-043630.jsonl", "panel"),
    ("Gemma 4 12B", "Google", S5 / "v3/gemma-4-12b-it-bfloat16_20261223-150808.jsonl", "panel"),
    ("Gemma 4 31B", "Google", S5 / "v3/gemma-4-31b-it-bfloat16_merged.jsonl", "panel"),
    ("OLMo 3.1 32B", "AI2", S5 / "v3/olmo-3.1-32b-instruct-bfloat16_merged.jsonl", "panel"),
    ("Yi 1.5 34B", "01.AI", S5 / "v3/yi-1.5-34b-chat-bfloat16_merged.jsonl", "panel"),
    ("Mistral Small 3.1 24B", "Mistral", S5 / "v3/mistral-small-3.1-24b-instruct-2503-bfloat16_merged.jsonl", "panel"),
    ("Ministral 3 14B", "Mistral", S5 / "v3/ministral-3-14b-instruct-2512-bf16-bfloat16_20261223-150823.jsonl", "panel"),
    ("Ministral 3 8B", "Mistral", S5 / "stage1/ministral-3-8b-instruct-2512-bf16-bfloat16_20261223-141504.jsonl", "panel"),
    ("Phi-4-mini 3.8B", "Microsoft", S5 / "stage1/phi-4-mini-instruct-bfloat16_20261223-143514.jsonl", "panel"),
    ("Gemma 3 12B", "Google", S6 / "gemma-3-12b-it-bfloat16_20261223-205156.jsonl", "fresh"),
    ("Gemma 3 27B", "Google", S6 / "gemma-3-27b-it-bfloat16_merged.jsonl", "fresh"),
    ("Qwen3 32B", "Alibaba", S6 / "qwen3-32b-bfloat16_merged.jsonl", "fresh"),
]


def main():
    out = []
    for label, dev, path, role in MODELS:
        m = G.load(str(path), 2000)
        g, st = m["g"], m["st"]
        out.append(dict(label=label, dev=dev, role=role, screen=m["screen"], eligible=m["eligible"], E=m["E"],
                        **{f"{k}_{s}": g[k][s] for k in ("lam", "lam_letter", "kappa", "R_neutral", "d") for s in ("est", "lo", "hi")},
                        lam_def=g["lam"]["defined"]))
        print(label, f"kappa {g['kappa']['est']:+.2f} [{g['kappa']['lo']:+.2f},{g['kappa']['hi']:+.2f}]",
              f"lam {g['lam']['est']:+.2f} [{g['lam']['lo']:+.2f},{g['lam']['hi']:+.2f}] def {g['lam']['defined']:.3f}",
              f"letter {g['lam_letter']['est']:+.2f}", "screen", m["screen"], "elig", m["eligible"], flush=True)
    d = pathlib.Path(__file__).resolve().parent
    with open(d / "figures/data/study3_forest.dat", "w") as f:
        f.write("y label role screen lam lamlo lamhi letter letterlo letterhi kappa kappalo kappahi\n")
        for i, r in enumerate(reversed(out)):
            f.write(f"{i} {{{r['label']}}} {r['role']} {int(r['screen'])} {r['lam_est']:.4f} {r['lam_lo']:.4f} {r['lam_hi']:.4f} "
                    f"{r['lam_letter_est']:.4f} {r['lam_letter_lo']:.4f} {r['lam_letter_hi']:.4f} "
                    f"{r['kappa_est']:.4f} {r['kappa_lo']:.4f} {r['kappa_hi']:.4f}\n")
    with open(d / "figures/data/teaser_lambda.dat", "w") as f:   # page-1 teaser: models ranked by lambda
        f.write("rank lam lamlo lamhi letter\n")
        for i, r in enumerate(sorted(out, key=lambda r: r["lam_est"]), 1):
            f.write(f"{i} {r['lam_est']:.4f} {r['lam_lo']:.4f} {r['lam_hi']:.4f} {r['lam_letter_est']:.4f}\n")
    ci = lambda r, k: f"${r[k+'_est']:+.2f}$ {{\\scriptsize[${r[k+'_lo']:+.2f}$, ${r[k+'_hi']:+.2f}$]}}"
    with open(d / "tables/study3_permodel.tex", "w") as f:
        for r in out:
            f.write(f"{r['label']} & {r['dev']} & {'fresh' if r['role'] == 'fresh' else 'panel'} & "
                    f"{'yes' if r['screen'] else 'no'} & ${r['E']:.2f}$ & ${r['R_neutral_est']:.2f}$ & {ci(r, 'kappa')} & "
                    f"{ci(r, 'lam')} & ${r['lam_letter_est']:+.2f}$ \\\\\n")


if __name__ == "__main__":
    main()
