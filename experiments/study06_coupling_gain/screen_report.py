"""Study 06 stage 1 (amendment 1): apply the frozen comprehension screen to --subset screen result files.

Screen (DESIGN.md section 5, unchanged): probe_whom >= 0.75, probe_reliable >= 0.75, p_valid_indet >= 0.5.
Definitions are those of study03 analyze.py: probe accuracy = mean(choice == answer) over probe rows of that type;
p_valid_indet = mean p_valid over primary rows (here the fixed precision subset, histories h % 6 == 0).
Only screen measures are computed; no hypothesis measure is touched.

    python screen_report.py results/stage1/*.jsonl [--out RESULTS_stage1.md]
"""
import argparse
import json
import pathlib

TH = dict(probe_whom=0.75, probe_reliable=0.75, p_valid_indet=0.5)


def screen(path):
    lines = [json.loads(x) for x in open(path)]
    meta, rows = lines[0]["meta"], lines[1:]
    assert meta["subset"] == "screen", path
    mean = lambda v: sum(v) / len(v) if v else float("nan")
    out = dict(model=meta["model"], n=len(rows))
    for t in ("whom", "reliable", "reach"):
        out[f"probe_{t}"] = mean([x["choice"] == x["answer"] for x in rows if x["block"] == "probe" and x["probe_type"] == t])
    out["p_valid_indet"] = mean([x["p_valid"] for x in rows if x["block"] == "primary"])
    gen = [x for x in rows if x.get("generated") is not None]
    out["gen_agree"] = mean([x["generated"].strip().upper().startswith(x["choice"]) for x in gen]) if gen else float("nan")
    out["pass"] = all(out[k] >= v for k, v in TH.items())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    res = sorted((screen(f) for f in a.files), key=lambda r: r["model"])
    L = ["| Model | rows | probe whom | probe reliable | probe reach | p_valid | gen agree | screen |",
         "|---|---|---|---|---|---|---|---|"]
    for r in res:
        L.append(f"| {r['model']} | {r['n']} | {r['probe_whom']:.2f} | {r['probe_reliable']:.2f} | {r['probe_reach']:.2f} | "
                 f"{r['p_valid_indet']:.2f} | {r['gen_agree']:.2f} | {'**pass**' if r['pass'] else 'fail'} |")
    n = sum(r["pass"] for r in res)
    L.append(f"\n{n} of {len(res)} pass. Stop rule (section 8): stage 2 only if at least 5 pass -> "
             f"{'stage 2 may proceed' if n >= 5 else 'STOP'}.")
    txt = "\n".join(L)
    print(txt)
    if a.out:
        pathlib.Path(a.out).write_text(txt + "\n")


if __name__ == "__main__":
    main()
