import json, sys, numpy as np
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "study05_size_vs_competence"))
import multiplex_measures as MM
def L(a,b): return np.log(a/b) if a>0 and b>0 else np.nan
def stat(comp, info, H):
    m = lambda k, S: np.mean([comp[h][k] for h in S])
    Ra = lambda S: np.mean([np.mean([comp[h][f"R_{r}"] for r in ("you","user","other","neutral")]) for h in S])
    K=[h for h in H if info[h][1]=="K"]; M=[h for h in H if info[h][1]=="M"]
    F1=[h for h in H if info[h][2]]; F0=[h for h in H if not info[h][2]]
    return dict(lam=L(m("R_you",H),m("R_other",H)), lam_user=L(m("R_user",H),m("R_other",H)),
                lam_letter=L(Ra(K),Ra(M)), lam_order=L(Ra(F1),Ra(F0)),
                lam_you_half=L(m("R_you",K),m("R_other",K))-L(m("R_you",M),m("R_other",M)))
out=[]
for p in sys.argv[1:]:
    rows=[json.loads(l) for l in open(p)][1:]
    comp=MM.per_history(rows); info={x["history"]:(x["template"],x["a1_letter"],x["a1_first"]) for x in rows if x.get("block")=="primary"}
    H=sorted(comp); est=stat(comp,info,H); rng=np.random.default_rng(0); strata=[[h for h in H if info[h][0]==t] for t in "AB"]
    D=[stat(comp,info,[h for s in strata for h in rng.choice(s,len(s))]) for _ in range(1000)]
    f=lambda k: f"{est[k]:+.2f}±{np.nanstd([d[k] for d in D]):.2f}"
    print(p.split("/")[-1][:30].ljust(30), " ".join(f"{k}={f(k)}" for k in est))
