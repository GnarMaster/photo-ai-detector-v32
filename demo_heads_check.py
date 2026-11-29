"""Head-capacity and threshold checks on the demo benchmark (all sources' train halves):
linear OR (baseline), MLP OR, and the threshold rule (val FPR 5% vs. best balanced accuracy on val).
Usage: python experiments/demo_heads_check.py <out_dir>"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as B
import demo_benchmark as DB
from final_candidates import fit_weighted
S = DB.load_all(); sp = DB.make_split(S); G = DB.groups(S, sp)
src = ["OF", "OI", "GE", "OT", "RD"]
def heads(kind):
    if kind == "linear":
        A = fit_weighted(*DB.pool(S, sp, "tr", src, 0.0)); E = fit_weighted(*DB.pool(S, sp, "tr", src, 1.0))
        return A.decision_function, E.decision_function
    XA, yA, _ = DB.pool(S, sp, "tr", src, 0.0); XE, yE, _ = DB.pool(S, sp, "tr", src, 1.0)
    vA, vyA, _ = DB.pool(S, sp, "va", src, 0.0); vE, vyE, _ = DB.pool(S, sp, "va", src, 1.0)
    return B.fit_mlp(XA, yA, vA, vyA), B.fit_mlp(XE, yE, vE, vyE)
results = {}
for kind in ("linear", "mlp"):
    fa, fe = heads(kind)
    Xv, yv, _ = DB.pool(S, sp, "va", src, 1.0)
    sa, se = fa(Xv), fe(Xv)
    for rule in ("fpr5", "balanced"):
        best, best_acc = None, -1
        for q in np.linspace(0.002, 0.30, 150):
            ta, te_ = np.quantile(sa[yv == 0], 1 - q), np.quantile(se[yv == 0], 1 - q)
            flag = (sa >= ta) | (se >= te_)
            fpr, tpr = flag[yv == 0].mean(), flag[yv == 1].mean()
            if rule == "fpr5":
                if fpr <= 0.05: best = (ta, te_)
            elif (1 - fpr + tpr) / 2 > best_acc:
                best_acc, best = (1 - fpr + tpr) / 2, (ta, te_)
        ta, te_ = best
        score = lambda k, i, v, ta=ta, te_=te_: np.maximum(fa(S[k]["ml"][i, v]) - ta, fe(S[k]["ml"][i, v]) - te_)
        results[f"{kind} OR / {rule}"] = DB.evaluate(score, G); print(kind, rule, f"{results[f'{kind} OR / {rule}']['시연 정답률'] * 100:.1f}%", flush=True)
names = list(results); keys = list(results[names[0]])
lines = ["지표".ljust(36) + "".join(f"{i + 1:>8}" for i in range(len(names)))]
lines += [k.ljust(36) + "".join(f"{results[n][k] * 100:7.1f}%" for n in names) for k in keys]
lines += [""] + [f"{i + 1}: {n}" for i, n in enumerate(names)]
txt = "\n".join(lines); Path(sys.argv[1], "heads_check.txt").write_text(txt, encoding="utf-8"); print(txt)
