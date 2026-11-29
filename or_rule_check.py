"""OR of two heads, each at its own val threshold: A = general head (no edit data), E = edit-trained head
(or the team head, which already catches SDXL edits). Same setting as final_candidates.py
(DOCCI half in train). Per-head FPR budget chosen so the combined val FPR is ~5%.
Usage: python experiments/or_rule_check.py <benchmark_split.json> <out_dir>
"""
import json, sys
from pathlib import Path
import numpy as np, torch
from sklearn.model_selection import train_test_split
sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as B
from final_candidates import fit_weighted
ROOT = Path(__file__).resolve().parents[1]; F = ROOT / "data/features"
split = {k: np.array(v, dtype=int) for k, v in json.loads(Path(sys.argv[1]).read_text()).items()}
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
OF, OI, GE = B.load(str(F / "openfake_ml.npz")), B.load(str(F / "openimages_ml.npz")), B.load(str(F / "generated_ml.npz"))
d_tr, d_te = train_test_split(split["docci"], test_size=0.5, random_state=0)
d_tr, d_va = train_test_split(d_tr, test_size=0.2, random_state=0)
ds = {"tr": d_tr, "va": d_va}; te = split["of_fake_te"]
hd = torch.load(ROOT / ".local/dda-head-adaptation/candidate-head.pt", map_location="cpu", weights_only=True)
tw, tb = hd["weight"][0].numpy(), float(hd["bias"][0])
def pool(prefix, kind, ew, excl=None, edits_only_fake=False):
    fk = split[f"of_fake_{prefix}"]
    if excl: fk = fk[OF["gen"][fk] != excl]
    parts = [(OF, split[f"im_{prefix}"], 0, 1.), (OI, split[f"oi_{prefix}"], 0, 1.), (OF, ds[prefix], 0, 1.), (OF, fk, 1, 1.)]
    if ew > 0: parts.append((GE, split[f"ge_{prefix}"], 1, ew))
    X = np.concatenate([B.feats(D, i, kind, v) for D, i, _, _ in parts for v in (0, 1)])
    y = np.concatenate([np.full(len(i), l) for _, i, l, _ in parts for v in (0, 1)])
    w = np.concatenate([np.full(len(i), wt) for _, i, _, wt in parts for v in (0, 1)])
    return X, y, w
def val_real(kind):  # validation reals (both views) for thresholding
    parts = [(OF, split["im_va"]), (OI, split["oi_va"]), (OF, ds["va"])]
    return [(D, i, v) for D, i in parts for v in (0, 1)]
def head(kind, ew, excl=None):
    m = fit_weighted(*pool("tr", kind, ew, excl)); return lambda D, i, v: m.decision_function(B.feats(D, i, kind, v))
team = lambda D, i, v: D["last"][i, v] @ tw + tb
groups = {"real: Open Images 상품": (OI, split["oi_te"], 0), "real: Open Images 상품(재압축)": (OI, split["oi_te"], 1),
          "real: 고화질 실사진(DOCCI 절반)": (OF, d_te, 0), "real: 고화질(재압축)": (OF, d_te, 1),
          "AI: OpenFake": (OF, te, 0), "AI: OpenFake(재압축)": (OF, te, 1),
          "AI: 부분 편집(상품만)": (GE, split["ge_te"][GE["gen"][split["ge_te"]] == "edit-local"], 0),
          "AI: 전체 편집": (GE, split["ge_te"][GE["gen"][split["ge_te"]] == "edit-global"], 0),
          "AI: 편집(재압축)": (GE, split["ge_te"], 1)}
def or_rule(fa, fb, budget=0.05):
    vr = val_real(None)
    sa = np.concatenate([fa(D, i, v) for D, i, v in vr]); sb = np.concatenate([fb(D, i, v) for D, i, v in vr])
    best = None
    for q in np.linspace(0.002, budget, 60):  # same per-head budget q, largest q whose combined FPR fits
        ta, tb_ = np.quantile(sa, 1 - q), np.quantile(sb, 1 - q)
        if np.mean((sa >= ta) | (sb >= tb_)) <= budget: best = (q, ta, tb_)
    _, ta, tb_ = best
    return lambda D, i, v: (fa(D, i, v) >= ta) | (fb(D, i, v) >= tb_)
results = {}
for name, kind in (("last", "last"), ("ml", "ml")):
    A, E = head(kind, 0.0), head(kind, 1.0)
    for bname, Bf in (("편집학습 판정부", E), ("팀 판정부", team)):
        rule = or_rule(A, Bf)
        r = {g: float(np.mean(rule(D, i, v))) for g, (D, i, v) in groups.items()}
        for g, short in (("flux.2-klein-9b", "FLUX.2"), ("gpt-image-1.5", "GPT-image")):
            idx = te[OF["gen"][te] == g]
            r[f"AI: {short} (학습 포함)"] = float(np.mean(rule(OF, idx, 0)))
            Ax = head(kind, 0.0, g); Ex = head(kind, 1.0, g) if Bf is E else team
            r[f"AI: {short} (학습에서 제외)"] = float(np.mean(or_rule(Ax, Ex)(OF, idx, 0)))
        results[f"{name}: 일반 OR {bname}"] = r; print(name, bname, "done", flush=True)
(out / "or_rule.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
names = list(results); keys = list(results[names[0]])
lines = ["지표".ljust(30) + "".join(f"{i + 1:>9}" for i in range(len(names)))]
lines += [k.ljust(30) + "".join(f"{results[n][k] * 100:8.1f}%" for n in names) for k in keys]
lines += [""] + [f"{i + 1}: {n}" for i, n in enumerate(names)]
txt = "\n".join(lines); (out / "or_rule.txt").write_text(txt, encoding="utf-8"); print(txt)
