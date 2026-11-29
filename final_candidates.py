"""Pick the shipping head. Setting: fixed benchmark split + half of DOCCI added to the real pool
(stand-in for the team's own high-quality phone photos); DOCCI's other half is the test.
Variants: feature (last = drop-in for the team loader, ml = 4 layers), edit-data weight (0 / 0.3 / 1).
Leave-one-generator-out (FLUX.2, GPT-image removed from train+val) measures unseen-generator robustness.

Usage: python experiments/final_candidates.py <benchmark_split.json> <out_dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as B  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
F = ROOT / "data/features"


def fit_weighted(X, y, w):
    best_c, best = 0.03, -1
    for c in (0.003, 0.03, 0.3):
        s = []
        for tr, va in StratifiedKFold(3, shuffle=True, random_state=0).split(X, y):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000, class_weight="balanced"))
            m.fit(X[tr], y[tr], logisticregression__sample_weight=w[tr])
            s.append(roc_auc_score(y[va], m.decision_function(X[va])))
        if np.mean(s) > best:
            best, best_c = np.mean(s), c
    m = make_pipeline(StandardScaler(), LogisticRegression(C=best_c, max_iter=3000, class_weight="balanced"))
    m.fit(X, y, logisticregression__sample_weight=w)
    return m


def main():
    split = {k: np.array(v, dtype=int) for k, v in json.loads(Path(sys.argv[1]).read_text()).items()}
    out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    OF, OI, GE = B.load(str(F / "openfake_ml.npz")), B.load(str(F / "openimages_ml.npz")), B.load(str(F / "generated_ml.npz"))
    d_tr, d_te = train_test_split(split["docci"], test_size=0.5, random_state=0)
    d_tr, d_va = train_test_split(d_tr, test_size=0.2, random_state=0)
    dsplit = {"tr": d_tr, "va": d_va}
    te = split["of_fake_te"]

    def pool(prefix, kind, ew, excl=None):
        fk = split[f"of_fake_{prefix}"]
        if excl:
            fk = fk[OF["gen"][fk] != excl]
        parts = [(OF, split[f"im_{prefix}"], 0, 1.0), (OI, split[f"oi_{prefix}"], 0, 1.0), (OF, dsplit[prefix], 0, 1.0),
                 (OF, fk, 1, 1.0)]
        if ew > 0:
            parts.append((GE, split[f"ge_{prefix}"], 1, ew))
        X = np.concatenate([B.feats(D, i, kind, v) for D, i, _, _ in parts for v in (0, 1)])
        y = np.concatenate([np.full(len(i), lab) for _, i, lab, _ in parts for v in (0, 1)])
        w = np.concatenate([np.full(len(i), wt) for _, i, _, wt in parts for v in (0, 1)])
        return X, y, w

    groups = {
        "real: ImageNet": (OF, split["im_te"], 0), "real: Open Images 상품": (OI, split["oi_te"], 0),
        "real: Open Images 상품(재압축)": (OI, split["oi_te"], 1),
        "real: 고화질 실사진(DOCCI 절반)": (OF, d_te, 0), "real: 고화질(재압축)": (OF, d_te, 1),
        "AI: OpenFake": (OF, te, 0), "AI: OpenFake(재압축)": (OF, te, 1),
        "AI: 부분 편집(상품만)": (GE, split["ge_te"][GE["gen"][split["ge_te"]] == "edit-local"], 0),
        "AI: 전체 편집": (GE, split["ge_te"][GE["gen"][split["ge_te"]] == "edit-global"], 0),
        "AI: 편집(재압축)": (GE, split["ge_te"], 1),
    }
    results = {}
    for kind in ("last", "ml"):
        for ew in (0.0, 0.3, 1.0):
            name = f"{kind} 편집가중치{ew}"
            def run(excl=None):
                Xtr, ytr, wtr = pool("tr", kind, ew, excl)
                m = fit_weighted(Xtr, ytr, wtr)
                Xva, yva, _ = pool("va", kind, ew, excl)
                thr = np.quantile(m.decision_function(Xva)[yva == 0], 1 - B.FPR_TARGET)
                return m, thr
            m, thr = run()
            r = {g: float(np.mean(m.decision_function(B.feats(D, i, kind, v)) >= thr)) for g, (D, i, v) in groups.items()}
            s_r = np.r_[m.decision_function(B.feats(OI, split["oi_te"], kind, 0)), m.decision_function(B.feats(OF, d_te, kind, 0))]
            s_f = np.r_[m.decision_function(B.feats(OF, te, kind, 0)), m.decision_function(B.feats(GE, split["ge_te"], kind, 0))]
            r["AUC"] = float(roc_auc_score(np.r_[np.zeros(len(s_r)), np.ones(len(s_f))], np.r_[s_r, s_f]))
            for g, short in (("flux.2-klein-9b", "FLUX.2"), ("gpt-image-1.5", "GPT-image")):
                mx, tx = run(g)
                idx = te[OF["gen"][te] == g]
                r[f"AI: {short} (학습 포함)"] = float(np.mean(m.decision_function(B.feats(OF, idx, kind, 0)) >= thr))
                r[f"AI: {short} (학습에서 제외)"] = float(np.mean(mx.decision_function(B.feats(OF, idx, kind, 0)) >= tx))
            results[name] = r
            print(f"{name} done", flush=True)
    (out / "final_candidates.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    names = list(results); keys = list(results[names[0]])
    lines = ["지표".ljust(30) + "".join(f"{i + 1:>9}" for i in range(len(names)))]
    for k in keys:
        lines.append(k.ljust(30) + "".join((f"{results[n][k]:9.3f}" if k == "AUC" else f"{results[n][k] * 100:8.1f}%") for n in names))
    lines += [""] + [f"{i + 1}: {n}" for i, n in enumerate(names)]
    txt = "\n".join(lines); (out / "final_candidates.txt").write_text(txt, encoding="utf-8"); print(txt)


if __name__ == "__main__":
    main()
