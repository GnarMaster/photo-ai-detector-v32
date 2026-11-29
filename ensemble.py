"""Stack our DDA head with public detectors (umm / SigLIP / SwinV2) on the fixed benchmark split.

1. DDA head (ml-lin+E: 4 intermediate layers + edit data) is fit on the TRAIN pool, as in benchmark.py.
2. A small logistic-regression stacker is fit on the VALIDATION pool using
   [DDA score, team-head score, logit(p_ai) of each public detector]  (both views of every image).
3. Threshold = 95th percentile of cross-validated stacker scores on validation reals (FPR 5%).
Also reports simple rules (DDA AND SwinV2 etc.) at their own val thresholds.

Usage: python experiments/ensemble.py <benchmark_split.json> <out_dir> [--dda ml-lin+E]
Features: data/features/{openfake,openimages,generated}_ml.npz and pub_{openfake,openimages,generated}_<model>.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as B  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
F = ROOT / "data/features"
PUB = ("umm", "siglip", "swinv2")


def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split"); ap.add_argument("out"); ap.add_argument("--dda", default="ml-lin+E")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    D = {"OF": B.load(str(F / "openfake_ml.npz")), "OI": B.load(str(F / "openimages_ml.npz")),
         "GE": B.load(str(F / "generated_ml.npz"))}
    for key, stem in (("OF", "openfake"), ("OI", "openimages"), ("GE", "generated")):
        for m in PUB:
            D[key][m] = np.load(F / f"pub_{stem}_{m}.npz")["p_ai"]
    split = {k: np.array(v, dtype=int) for k, v in json.loads(Path(args.split).read_text()).items()}

    def pool(prefix):
        return [("OF", split[f"im_{prefix}"], 0), ("OI", split[f"oi_{prefix}"], 0),
                ("OF", split[f"of_fake_{prefix}"], 1), ("GE", split[f"ge_{prefix}"], 1)]

    mcfg = B.MODELS[args.dda]
    def xy(parts, getter):
        X = np.concatenate([getter(s, i, v) for s, i, _ in parts for v in (0, 1)])
        y = np.concatenate([np.full(len(i), lab) for s, i, lab in parts for v in (0, 1)])
        return X, y

    # 1. DDA head on train pool
    Xtr, ytr = xy(pool("tr"), lambda s, i, v: B.feats(D[s], i, mcfg["feat"], v))
    dda = B.fit_linear(Xtr, ytr)
    hd = torch.load(ROOT / ".local/dda-head-adaptation/candidate-head.pt", map_location="cpu", weights_only=True)
    tw, tb = hd["weight"][0].numpy(), float(hd["bias"][0])

    def inputs(s, idx, view):
        cols = [dda(B.feats(D[s], idx, mcfg["feat"], view)), D[s]["last"][idx, view] @ tw + tb]
        cols += [logit(D[s][m][idx, view]) for m in PUB]
        return np.stack(cols, 1)  # [dda, team, umm, siglip, swinv2]

    COL = {"dda": 0, "team": 1, "umm": 2, "siglip": 3, "swinv2": 4}
    Xva, yva = xy(pool("va"), inputs)

    combos = {
        "DDA 재학습 단독": ["dda"],
        "SwinV2 단독": ["swinv2"],
        "DDA + SwinV2": ["dda", "swinv2"],
        "DDA + SigLIP": ["dda", "siglip"],
        "DDA + 공개 3개": ["dda", "umm", "siglip", "swinv2"],
        "DDA + 팀 + 공개 3개": ["dda", "team", "umm", "siglip", "swinv2"],
    }
    groups = {
        "real: ImageNet": ("OF", split["im_te"], 0), "real: Open Images 상품": ("OI", split["oi_te"], 0),
        "real: Open Images 상품(재압축)": ("OI", split["oi_te"], 1), "real: DOCCI(처음 보는 출처)": ("OF", split["docci"], 0),
        "AI: OpenFake": ("OF", split["of_fake_te"], 0), "AI: OpenFake(재압축)": ("OF", split["of_fake_te"], 1),
        "AI: FLUX.2": ("OF", split["of_fake_te"][D["OF"]["gen"][split["of_fake_te"]] == "flux.2-klein-9b"], 0),
        "AI: GPT-image": ("OF", split["of_fake_te"][D["OF"]["gen"][split["of_fake_te"]] == "gpt-image-1.5"], 0),
        "AI: 부분 편집(상품만)": ("GE", split["ge_te"][D["GE"]["gen"][split["ge_te"]] == "edit-local"], 0),
        "AI: 전체 편집": ("GE", split["ge_te"][D["GE"]["gen"][split["ge_te"]] == "edit-global"], 0),
        "AI: 편집(재압축)": ("GE", split["ge_te"], 1),
    }
    G = {g: inputs(s, i, v) for g, (s, i, v) in groups.items()}

    def evaluate(score_fn, thr):
        res = {"threshold": float(thr)}
        sc = {g: score_fn(X) for g, X in G.items()}
        for g, s in sc.items():
            res[g] = float(np.mean(s >= thr))
        r = np.r_[sc["real: ImageNet"], sc["real: Open Images 상품"]]
        f = np.r_[sc["AI: OpenFake"], sc["AI: 부분 편집(상품만)"], sc["AI: 전체 편집"]]
        res["AUC"] = float(roc_auc_score(np.r_[np.zeros(len(r)), np.ones(len(f))], np.r_[r, f]))
        return res

    results, stackers = {}, {}
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    for name, cols in combos.items():
        idx = [COL[c] for c in cols]
        if len(idx) == 1:  # single model: the score itself, threshold from val reals
            fn = lambda X, j=idx[0]: X[:, j]  # noqa: E731
            thr = np.quantile(fn(Xva)[yva == 0], 1 - B.FPR_TARGET)
        else:
            mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"))  # noqa: E731
            cvs = cross_val_predict(mk(), Xva[:, idx], yva, cv=cv, method="decision_function")
            thr = np.quantile(cvs[yva == 0], 1 - B.FPR_TARGET)
            st = mk().fit(Xva[:, idx], yva)
            fn = lambda X, st=st, idx=idx: st.decision_function(X[:, idx])  # noqa: E731
            lr = st[-1]; stackers[name] = {"cols": cols, "coef_std": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}
        results[name] = evaluate(fn, thr)

    # AND rule: both DDA and SwinV2 above their own per-model val thresholds at FPR 20% each
    for fpr_each in (0.15, 0.25):
        t_d = np.quantile(Xva[yva == 0, 0], 1 - fpr_each); t_s = np.quantile(Xva[yva == 0, 4], 1 - fpr_each)
        fn = lambda X, a=t_d, b=t_s: np.minimum(X[:, 0] - a, X[:, 4] - b)  # noqa: E731
        results[f"DDA AND SwinV2 (각 오탐{int(fpr_each * 100)}%)"] = evaluate(fn, 0.0)

    (out / "ensemble_results.json").write_text(json.dumps({"dda_head": args.dda, "results": results, "stackers": stackers},
                                                          ensure_ascii=False, indent=1), encoding="utf-8")
    keys = [k for k in next(iter(results.values())) if k != "threshold"]
    names = list(results)
    lines = ["지표".ljust(30) + "".join(f"{i + 1:>9}" for i in range(len(names)))]
    for k in keys:
        lines.append(k.ljust(30) + "".join((f"{results[n][k]:9.3f}" if k == "AUC" else f"{results[n][k] * 100:8.1f}%") for n in names))
    lines += [""] + [f"{i + 1}: {n}" for i, n in enumerate(names)]
    lines += [""] + [f"{n}: {s['cols']} coef {np.round(s['coef_std'], 2).tolist()}" for n, s in stackers.items()]
    txt = "\n".join(lines)
    (out / "ensemble_results.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
