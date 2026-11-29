"""How many high-quality real photos must the training set contain before clean, high-res real photos
stop being flagged? DOCCI (2048x1536 clean photos) is split 50/50: the test half is fixed, and
0 / 10 / 25 / 50 / all of the other half are added to the real training pool of ml-lin+E.
Everything else follows the fixed benchmark split. Repeated over 3 draws of the added photos.

Usage: python experiments/coverage_check.py <benchmark_split.json> <out_dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as B  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
F = ROOT / "data/features"


def main():
    split = {k: np.array(v, dtype=int) for k, v in json.loads(Path(sys.argv[1]).read_text()).items()}
    out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    OF, OI, GE = B.load(str(F / "openfake_ml.npz")), B.load(str(F / "openimages_ml.npz")), B.load(str(F / "generated_ml.npz"))
    d_pool, d_te = train_test_split(split["docci"], test_size=0.5, random_state=0)
    kind = "ml"

    def pool(prefix, extra):
        parts = [(OF, split[f"im_{prefix}"], 0), (OI, split[f"oi_{prefix}"], 0), (OF, extra, 0),
                 (OF, split[f"of_fake_{prefix}"], 1), (GE, split[f"ge_{prefix}"], 1)]
        X = np.concatenate([B.feats(D, i, kind, v) for D, i, _ in parts for v in (0, 1)])
        y = np.concatenate([np.full(len(i), lab) for D, i, lab in parts for v in (0, 1)])
        return X, y

    te = split["of_fake_te"]
    groups = {
        "real: Open Images 상품": (OI, split["oi_te"], 0), "real: DOCCI 테스트 절반": (OF, d_te, 0),
        "real: DOCCI 테스트 절반(재압축)": (OF, d_te, 1),
        "AI: OpenFake": (OF, te, 0), "AI: OpenFake(재압축)": (OF, te, 1),
        "AI: GPT-image": (OF, te[OF["gen"][te] == "gpt-image-1.5"], 0),
        "AI: 편집 전체": (GE, split["ge_te"], 0),
    }
    results = {}
    for n in (0, 10, 25, 50, len(d_pool)):
        runs = []
        for rep in range(3 if 0 < n < len(d_pool) else 1):
            extra = np.random.default_rng(rep).choice(d_pool, n, replace=False) if n else np.zeros(0, int)
            ex_tr, ex_va = (train_test_split(extra, test_size=0.2, random_state=0) if n >= 10 else (extra, np.zeros(0, int)))
            score = B.fit_linear(*pool("tr", ex_tr))
            Xva, yva = pool("va", ex_va)
            thr = np.quantile(score(Xva)[yva == 0], 1 - B.FPR_TARGET)
            r = {g: float(np.mean(score(B.feats(D, i, kind, v)) >= thr)) for g, (D, i, v) in groups.items()}
            s_r = np.r_[score(B.feats(OI, split["oi_te"], kind, 0)), score(B.feats(OF, d_te, kind, 0))]
            s_f = np.r_[score(B.feats(OF, te, kind, 0)), score(B.feats(GE, split["ge_te"], kind, 0))]
            r["AUC"] = float(roc_auc_score(np.r_[np.zeros(len(s_r)), np.ones(len(s_f))], np.r_[s_r, s_f]))
            runs.append(r)
        results[n] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
        print(f"added {n} done", flush=True)
    (out / "coverage_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    keys = list(next(iter(results.values())))
    lines = ["학습에 추가한 고화질 실사진 수".ljust(30) + "".join(f"{n:>9}" for n in results)]
    for k in keys:
        lines.append(k.ljust(30) + "".join((f"{results[n][k]:9.3f}" if k == "AUC" else f"{results[n][k] * 100:8.1f}%") for n in results))
    txt = "\n".join(lines); (out / "coverage_results.txt").write_text(txt, encoding="utf-8"); print(txt)


if __name__ == "__main__":
    main()
