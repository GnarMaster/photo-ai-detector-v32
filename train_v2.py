"""Train the shipping v2 heads on ALL available data (evaluation numbers come from the held-out
experiments: benchmark / coverage / final_candidates / or_rule).

Features: DDA backbone (official checkpoint, frozen), 4 intermediate layers (ml, 8192-d), both views.
  head A ("general"): reals vs OpenFake AI images, no edit data  -> unseen generators (GPT-image, FLUX)
  head E ("edit")   : same + SDXL AI edits of real product photos -> partial / whole-photo AI edits
Verdict = A OR E. Thresholds come from 5-fold out-of-fold scores of the real photos:
  'ai'     : per-head quantile q such that the combined OOF real FPR <= 5%
  'review' : same with combined FPR <= 15%
Output: experiments/results/v2_heads.npz (scaler mean/scale, coef, intercept for A and E; thresholds)

Usage: python experiments/train_v2.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as B  # noqa: E402
from final_candidates import fit_weighted  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
F = ROOT / "data/features"
OUT = ROOT / "experiments/results/v2_heads.npz"


def main():
    sets = {k: B.load(str(F / f"{k}_ml.npz")) for k in ("openfake", "openimages", "generated", "vision")}
    parts_real = [(sets["openfake"], np.where(sets["openfake"]["y"] == 0)[0]),
                  (sets["openimages"], np.arange(len(sets["openimages"]["y"]))),
                  (sets["vision"], np.arange(len(sets["vision"]["y"])))]
    parts_fake = [(sets["openfake"], np.where(sets["openfake"]["y"] == 1)[0], 1.0)]
    parts_edit = [(sets["generated"], np.arange(len(sets["generated"]["y"])), 1.0)]

    def build(with_edits):
        rows = [(D, i, 0, 1.0) for D, i in parts_real] + [(D, i, 1, w) for D, i, w in parts_fake]
        if with_edits:
            rows += [(D, i, 1, w) for D, i, w in parts_edit]
        # image-level groups so both views of one photo stay in the same CV fold
        X = np.concatenate([D["ml"][i, v] for D, i, _, _ in rows for v in (0, 1)])
        y = np.concatenate([np.full(len(i), l) for _, i, l, _ in rows for v in (0, 1)])
        w = np.concatenate([np.full(len(i), wt) for _, i, _, wt in rows for v in (0, 1)])
        gid = np.concatenate([np.arange(len(i)) + 10_000 * k for k, (_, i, _, _) in enumerate(rows) for v in (0, 1)])
        return X, y, w, gid

    heads, oof_real = {}, {}
    for name, edits in (("A", False), ("E", True)):
        X, y, w, gid = build(edits)
        uniq = np.unique(gid); ylab = np.array([y[gid == g][0] for g in uniq])
        oof = np.zeros(len(y))
        for tr_g, te_g in StratifiedKFold(5, shuffle=True, random_state=0).split(uniq, ylab):
            tr = np.isin(gid, uniq[tr_g]); te = ~tr
            oof[te] = fit_weighted(X[tr], y[tr], w[tr]).decision_function(X[te])
        m = fit_weighted(X, y, w)
        sc, lr = m[0], m[-1]
        heads[name] = {"mean": sc.mean_.astype(np.float32), "scale": sc.scale_.astype(np.float32),
                       "coef": lr.coef_[0].astype(np.float32), "intercept": np.float32(lr.intercept_[0]), "C": lr.C}
        n_real_rows = sum(len(i) for _, i in parts_real) * 2  # reals come first in build()
        oof_real[name] = oof[:n_real_rows]
        print(f"head {name}: C={lr.C}, train n={len(y)}", flush=True)

    thr = {}
    for tier, budget in (("ai", 0.05), ("review", 0.15)):
        best = None
        for q in np.linspace(0.002, budget, 200):
            ta, te_ = np.quantile(oof_real["A"], 1 - q), np.quantile(oof_real["E"], 1 - q)
            fpr = np.mean((oof_real["A"] >= ta) | (oof_real["E"] >= te_))
            if fpr <= budget:
                best = (float(ta), float(te_), float(fpr))
        thr[tier] = best
        print(f"{tier}: A>={best[0]:.3f} or E>={best[1]:.3f} (OOF real FPR {best[2] * 100:.1f}%)", flush=True)
    np.savez(OUT, **{f"{h}_{k}": v for h, d in heads.items() for k, v in d.items()},
             layers=np.array([5, 11, 17, 23]),
             thr_ai=np.array(thr["ai"][:2], np.float32), thr_review=np.array(thr["review"][:2], np.float32))
    (OUT.with_suffix(".json")).write_text(json.dumps({"thresholds": thr, "C": {h: d["C"] for h, d in heads.items()},
                                                      "train_sets": "OpenFake core/test (all), Open Images products (all), "
                                                      "VISION 25, SDXL edits (head E)"}, indent=1), encoding="utf-8")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
