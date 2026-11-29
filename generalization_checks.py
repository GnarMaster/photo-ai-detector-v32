"""Stress tests for retrained heads: do they generalize beyond the data they were fit on?

1) Leave-one-generator-out (high-res subset, min side >= 672 so no padding shortcut):
   train on every other generator + half the real photos, measure recall on the unseen generator.
2) Real-source holdout: train with only one real source (ImageNet or DOCCI), measure false
   positives on the other real source. Exposes "image size/source = label" shortcuts.

Usage: python experiments/generalization_checks.py <features.npz> <out_dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import Data, probe  # noqa: E402

MULTI = ("center", "flip", "resize", "tl", "tr", "bl", "br")


def feature_sets(D: Data):
    multiview = np.mean([D.view[v] for v in MULTI], 0)
    tiles = D.tile_probs()
    five = np.stack([D.prob(v) for v in ("center", "tl", "tr", "bl", "br")], 1)
    fixed = {
        "B1 팀 현재": D.prob("center"),
        "② 5영역 최댓값": five.max(1),
        "⑩ 타일 상위2 평균": np.array([np.sort(t)[-2:].mean() for t in tiles]),
    }
    trained = {
        "⑦ 판정부 재학습": (D.view["center"], None),
        "⑧ JPEG 증강 재학습": (D.view["center"], D.view["jpeg"]),
        "★ 조합(멀티뷰+JPEG)": (multiview, D.view["jpeg"]),
    }
    return fixed, trained


def fit_predict(X, Xaug, y, train, test):
    Xtr, ytr = X[train], y[train]
    if Xaug is not None:
        Xtr, ytr = np.concatenate([Xtr, Xaug[train]]), np.concatenate([ytr, y[train]])
    return probe(Xtr, ytr).predict_proba(X[test])[:, 1]


def logo(D: Data, rng):
    fixed, trained = feature_sets(D)
    real = np.where(D.y == 0)[0]
    out = {}
    gens = [g for g in np.unique(D.gen[D.y == 1]) if np.sum((D.gen == g) & (D.y == 1)) >= 14]
    for g in gens:
        perm = rng.permutation(real)
        real_tr, real_te = perm[: len(perm) // 2], perm[len(perm) // 2:]
        fake_g = np.where((D.gen == g) & (D.y == 1))[0]
        fake_tr = np.where((D.gen != g) & (D.y == 1))[0]
        train = np.concatenate([real_tr, fake_tr])
        test = np.concatenate([real_te, fake_g])
        row = {"n_fake": int(len(fake_g))}
        for name, p in fixed.items():
            row[name] = {"recall": float(np.mean(p[fake_g] >= 0.5)), "fpr": float(np.mean(p[real_te] >= 0.5))}
        for name, (X, Xa) in trained.items():
            p = fit_predict(X, Xa, D.y, train, test)
            k = len(real_te)
            row[name] = {"recall": float(np.mean(p[k:] >= 0.5)), "fpr": float(np.mean(p[:k] >= 0.5))}
        out[g] = row
        print(f"  {g:18} n={len(fake_g):3} " + "  ".join(
            f"{n.split()[0]}:{v['recall']*100:5.1f}" for n, v in row.items() if n != "n_fake"), flush=True)
    return out


def real_source_holdout(D: Data, rng):
    fixed, trained = feature_sets(D)
    fakes = rng.permutation(np.where(D.y == 1)[0])
    fake_tr, fake_te = fakes[: len(fakes) // 2], fakes[len(fakes) // 2:]
    out = {}
    for seen, unseen in (("imagenet", "docci"), ("docci", "imagenet")):
        r_seen = np.where(D.gen == seen)[0]
        r_unseen = np.where(D.gen == unseen)[0]
        train = np.concatenate([r_seen, fake_tr])
        test = np.concatenate([r_unseen, fake_te])
        row = {}
        for name, p in fixed.items():
            row[name] = {"fpr_unseen_real": float(np.mean(p[r_unseen] >= 0.5)), "recall": float(np.mean(p[fake_te] >= 0.5))}
        for name, (X, Xa) in trained.items():
            p = fit_predict(X, Xa, D.y, train, test)
            k = len(r_unseen)
            row[name] = {"fpr_unseen_real": float(np.mean(p[:k] >= 0.5)), "recall": float(np.mean(p[k:] >= 0.5))}
        out[f"train_real={seen} -> test_real={unseen}"] = row
        print(f"  real 학습={seen:8} → 처음 보는 real={unseen:8}: " + "  ".join(
            f"{n.split()[0]} 오탐 {v['fpr_unseen_real']*100:5.1f}% / 탐지 {v['recall']*100:5.1f}%" for n, v in row.items()), flush=True)
    return out


def main():
    out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    print("[1] Leave-one-generator-out (고해상도 subset, 처음 보는 생성기 탐지율 %)")
    hi = Data(sys.argv[1], min_side=672)
    res_logo = logo(hi, rng)
    print("[2] Real 출처 홀드아웃 (전체 데이터)")
    full = Data(sys.argv[1])
    res_src = real_source_holdout(full, rng)
    (out / "generalization.json").write_text(json.dumps({"logo_highres": res_logo, "real_source_holdout": res_src},
                                                        ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
