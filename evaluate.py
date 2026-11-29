"""Score improvement ideas from cached DDA features with held-out evaluation.

Protocol: 5 random stratified 50/50 dev/test splits. Anything that learns (thresholds,
probes, stacking) is fit on dev only; every number reported is the mean over test halves.

Usage: python experiments/evaluate.py <features.npz> <out_dir> [min_side]
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEEDS = [0, 1, 2, 3, 4]
EPS = 1e-6


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


class Data:
    def __init__(self, path, min_side=0):
        d = np.load(path)
        keep = d["size"].min(1) >= min_side  # optional resolution filter (removes padding shortcut)
        remap = np.cumsum(keep) - 1
        self.y = d["label"].astype(int)[keep]
        self.gen = d["gen"][keep]
        self.fmt = d["fmt"][keep]
        self.v12 = d["v12"].astype(np.float64)[keep]
        self.n = len(self.y)
        rows = keep[d["owner"]]
        feats = d["feats"][rows].astype(np.float32)
        owner, kind = remap[d["owner"][rows]], d["kind"][rows]
        self.heads = {"pre": (d["fc_pre_w"][0], float(d["fc_pre_b"][0])),
                      "adapt": (d["fc_adapt_w"][0], float(d["fc_adapt_b"][0]))}
        self.view = {}
        for k in ("center", "flip", "tl", "tr", "bl", "br", "resize", "squash", "jpeg"):
            m = kind == k
            arr = np.zeros((self.n, feats.shape[1]), np.float32)
            arr[owner[m]] = feats[m]
            self.view[k] = arr
        m = kind == "tile"
        self.tile_feats, self.tile_owner = feats[m], owner[m]

    def logit(self, view, head="adapt"):
        w, b = self.heads[head]
        return self.view[view] @ w + b

    def prob(self, view, head="adapt"):
        return sigmoid(self.logit(view, head))

    def tile_probs(self, head="adapt"):
        w, b = self.heads[head]
        p = sigmoid(self.tile_feats @ w + b)
        groups = defaultdict(list)
        for o, v in zip(self.tile_owner, p):
            groups[int(o)].append(v)
        return [np.array(groups[i]) for i in range(self.n)]


def metrics(y, p, thr):
    pred = p >= thr
    tp = np.sum(pred & (y == 1)); fn = np.sum(~pred & (y == 1))
    fp = np.sum(pred & (y == 0)); tn = np.sum(~pred & (y == 0))
    tpr = tp / max(tp + fn, 1); fpr = fp / max(fp + tn, 1)
    return {"acc": (tp + tn) / len(y), "tpr": tpr, "fpr": fpr, "bacc": (tpr + 1 - fpr) / 2,
            "auc": roc_auc_score(y, p) if len(set(y)) == 2 else float("nan")}


def tune_threshold(y, p):
    """Threshold maximizing balanced accuracy on dev (ties -> closest to 0.5)."""
    cands = np.unique(np.concatenate([p, [0.5]]))
    best = max(cands, key=lambda t: (metrics(y, p, t)["bacc"], -abs(t - 0.5)))
    return float(best)


def probe(Xdev, ydev):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    # pick C by inner CV on dev only
    best_c, best = 1.0, -1
    for c in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0):
        scores = []
        for tr, va in StratifiedKFold(4, shuffle=True, random_state=0).split(Xdev, ydev):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000)).fit(Xdev[tr], ydev[tr])
            scores.append(roc_auc_score(ydev[va], m.predict_proba(Xdev[va])[:, 1]))
        if np.mean(scores) > best:
            best, best_c = np.mean(scores), c
    clf.set_params(logisticregression__C=best_c)
    return clf.fit(Xdev, ydev)


def build_methods(D: Data):
    """Each method: f(dev_idx) -> dict(view_name -> prob array over all images)."""
    tiles = D.tile_probs()
    five = np.stack([D.prob(v) for v in ("center", "tl", "tr", "bl", "br")], 1)
    multiview = np.mean([D.view[v] for v in ("center", "flip", "resize", "tl", "tr", "bl", "br")], 0)
    fixed = lambda probs: (lambda dev: probs)  # noqa: E731

    def m_probe(dev):
        clf = probe(D.view["center"][dev], D.y[dev])
        return {"clean": clf.predict_proba(D.view["center"])[:, 1], "jpeg": clf.predict_proba(D.view["jpeg"])[:, 1]}

    def m_probe_aug(dev):
        X = np.concatenate([D.view["center"][dev], D.view["jpeg"][dev]])
        y = np.concatenate([D.y[dev], D.y[dev]])
        clf = probe(X, y)
        return {"clean": clf.predict_proba(D.view["center"])[:, 1], "jpeg": clf.predict_proba(D.view["jpeg"])[:, 1]}

    def m_probe_multiview(dev):
        clf = probe(multiview[dev], D.y[dev])
        return {"clean": clf.predict_proba(multiview)[:, 1]}

    def m_combo(dev):
        # multi-view features + JPEG-augmented training (jpeg view stands in for degraded copies)
        X = np.concatenate([multiview[dev], D.view["jpeg"][dev]])
        y = np.concatenate([D.y[dev], D.y[dev]])
        clf = probe(X, y)
        return {"clean": clf.predict_proba(multiview)[:, 1], "jpeg": clf.predict_proba(D.view["jpeg"])[:, 1]}

    def m_stack(dev):
        X = np.stack([D.logit("center"), logit(D.v12)], 1)
        clf = LogisticRegression(max_iter=1000).fit(X[dev], D.y[dev])
        return {"clean": clf.predict_proba(X)[:, 1]}

    pre, ad = D.logit("center", "pre"), D.logit("center", "adapt")
    pre_j, ad_j = D.logit("jpeg", "pre"), D.logit("jpeg", "adapt")
    return [
        ("B0", "원본 DDA 판정부 (참고)", fixed({"clean": sigmoid(pre), "jpeg": sigmoid(pre_j)})),
        ("B1", "팀 현재 모델 (추가학습 판정부, 중앙 크롭)", fixed({"clean": sigmoid(ad), "jpeg": sigmoid(ad_j)})),
        ("I1", "① 임계값 재조정 (B1 + dev에서 고른 임계값)", None),  # read from B1 'tuned' column
        ("I2a", "② 5영역 평균", fixed({"clean": five.mean(1)})),
        ("I2b", "② 5영역 최댓값", fixed({"clean": five.max(1)})),
        ("I2c", "② 5영역 중앙50% 가중", fixed({"clean": 0.5 * five[:, 0] + 0.5 * five[:, 1:].mean(1)})),
        ("I3a", "③ 짧은 변 336 리사이즈 후 크롭", fixed({"clean": D.prob("resize")})),
        ("I3b", "③ 전체 336x336 축소(비율 무시)", fixed({"clean": D.prob("squash")})),
        ("I4", "④ 멀티스케일 (중앙+리사이즈 평균)", fixed({"clean": (D.prob("center") + D.prob("resize")) / 2})),
        ("I5", "⑤ 좌우반전 TTA", fixed({"clean": (D.prob("center") + D.prob("flip")) / 2})),
        ("I6", "⑥ 판정부 앙상블 (원본+추가학습 logit 평균)", fixed({"clean": sigmoid((pre + ad) / 2), "jpeg": sigmoid((pre_j + ad_j) / 2)})),
        ("I7", "⑦ 판정부 재학습 (로지스틱 회귀, 특징 1024차원)", m_probe),
        ("I7b", "⑦+ 멀티뷰 평균 특징으로 판정부 재학습", m_probe_multiview),
        ("I8", "⑧ JPEG·축소 증강으로 판정부 재학습", m_probe_aug),
        ("I9", "⑨ 기존 v12 모델과 스태킹", m_stack),
        ("I10a", "⑩ 전체 타일 스캔 - 최댓값", fixed({"clean": np.array([t.max() for t in tiles])})),
        ("I10b", "⑩ 전체 타일 스캔 - 평균", fixed({"clean": np.array([t.mean() for t in tiles])})),
        ("I10c", "⑩ 전체 타일 스캔 - 상위2 평균", fixed({"clean": np.array([np.sort(t)[-2:].mean() for t in tiles])})),
        ("C1", "★ 조합: 멀티뷰 특징 + JPEG 증강 재학습", m_combo),
    ]


def main():
    D = Data(sys.argv[1], int(sys.argv[3]) if len(sys.argv) > 3 else 0)
    out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    strata = np.array([f"{y}_{g}" for y, g in zip(D.y, D.gen)])
    counts = defaultdict(int)
    for s in strata: counts[s] += 1
    strata = np.array([s if counts[s] >= 4 else f"{s.split('_')[0]}_rare" for s in strata])

    methods = build_methods(D)
    agg = defaultdict(lambda: defaultdict(list))
    per_gen = defaultdict(lambda: defaultdict(list))
    for seed in SEEDS:
        dev, test = train_test_split(np.arange(D.n), test_size=0.5, stratify=strata, random_state=seed)
        for key, _, fn in methods:
            if fn is None:
                continue
            res = fn(dev)
            for view, p in res.items():
                thr = tune_threshold(D.y[dev], p[dev])
                for mode, t in (("t05", 0.5), ("tuned", thr)):
                    for k, v in metrics(D.y[test], p[test], t).items():
                        agg[(key, view, mode)][k].append(v)
                agg[(key, view, "tuned")]["thr"].append(thr)
                if view == "clean":
                    for g in np.unique(D.gen[test]):
                        m = test[D.gen[test] == g]
                        for mode, t in (("t05", 0.5), ("tuned", thr)):
                            per_gen[(key, mode)][g].append(float(np.mean((p[m] >= t) == (D.y[m] == 1))))

    rows = []
    for key, name, _ in methods:
        src = "B1" if key == "I1" else key
        mode_main = "tuned" if key in ("I1", "I7", "I7b", "I8", "I9", "C1") else "t05"
        for view in ("clean", "jpeg"):
            r = agg.get((src, view, mode_main))
            if not r:
                continue
            rows.append({"key": key, "name": name, "view": view, "threshold": mode_main,
                         **{k: float(np.mean(v)) for k, v in r.items()},
                         **{k + "_sd": float(np.std(v)) for k, v in r.items()}})
    tuned_rows = []
    for (key, view, mode), r in agg.items():
        if mode == "tuned":
            tuned_rows.append({"key": key, "view": view, **{k: float(np.mean(v)) for k, v in r.items()}})
    gen_table = {f"{k}|{mode}": {g: float(np.mean(v)) for g, v in gs.items()} for (k, mode), gs in per_gen.items()}
    summary = {
        "n": int(D.n), "n_fake": int(D.y.sum()), "n_real": int((1 - D.y).sum()),
        "format_by_label": {lab: {f: int(np.sum((D.fmt == f) & (D.y == li))) for f in np.unique(D.fmt)}
                            for li, lab in ((0, "real"), (1, "fake"))},
        "rows": rows, "all_tuned": tuned_rows, "per_generator_accuracy": gen_table,
    }
    (out / "results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"n={D.n} (AI {D.y.sum()}, real {(1 - D.y).sum()}); format by label: {summary['format_by_label']}")
    print(f"{'key':5} {'view':5} {'thr':5} {'acc':>6} {'+-':>5} {'TPR':>6} {'FPR':>6} {'AUC':>6}  name")
    for r in rows:
        print(f"{r['key']:5} {r['view']:5} {r['threshold']:5} {r['acc']*100:6.1f} {r['acc_sd']*100:5.1f} "
              f"{r['tpr']*100:6.1f} {r['fpr']*100:6.1f} {r['auc']:6.3f}  {r['name']}")


if __name__ == "__main__":
    main()
