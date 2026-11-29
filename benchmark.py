"""Fixed benchmark for the 중고나라 single-photo task. One split, saved to benchmark_split.json,
used by every model so numbers are comparable.

Split (seed 0):
  real  ImageNet 50/50 train/test | Open Images products 50/50 by ImageID | DOCCI test-only (unseen source)
        VISION phones test-only (unseen source, if features given)
  AI    OpenFake 50/50 stratified by generator | SDXL edits follow their source photo's Open Images split
  val   20% of train (stratified) -> operating threshold = 95th percentile of val real scores (FPR 5%)
Every train image contributes its center view and its re-shared copy (50% downscale + JPEG q75).
Main numbers: test AUC, and detection/false-positive rates at the val-chosen threshold.

Usage: python experiments/benchmark.py <openfake_ml.npz> <openimages_ml.npz> <generated_ml.npz|-> <vision_ml.npz|-> <out_dir> [--models a,b,...]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FPR_TARGET = 0.05


def load(path):
    if path == "-":
        return None
    d = np.load(path)
    names = [str(n) for n in d["name"]]
    return {"ml": d["ml"].astype(np.float32), "last": d["last"].astype(np.float32), "y": d["label"].astype(int),
            "gen": d["gen"], "id": np.array([Path(n).stem.split("_")[-1] for n in names])}


def make_split(OF, OI, GE, VS):
    rng = 0
    of_fake = np.where(OF["y"] == 1)[0]
    f_tr, f_te = train_test_split(of_fake, test_size=0.5, stratify=OF["gen"][of_fake], random_state=rng)
    im = np.where(OF["gen"] == "imagenet")[0]
    im_tr, im_te = train_test_split(im, test_size=0.5, random_state=rng)
    oi_ids = np.array(sorted(set(OI["id"])))
    oi_tr_ids, _ = train_test_split(oi_ids, test_size=0.5, random_state=rng)
    oi_tr_ids = set(oi_tr_ids)
    oi_tr = np.array([i for i in range(len(OI["id"])) if OI["id"][i] in oi_tr_ids])
    oi_te = np.array([i for i in range(len(OI["id"])) if OI["id"][i] not in oi_tr_ids])
    split = {"of_fake_tr": f_tr, "of_fake_te": f_te, "im_tr": im_tr, "im_te": im_te,
             "docci": np.where(OF["gen"] == "docci")[0], "oi_tr": oi_tr, "oi_te": oi_te}
    if GE is not None:
        split["ge_tr"] = np.array([i for i in range(len(GE["id"])) if GE["id"][i] in oi_tr_ids])
        split["ge_te"] = np.array([i for i in range(len(GE["id"])) if GE["id"][i] not in oi_tr_ids])
    # validation carve-out from every train pool
    for k in [k for k in list(split) if k.endswith("_tr")]:
        tr, va = train_test_split(split[k], test_size=0.2, random_state=rng)
        split[k], split[k.replace("_tr", "_va")] = tr, va
    return split


def feats(D, idx, kind, view):
    if kind == "last":
        return D["last"][idx, view]
    if kind == "ml":
        return D["ml"][idx, view]
    if kind.startswith("layer"):  # layerK = only block K (cls+patch mean)
        k = int(kind[5:]); return D["ml"][idx, view, k * 2048:(k + 1) * 2048]
    if kind.startswith("cls"):  # cls-only from all layers
        return np.concatenate([D["ml"][idx, view, k * 2048:k * 2048 + 1024] for k in range(4)], 1)
    raise ValueError(kind)


def fit_linear(X, y):
    best_c, best = 0.1, -1
    for c in (0.003, 0.03, 0.3):
        s = []
        for tr, va in StratifiedKFold(3, shuffle=True, random_state=0).split(X, y):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000, class_weight="balanced")).fit(X[tr], y[tr])
            s.append(roc_auc_score(y[va], m.predict_proba(X[va])[:, 1]))
        if np.mean(s) > best:
            best, best_c = np.mean(s), c
    m = make_pipeline(StandardScaler(), LogisticRegression(C=best_c, max_iter=3000, class_weight="balanced")).fit(X, y)
    return lambda Z: m.decision_function(Z)


def fit_mlp(X, y, Xva, yva):
    dev = "cpu"
    mu, sd = X.mean(0), X.std(0) + 1e-6
    t = lambda A: torch.tensor((A - mu) / sd, dtype=torch.float32, device=dev)  # noqa: E731
    Xt, yt, Xv = t(X), torch.tensor(y, dtype=torch.float32), t(Xva)
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(X.shape[1], 256), torch.nn.GELU(),
                              torch.nn.Dropout(0.3), torch.nn.Linear(256, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
    pos_w = torch.tensor((1 - y).sum() / max(y.sum(), 1), dtype=torch.float32)
    best, best_state, bad = -1, None, 0
    for epoch in range(200):
        net.train()
        for b in torch.randperm(len(Xt)).split(256):
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(Xt[b]).squeeze(1), yt[b], pos_weight=pos_w)
            loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            auc = roc_auc_score(yva, net(Xv).squeeze(1).numpy())
        if auc > best + 1e-4:
            best, best_state, bad = auc, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 15:
                break
    net.load_state_dict(best_state); net.eval()
    return lambda Z: net(t(Z)).squeeze(1).detach().numpy()


def run(OF, OI, GE, VS, split, model, exclude_gen=None):
    kind, head, use_edits = model["feat"], model["head"], model.get("edits", False)
    def pool(prefix):
        parts = [(OF, split[f"im_{prefix}"], 0), (OI, split[f"oi_{prefix}"], 0)]
        fk = split[f"of_fake_{prefix}"]
        if exclude_gen and prefix in ("tr", "va"):
            fk = fk[OF["gen"][fk] != exclude_gen]
        parts.append((OF, fk, 1))
        if use_edits and GE is not None:
            parts.append((GE, split[f"ge_{prefix}"], 1))
        X = np.concatenate([feats(D, i, kind, v) for D, i, _ in parts for v in (0, 1)])
        y = np.concatenate([np.full(len(i), lab) for D, i, lab in parts for v in (0, 1)])
        return X, y
    if head == "team":
        hd = torch.load(ROOT / ".local/dda-head-adaptation/candidate-head.pt", map_location="cpu", weights_only=True)
        w, b = hd["weight"][0].numpy(), float(hd["bias"][0])
        score = lambda Z: Z @ w + b  # noqa: E731
    else:
        Xtr, ytr = pool("tr")
        Xva, yva = pool("va")
        score = fit_linear(Xtr, ytr) if head == "linear" else fit_mlp(Xtr, ytr, Xva, yva)
    Xva, yva = pool("va")
    s_va = score(Xva)
    thr = float(np.quantile(s_va[yva == 0], 1 - FPR_TARGET)) if model.get("thr") != "default" else 0.0
    groups = {
        "real: ImageNet": (OF, split["im_te"], 0, 0), "real: Open Images 상품": (OF if False else OI, split["oi_te"], 0, 0),
        "real: Open Images 상품(재압축)": (OI, split["oi_te"], 1, 0), "real: DOCCI(처음 보는 출처)": (OF, split["docci"], 0, 0),
        "AI: OpenFake": (OF, split["of_fake_te"], 0, 1), "AI: OpenFake(재압축)": (OF, split["of_fake_te"], 1, 1),
        "AI: FLUX.2": (OF, split["of_fake_te"][OF["gen"][split["of_fake_te"]] == "flux.2-klein-9b"], 0, 1),
        "AI: GPT-image": (OF, split["of_fake_te"][OF["gen"][split["of_fake_te"]] == "gpt-image-1.5"], 0, 1),
    }
    if GE is not None:
        te = split["ge_te"]
        groups["AI: 부분 편집(상품만)"] = (GE, te[GE["gen"][te] == "edit-local"], 0, 1)
        groups["AI: 전체 편집"] = (GE, te[GE["gen"][te] == "edit-global"], 0, 1)
        groups["AI: 편집(재압축)"] = (GE, te, 1, 1)
    if VS is not None:
        groups["real: VISION 폰(처음 보는 출처)"] = (VS, np.arange(len(VS["y"])), 0, 0)
    res = {"threshold": thr}
    scores_cache = {}
    for g, (D, idx, view, _) in groups.items():
        if len(idx) == 0:
            continue
        s = score(feats(D, idx, kind, view)); scores_cache[g] = s
        res[g] = float(np.mean(s >= thr))
    r_auc = np.concatenate([scores_cache["real: ImageNet"], scores_cache["real: Open Images 상품"]])
    f_keys = [k for k in scores_cache if k.startswith("AI:") and "재압축" not in k and k not in ("AI: FLUX.2", "AI: GPT-image")]
    f_auc = np.concatenate([scores_cache[k] for k in f_keys])
    res["AUC"] = float(roc_auc_score(np.r_[np.zeros(len(r_auc)), np.ones(len(f_auc))], np.r_[r_auc, f_auc]))
    if model.get("save"):
        res["_score_fn"] = score
    return res


MODELS = {
    "team@0.5": {"feat": "last", "head": "team", "thr": "default", "label": "팀 현재 모델 (기준 0.5)"},
    "team@fpr5": {"feat": "last", "head": "team", "label": "팀 현재 모델 (오탐5% 기준)"},
    "last-lin": {"feat": "last", "head": "linear", "label": "재학습 · 마지막층"},
    "last-lin+E": {"feat": "last", "head": "linear", "edits": True, "label": "재학습 · 마지막층 + 편집데이터"},
    "ml-lin": {"feat": "ml", "head": "linear", "label": "재학습 · 중간층 4개"},
    "ml-lin+E": {"feat": "ml", "head": "linear", "edits": True, "label": "재학습 · 중간층 4개 + 편집데이터"},
    "ml-mlp+E": {"feat": "ml", "head": "mlp", "edits": True, "label": "MLP · 중간층 4개 + 편집데이터"},
    "layer0+E": {"feat": "layer0", "head": "linear", "edits": True, "label": "층 6만 + 편집"},
    "layer1+E": {"feat": "layer1", "head": "linear", "edits": True, "label": "층 12만 + 편집"},
    "layer2+E": {"feat": "layer2", "head": "linear", "edits": True, "label": "층 18만 + 편집"},
    "layer3+E": {"feat": "layer3", "head": "linear", "edits": True, "label": "층 24만 + 편집"},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("of"); ap.add_argument("oi"); ap.add_argument("ge"); ap.add_argument("vs"); ap.add_argument("out")
    ap.add_argument("--models", default=",".join(MODELS)); ap.add_argument("--logo", action="store_true")
    args = ap.parse_args()
    OF, OI, GE, VS = load(args.of), load(args.oi), load(args.ge), load(args.vs)
    split = make_split(OF, OI, GE, VS)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark_split.json").write_text(json.dumps({k: [int(x) for x in v] for k, v in split.items()}), encoding="utf-8")
    results = {}
    for key in args.models.split(","):
        m = MODELS[key]
        if m.get("edits") and GE is None:
            continue
        t0 = time.time()
        results[key] = run(OF, OI, GE, VS, split, m)
        if args.logo and m["head"] != "team":
            for g, short in (("flux.2-klein-9b", "FLUX.2"), ("gpt-image-1.5", "GPT-image")):
                results[key][f"AI: {short} (학습에서 제외)"] = run(OF, OI, GE, VS, split, m, exclude_gen=g)[f"AI: {short}"]
        print(f"{key:12} done in {time.time() - t0:.0f}s", flush=True)
    (out / "benchmark_results.json").write_text(json.dumps({"models": {k: MODELS[k]["label"] for k in results},
                                                            "results": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    keys = []
    for r in results.values():
        keys += [k for k in r if k not in keys and k != "threshold" and not k.startswith("_")]
    print("\n" + "지표".ljust(34) + "".join(f"{k:>12}" for k in results))
    for k in keys:
        print(k.ljust(34) + "".join((f"{results[m].get(k, float('nan')):12.3f}" if k == "AUC" else f"{results[m].get(k, float('nan')) * 100:11.1f}%") for m in results))


if __name__ == "__main__":
    main()
