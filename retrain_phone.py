"""Does adding diverse real phone photos (VISION, incl. real WhatsApp recompression) fix the
false-positive problem of a retrained head?

5 folds. Each fold holds out 4 of 20 VISION phones (never trained on), half of the AI images
(stratified by generator), and DOCCI is never trained on in A/B. All training adds the
50%-downscale + JPEG q75 copy of every training image (JPEG augmentation).

  A  real = ImageNet only                         (reproduces the earlier failure)
  B  real = ImageNet + VISION train phones (orig + WhatsApp)
  C  real = ImageNet + DOCCI + VISION train phones (everything we have; DOCCI not testable)
  T  team head (no training), threshold 0.5

Usage: python experiments/retrain_phone.py <openfake.npz> <vision.npz> <out_dir>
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
from evaluate import Data, sigmoid  # noqa: E402


def probe_balanced(X, y):
    best_c, best = 0.1, -1.0
    for c in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0):
        scores = []
        for tr, va in StratifiedKFold(4, shuffle=True, random_state=0).split(X, y):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000, class_weight="balanced"))
            m.fit(X[tr], y[tr])
            scores.append(roc_auc_score(y[va], m.predict_proba(X[va])[:, 1]))
        if np.mean(scores) > best:
            best, best_c = float(np.mean(scores)), c
    m = make_pipeline(StandardScaler(), LogisticRegression(C=best_c, max_iter=5000, class_weight="balanced"))
    return m.fit(X, y)


def main():
    OF, VS = Data(sys.argv[1]), Data(sys.argv[2])
    out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
    dev_of = np.array([g.split("-")[-1] for g in VS.gen])
    kind = np.array([g.split("-")[1] for g in VS.gen])  # nat / wa
    devices = np.array(sorted(set(dev_of)))
    rng = np.random.default_rng(0)
    groups = np.array_split(rng.permutation(devices), 5)
    fake_idx = np.where(OF.y == 1)[0]
    imnet, docci = np.where(OF.gen == "imagenet")[0], np.where(OF.gen == "docci")[0]
    w_team, b_team = OF.heads["adapt"]

    metrics_keys = ["phone_orig_fpr", "phone_wa_fpr", "docci_fpr", "fake_recall", "fake_recall_jpeg",
                    "flux_recall", "gpt_recall"]
    results = {k: {m: [] for m in metrics_keys} for k in ("T", "A", "B", "C")}
    for fold, held in enumerate(groups):
        test_dev = np.isin(dev_of, held)
        f_tr, f_te = train_test_split(fake_idx, test_size=0.5, stratify=OF.gen[fake_idx], random_state=fold)
        v_tr = np.where(~test_dev)[0]
        tests = {
            "phone_orig": VS.view["center"][test_dev & (kind == "nat")],
            "phone_wa": VS.view["center"][test_dev & (kind == "wa")],
            "docci": OF.view["center"][docci],
            "fake": OF.view["center"][f_te],
            "fake_jpeg": OF.view["jpeg"][f_te],
            "flux": OF.view["center"][f_te[OF.gen[f_te] == "flux.2-klein-9b"]],
            "gpt": OF.view["center"][f_te[OF.gen[f_te] == "gpt-image-1.5"]],
        }

        def record(key, predict):
            r = results[key]
            r["phone_orig_fpr"].append(np.mean(predict(tests["phone_orig"]) >= .5))
            r["phone_wa_fpr"].append(np.mean(predict(tests["phone_wa"]) >= .5))
            r["docci_fpr"].append(np.mean(predict(tests["docci"]) >= .5))
            r["fake_recall"].append(np.mean(predict(tests["fake"]) >= .5))
            r["fake_recall_jpeg"].append(np.mean(predict(tests["fake_jpeg"]) >= .5))
            r["flux_recall"].append(np.mean(predict(tests["flux"]) >= .5))
            r["gpt_recall"].append(np.mean(predict(tests["gpt"]) >= .5))

        record("T", lambda X: sigmoid(X @ w_team + b_team))
        for key, reals_of, use_vision in (("A", imnet, False), ("B", imnet, True), ("C", np.concatenate([imnet, docci]), True)):
            Xs = [OF.view["center"][reals_of], OF.view["jpeg"][reals_of], OF.view["center"][f_tr], OF.view["jpeg"][f_tr]]
            ys = [np.zeros(len(reals_of)), np.zeros(len(reals_of)), np.ones(len(f_tr)), np.ones(len(f_tr))]
            if use_vision:
                Xs += [VS.view["center"][v_tr], VS.view["jpeg"][v_tr]]
                ys += [np.zeros(len(v_tr)), np.zeros(len(v_tr))]
            clf = probe_balanced(np.concatenate(Xs), np.concatenate(ys).astype(int))
            record(key, lambda X, clf=clf: clf.predict_proba(X)[:, 1] if len(X) else np.array([]))
        print(f"fold {fold + 1}/5 done (held-out phones: {', '.join(held)})", flush=True)

    names = {"T": "팀 현재 모델", "A": "A 재학습: 실제=ImageNet만", "B": "B 재학습: +VISION 폰 사진",
             "C": "C 재학습: +VISION +DOCCI"}
    summary = {k: {m: float(np.mean(v)) for m, v in r.items()} for k, r in results.items()}
    (out / "retrain_phone.json").write_text(json.dumps({"names": names, "summary": summary,
                                                        "folds": {k: {m: [float(x) for x in v] for m, v in r.items()} for k, r in results.items()}},
                                                       ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{'':26} {'폰원본오탐':>8} {'폰WA오탐':>8} {'DOCCI오탐':>9} {'AI탐지':>7} {'AI탐지(JPEG)':>11} {'FLUX.2':>7} {'GPT':>6}")
    for k in ("T", "A", "B", "C"):
        s = summary[k]
        docci = "  (학습)" if k == "C" else f"{s['docci_fpr']*100:8.1f}"
        print(f"{names[k]:26} {s['phone_orig_fpr']*100:8.1f} {s['phone_wa_fpr']*100:8.1f} {docci:>9} "
              f"{s['fake_recall']*100:7.1f} {s['fake_recall_jpeg']*100:11.1f} {s['flux_recall']*100:7.1f} {s['gpt_recall']*100:6.1f}")


if __name__ == "__main__":
    main()
