"""Which real-photo sources must a retrained head see to stop false-flagging real photos?

5 folds. Every real source keeps a held-out part that is never trained on:
  ImageNet / Open Images: random half held out each fold;  VISION: 1/5 of phones held out;
  DOCCI: never trained on (always an unseen source).  AI images: half held out (by generator).
All training adds each image's 50%-downscale + JPEG q75 copy (JPEG augmentation).

  T  team head (no training)
  A  real = ImageNet
  D  real = ImageNet + Open Images products
  B  real = ImageNet + VISION phones            (only if VISION features given)
  E  real = ImageNet + Open Images + VISION     (only if VISION features given)

Usage: python experiments/retrain_real_sources.py <openfake.npz> <openimages.npz> <vision.npz|-> <out_dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import Data, sigmoid  # noqa: E402
from retrain_phone import probe_balanced  # noqa: E402


def main():
    OF, OI = Data(sys.argv[1]), Data(sys.argv[2])
    VS = Data(sys.argv[3]) if sys.argv[3] != "-" else None
    out = Path(sys.argv[4]); out.mkdir(parents=True, exist_ok=True)
    classes = None
    sel = Path(__file__).resolve().parents[1] / "data" / "openimages_selected.csv"
    if sel.exists():
        import csv
        cmap = {r["ImageID"]: r["cls"] for r in csv.DictReader(open(sel, encoding="utf-8"))}
        import pyarrow.parquet as pq  # noqa: F401  (names come from pack order = sorted file names)
        names = sorted(p.stem for p in (sel.parent / "openimages").glob("*.jpg"))
        classes = np.array([cmap.get(n, "?") for n in names]) if len(names) == OI.n else None

    imnet, docci = np.where(OF.gen == "imagenet")[0], np.where(OF.gen == "docci")[0]
    fakes = np.where(OF.y == 1)[0]
    if VS is not None:
        dev = np.array([g.split("-")[-1] for g in VS.gen]); vkind = np.array([g.split("-")[1] for g in VS.gen])
        groups = np.array_split(np.random.default_rng(0).permutation(np.array(sorted(set(dev)))), 5)
    w_t, b_t = OF.heads["adapt"]
    conds = ["T", "A", "D"] + (["B", "E"] if VS is not None else [])
    names = {"T": "팀 현재 모델", "A": "A 실제=ImageNet", "D": "D +Open Images 상품",
             "B": "B +VISION 폰", "E": "E +Open Images +VISION"}
    R = {c: {} for c in conds}
    oi_cls_fp = {c: {} for c in conds}

    def add(c, key, val):
        R[c].setdefault(key, []).append(float(val))

    for fold in range(5):
        im_tr, im_te = train_test_split(imnet, test_size=0.5, random_state=fold)
        oi_tr, oi_te = train_test_split(np.arange(OI.n), test_size=0.5, random_state=fold)
        f_tr, f_te = train_test_split(fakes, test_size=0.5, stratify=OF.gen[fakes], random_state=fold)
        tests = {"ImageNet(미학습 절반)": OF.view["center"][im_te], "Open Images(미학습 절반)": OI.view["center"][oi_te],
                 "DOCCI(처음 보는 출처)": OF.view["center"][docci]}
        if VS is not None:
            held = np.isin(dev, groups[fold]); v_tr = np.where(~held)[0]
            tests["VISION 폰 원본(미학습 기기)"] = VS.view["center"][held & (vkind == "nat")]
            tests["VISION 폰 WhatsApp(미학습 기기)"] = VS.view["center"][held & (vkind == "wa")]
        fake_tests = {"AI 탐지": OF.view["center"][f_te], "AI 탐지(재압축)": OF.view["jpeg"][f_te],
                      "FLUX.2 탐지": OF.view["center"][f_te[OF.gen[f_te] == "flux.2-klein-9b"]],
                      "GPT-image 탐지": OF.view["center"][f_te[OF.gen[f_te] == "gpt-image-1.5"]]}

        def evaluate(c, predict):
            for k, X in tests.items():
                if len(X):
                    add(c, k + " 오탐", np.mean(predict(X) >= .5))
            for k, X in fake_tests.items():
                add(c, k, np.mean(predict(X) >= .5))
            if classes is not None:
                p = predict(OI.view["center"][oi_te]) >= .5
                for cl in np.unique(classes):
                    m = classes[oi_te] == cl
                    oi_cls_fp[c].setdefault(cl, []).append(float(p[m].mean()) if m.any() else np.nan)

        evaluate("T", lambda X: sigmoid(X @ w_t + b_t))
        for c in conds[1:]:
            Xr = [OF.view["center"][im_tr], OF.view["jpeg"][im_tr]]
            if c in ("D", "E"):
                Xr += [OI.view["center"][oi_tr], OI.view["jpeg"][oi_tr]]
            if c in ("B", "E"):
                Xr += [VS.view["center"][v_tr], VS.view["jpeg"][v_tr]]
            Xr = np.concatenate(Xr)
            Xf = np.concatenate([OF.view["center"][f_tr], OF.view["jpeg"][f_tr]])
            clf = probe_balanced(np.concatenate([Xr, Xf]), np.r_[np.zeros(len(Xr)), np.ones(len(Xf))].astype(int))
            evaluate(c, lambda X, clf=clf: clf.predict_proba(X)[:, 1])
        print(f"fold {fold + 1}/5 done", flush=True)

    summary = {c: {k: float(np.mean(v)) for k, v in R[c].items()} for c in conds}
    cls_summary = {c: {k: float(np.nanmean(v)) for k, v in d.items()} for c, d in oi_cls_fp.items()}
    (out / "retrain_real_sources.json").write_text(json.dumps({"names": names, "summary": summary,
                                                               "openimages_fpr_by_class": cls_summary},
                                                              ensure_ascii=False, indent=1), encoding="utf-8")
    keys = list(summary["T"].keys())
    print("\n" + "지표".ljust(30) + "".join(f"{names[c][:14]:>16}" for c in conds))
    for k in keys:
        print(k.ljust(30) + "".join(f"{summary[c].get(k, float('nan')) * 100:15.1f}%" for c in conds))
    if classes is not None:
        print("\nOpen Images 상품 종류별 오탐 (미학습 절반)")
        for cl in sorted(cls_summary["T"]):
            print(f"  {cl:18}" + "".join(f"{cls_summary[c][cl] * 100:15.1f}%" for c in conds))


if __name__ == "__main__":
    main()
