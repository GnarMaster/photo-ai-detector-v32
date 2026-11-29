"""Does scoring a standardized copy (50% downscale + JPEG q75 = the 'jpeg' view) close the gap
to unseen real sources? Train/test the D setup (ImageNet + Open Images) in two ways:
  as-is    : train on original + jpeg copies, score the original image (current approach)
  standard : train on jpeg copies only, score the jpeg copy (every input is normalized first)
Usage: python experiments/standardize_check.py <openfake.npz> <openimages.npz>
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import Data, sigmoid  # noqa: E402
from retrain_phone import probe_balanced  # noqa: E402

OF, OI = Data(sys.argv[1]), Data(sys.argv[2])
imnet, docci, fakes = np.where(OF.gen == "imagenet")[0], np.where(OF.gen == "docci")[0], np.where(OF.y == 1)[0]
w_t, b_t = OF.heads["adapt"]
rows = {}
for fold in range(5):
    im_tr, im_te = train_test_split(imnet, test_size=0.5, random_state=fold)
    oi_tr, oi_te = train_test_split(np.arange(OI.n), test_size=0.5, random_state=fold)
    f_tr, f_te = train_test_split(fakes, test_size=0.5, stratify=OF.gen[fakes], random_state=fold)
    for mode in ("as-is", "standard"):
        views = ("center", "jpeg") if mode == "as-is" else ("jpeg",)
        score_view = "center" if mode == "as-is" else "jpeg"
        Xr = np.concatenate([OF.view[v][im_tr] for v in views] + [OI.view[v][oi_tr] for v in views])
        Xf = np.concatenate([OF.view[v][f_tr] for v in views])
        clf = probe_balanced(np.concatenate([Xr, Xf]), np.r_[np.zeros(len(Xr)), np.ones(len(Xf))].astype(int))
        pr = lambda X: clf.predict_proba(X)[:, 1] >= .5  # noqa: E731
        r = rows.setdefault(mode, {})
        for name, X in (("Open Images 오탐", OI.view[score_view][oi_te]), ("DOCCI 오탐(처음 보는 출처)", OF.view[score_view][docci]),
                        ("ImageNet 오탐", OF.view[score_view][im_te]), ("AI 탐지", OF.view[score_view][f_te]),
                        ("GPT-image 탐지", OF.view[score_view][f_te[OF.gen[f_te] == "gpt-image-1.5"]]),
                        ("FLUX.2 탐지", OF.view[score_view][f_te[OF.gen[f_te] == "flux.2-klein-9b"]])):
            r.setdefault(name, []).append(pr(X).mean())
    r = rows.setdefault("team-standard", {})
    for name, X in (("Open Images 오탐", OI.view["jpeg"][oi_te]), ("DOCCI 오탐(처음 보는 출처)", OF.view["jpeg"][docci]),
                    ("ImageNet 오탐", OF.view["jpeg"][im_te]), ("AI 탐지", OF.view["jpeg"][f_te]),
                    ("GPT-image 탐지", OF.view["jpeg"][f_te[OF.gen[f_te] == "gpt-image-1.5"]]),
                    ("FLUX.2 탐지", OF.view["jpeg"][f_te[OF.gen[f_te] == "flux.2-klein-9b"]])):
        r.setdefault(name, []).append((sigmoid(X @ w_t + b_t) >= .5).mean())
labels = {"as-is": "D 원본 그대로 판정", "standard": "D 표준화 후 판정", "team-standard": "팀 모델+표준화"}
print(f"{'':28}" + "".join(f"{labels[m]:>18}" for m in rows))
for k in rows["as-is"]:
    print(f"{k:28}" + "".join(f"{np.mean(rows[m][k]) * 100:17.1f}%" for m in rows))
