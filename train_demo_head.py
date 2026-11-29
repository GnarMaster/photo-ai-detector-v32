"""Fit the demo's experimental head (idea 8: JPEG-augmented linear probe) on all OpenFake features.

Saves raw-feature-space weights so the demo server needs no sklearn:  logit = feat @ w + b
Also records the dev-tuned threshold for the team head (idea 1) from evaluate.py results.
Usage: python experiments/train_demo_head.py <features.npz> <results.json> <out.npz>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import Data, probe  # noqa: E402

D = Data(sys.argv[1])
X = np.concatenate([D.view["center"], D.view["jpeg"]])
y = np.concatenate([D.y, D.y])
clf = probe(X, y)
scaler, lr = clf.named_steps["standardscaler"], clf.named_steps["logisticregression"]
w = lr.coef_[0] / scaler.scale_
b = float(lr.intercept_[0] - np.sum(lr.coef_[0] * scaler.mean_ / scaler.scale_))
check = 1 / (1 + np.exp(-(D.view["center"] @ w + b)))
assert np.allclose(check, clf.predict_proba(D.view["center"])[:, 1], atol=1e-4)

res = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
thr = next(r["thr"] for r in res["all_tuned"] if r["key"] == "B1" and r["view"] == "clean")
np.savez(sys.argv[3], w=w.astype(np.float32), b=np.float32(b), C=lr.C, team_tuned_threshold=np.float32(thr))
print(f"saved; C={lr.C}, team tuned threshold={thr:.3f}")
