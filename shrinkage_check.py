"""Can a lower-capacity retrained head keep generator gains without the real-source shortcut?

Variants (all evaluated with real-source holdout and leave-one-generator-out):
  - L2 probe with fixed small C (strong regularization)
  - Shrinkage head: team head + small correction  w = w_adapt + delta, delta penalized (L2) toward 0
Usage: python experiments/shrinkage_check.py <features.npz>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import Data  # noqa: E402


def shrink_head(X, y, w0, b0, lam, epochs=300):
    """Fit w = w0 + d, b = b0 + db with loss BCE + lam*||d||^2 (features standardized per dev)."""
    Xt = torch.tensor(X, dtype=torch.float32); yt = torch.tensor(y, dtype=torch.float32)
    d = torch.zeros(X.shape[1], requires_grad=True); db = torch.zeros(1, requires_grad=True)
    w0t = torch.tensor(w0, dtype=torch.float32)
    opt = torch.optim.LBFGS([d, db], max_iter=epochs, line_search_fn="strong_wolfe")
    pos_w = (1 - yt).sum() / yt.sum().clamp_min(1)

    def closure():
        opt.zero_grad()
        z = Xt @ (w0t + d) + b0 + db
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, yt, pos_weight=pos_w) + lam * (d ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return (w0t + d).detach().numpy(), float(b0 + db.item())


def l2_probe(X, y, C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced")).fit(X, y)


def evaluate_variant(name, fit, full: Data, hi: Data, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    fakes = rng.permutation(np.where(full.y == 1)[0])
    ftr, fte = fakes[: len(fakes) // 2], fakes[len(fakes) // 2:]
    parts = []
    for seen, unseen in (("imagenet", "docci"), ("docci", "imagenet")):
        tr = np.concatenate([np.where(full.gen == seen)[0], ftr])
        X = full.view["center"]
        pred = fit(X[tr], full.y[tr])
        ru = np.where(full.gen == unseen)[0]
        parts.append(f"{seen}→{unseen} 오탐 {np.mean(pred(X[ru]) >= .5)*100:4.1f}% 탐지 {np.mean(pred(X[fte]) >= .5)*100:4.1f}%")
    real = np.where(hi.y == 0)[0]
    logo = []
    for g in ("flux.2-klein-9b", "gpt-image-1.5"):
        perm = rng.permutation(real)
        tr = np.concatenate([perm[: len(perm) // 2], np.where((hi.gen != g) & (hi.y == 1))[0]])
        pred = fit(hi.view["center"][tr], hi.y[tr])
        fg = np.where(hi.gen == g)[0]
        logo.append(f"{g.split('-')[0]} {np.mean(pred(hi.view['center'][fg]) >= .5)*100:4.1f}%")
    print(f"{name:28} | {' | '.join(parts)} | 처음 보는 생성기: {', '.join(logo)}", flush=True)


def main():
    full = Data(sys.argv[1]); hi = Data(sys.argv[1], min_side=672)
    w0, b0 = full.heads["adapt"]
    evaluate_variant("B1 팀 현재 (학습 없음)", lambda X, y: (lambda Z: 1 / (1 + np.exp(-(Z @ w0 + b0)))), full, hi)
    for C in (1e-4, 1e-3, 1e-2):
        evaluate_variant(f"L2 재학습 C={C:g}", lambda X, y, C=C: (lambda m: (lambda Z: m.predict_proba(Z)[:, 1]))(l2_probe(X, y, C)), full, hi)
    for lam in (10.0, 1.0, 0.1):
        def fit(X, y, lam=lam):
            w, b = shrink_head(X, y, w0, b0, lam)
            return lambda Z: 1 / (1 + np.exp(-np.clip(Z @ w + b, -40, 40)))
        evaluate_variant(f"축소 보정 head λ={lam:g}", fit, full, hi)


if __name__ == "__main__":
    main()
