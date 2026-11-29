"""Train the shipping v3.1 fusion (held-out numbers: demo_v31.py / stress_v31.py).

v3.1 = v3 with compression/scale-robust training: 4 views per image (views_v31.py) for the MLPs and
thresholds, and the LoRA from finetune_v31.py. Otherwise identical to v3 (described below).

v3 = max of three standardized scores, all from the DDA backbone:
  lora    : DDA with LoRA + head fine-tuned by finetune_v3.py (experiments/results/finetune_v3/lora_v3.pt)
  general : MLP on frozen 4-layer features (official DDA weights), real vs AI images, no edit data
  edit    : same MLP with SDXL AI edits added
The MLPs are retrained here on every image outside the validation halves (train + test halves of all
sources, plus the test-only high-res originals and VISION phones). Validation halves (never trained on
by LoRA or these MLPs, except MLP early stopping) give the standardization and the thresholds:
  'ai'     : best balanced accuracy on validation
  'review' : 85th percentile of validation real photos (15% of real photos reach 'review' or above)
Output: experiments/results/v3_heads.pt

Usage: python experiments/train_v31.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_benchmark as DB  # noqa: E402
from demo_v31 import load_all4  # noqa: E402
from views_v31 import N_VIEWS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/results/v31_heads.pt"
CACHE = ROOT / "experiments/results/finetune_v31/lora_v31_scores.npz"
SRC = ["OF", "OI", "GE", "OT", "RD", "HR", "VS"]


def make_mlp(d):
    return torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(d, 256), torch.nn.GELU(),
                               torch.nn.Dropout(0.3), torch.nn.Linear(256, 1))


def train_mlp(X, y, Xv, yv, seed=0):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    t = lambda A: torch.tensor((A - mu) / sd, dtype=torch.float32)  # noqa: E731
    Xt, yt, Xvt = t(X), torch.tensor(y, dtype=torch.float32), t(Xv)
    torch.manual_seed(seed)
    net = make_mlp(X.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
    pos_w = torch.tensor((1 - y).sum() / max(y.sum(), 1), dtype=torch.float32)
    best, state, bad = -1, None, 0
    for epoch in range(200):
        net.train()
        for b in torch.randperm(len(Xt)).split(256):
            opt.zero_grad()
            torch.nn.functional.binary_cross_entropy_with_logits(net(Xt[b]).squeeze(1), yt[b], pos_weight=pos_w).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            auc = roc_auc_score(yv, net(Xvt).squeeze(1).numpy())
        if auc > best + 1e-4:
            best, state, bad = auc, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 15:
                break
    net.load_state_dict(state); net.eval()
    fn = lambda Z: net(t(Z)).squeeze(1).detach().numpy()  # noqa: E731
    return {"state": state, "mu": torch.tensor(mu), "sd": torch.tensor(sd)}, fn, best


def main():
    S = load_all4(); sp = DB.make_split(S)
    cache = np.load(CACHE)

    def pool(parts_key, with_edits):
        X, y = [], []
        for k in SRC:
            idx = sp[k]["va"] if parts_key == "va" else np.r_[sp[k]["tr"], sp[k]["te"]].astype(int)
            if (k == "GE" and not with_edits) or not len(idx):
                continue
            for v in range(N_VIEWS):
                X.append(S[k]["ml"][idx, v]); y.append(S[k]["y"][idx])
        return np.concatenate(X), np.concatenate(y)

    heads = {}
    fns = {}
    for name, edits in (("general", False), ("edit", True)):
        X, y = pool("fit", edits); Xv, yv = pool("va", edits)
        heads[name], fns[name], auc = train_mlp(X, y, Xv, yv)
        print(f"MLP {name}: n={len(y)}, val AUC {auc:.4f}", flush=True)

    # validation inputs for standardization + thresholds (all sources with a val half, both views)
    rows = [(k, sp[k]["va"]) for k in SRC if len(sp[k]["va"])]
    Xv = np.concatenate([np.stack([cache[f"{k}_{v}"][i], fns["general"](S[k]["ml"][i, v]), fns["edit"](S[k]["ml"][i, v])], 1)
                         for k, i in rows for v in range(N_VIEWS)])
    yv = np.concatenate([S[k]["y"][i] for k, i in rows for v in range(N_VIEWS)])
    assert not np.isnan(Xv).any()
    mu, sd = Xv[yv == 0].mean(0), Xv[yv == 0].std(0) + 1e-6
    z = np.max((Xv - mu) / sd, 1)
    cands = np.quantile(z, np.linspace(0.01, 0.99, 400))
    accs = [((z[yv == 0] < t).mean() + (z[yv == 1] >= t).mean()) / 2 for t in cands]
    t_ai = float(cands[int(np.argmax(accs))])
    t_review = float(min(np.quantile(z[yv == 0], 0.85), t_ai))
    info = {"t_ai": t_ai, "t_review": t_review, "val_balanced_acc": float(max(accs)),
            "val_real_fpr_at_ai": float((z[yv == 0] >= t_ai).mean()), "val_ai_tpr_at_ai": float((z[yv == 1] >= t_ai).mean())}
    print(json.dumps(info, indent=1), flush=True)
    torch.save({"general": heads["general"], "edit": heads["edit"], "fuse_mu": torch.tensor(mu), "fuse_sd": torch.tensor(sd),
                "t_ai": t_ai, "t_review": t_review, "layers": [5, 11, 17, 23], "hidden": 256,
                "lora_weights": "experiments/results/finetune_v31/lora_v31.pt", "info": info}, OUT)
    OUT.with_suffix(".json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
