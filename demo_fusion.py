"""Fuse the fine-tuned LoRA model with the frozen-feature MLP heads on the demo benchmark.

Inputs per image/view: LoRA logit (finetune_v3 cache), MLP general-head score A, MLP edit-head score E
(heads trained on the same train halves). Fusions compared, each thresholded on validation reals
(FPR 5%) or at the validation balanced-accuracy optimum:
  LoRA alone | MLP OR alone | max of margins (OR of all three) | logistic stacker on [LoRA, A, E]
Usage: python experiments/demo_fusion.py <lora_v3_scores.npz> <out_dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as B  # noqa: E402
import demo_benchmark as DB  # noqa: E402

SRC = ["OF", "OI", "GE", "OT", "RD"]


def main():
    cache = np.load(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    S = DB.load_all(); sp = DB.make_split(S); G = DB.groups(S, sp)
    XA, yA, _ = DB.pool(S, sp, "tr", SRC, 0.0); XE, yE, _ = DB.pool(S, sp, "tr", SRC, 1.0)
    vA, vyA, _ = DB.pool(S, sp, "va", SRC, 0.0); vE, vyE, _ = DB.pool(S, sp, "va", SRC, 1.0)
    fa, fe = B.fit_mlp(XA, yA, vA, vyA), B.fit_mlp(XE, yE, vE, vyE)

    def inputs(k, idx, v):
        return np.stack([cache[f"{k}_{v}"][idx], fa(S[k]["ml"][idx, v]), fe(S[k]["ml"][idx, v])], 1)

    va_parts = [(k, sp[k]["va"]) for k in SRC if len(sp[k]["va"])]
    Xv = np.concatenate([inputs(k, i, v) for k, i in va_parts for v in (0, 1)])
    yv = np.concatenate([S[k]["y"][i] for k, i in va_parts for v in (0, 1)])
    assert not np.isnan(Xv).any()

    def thresholds(sv, rule):
        if rule == "fpr5":
            return float(np.quantile(sv[yv == 0], 0.95))
        cands = np.quantile(sv, np.linspace(0.01, 0.99, 300))
        accs = [((sv[yv == 0] < t).mean() + (sv[yv == 1] >= t).mean()) / 2 for t in cands]
        return float(cands[int(np.argmax(accs))])

    # per-input standardization on val reals so margins are comparable for the max-rule
    mu, sd = Xv[yv == 0].mean(0), Xv[yv == 0].std(0) + 1e-6
    st = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))
    cv_st = cross_val_predict(st, Xv, yv, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="decision_function")
    st.fit(Xv, yv)
    fusions = {
        "LoRA 단독": (lambda X: X[:, 0], None),
        "MLP OR 단독": (lambda X: np.max((X[:, 1:] - mu[1:]) / sd[1:], 1), None),
        "LoRA + MLP (최댓값)": (lambda X: np.max((X - mu) / sd, 1), None),
        "LoRA + MLP (학습 결합)": (lambda X: st.decision_function(X), cv_st),
    }
    results = {}
    for name, (fn, cv_scores) in fusions.items():
        sv = cv_scores if cv_scores is not None else fn(Xv)
        for rule in ("fpr5", "balanced"):
            t = thresholds(sv, rule)
            results[f"{name} / {rule}"] = DB.evaluate(lambda k, i, v, fn=fn, t=t: fn(inputs(k, i, v)) - t, G)
            print(f"{name} / {rule}: {results[f'{name} / {rule}']['시연 정답률'] * 100:.1f}%", flush=True)
    (out / "fusion_results.json").write_text(json.dumps({"results": results, "stacker_coef": st[-1].coef_[0].tolist()},
                                                        ensure_ascii=False, indent=1), encoding="utf-8")
    names = list(results); keys = list(results[names[0]])
    lines = ["지표".ljust(36) + "".join(f"{i + 1:>8}" for i in range(len(names)))]
    lines += [k.ljust(36) + "".join(f"{results[n][k] * 100:7.1f}%" for n in names) for k in keys]
    lines += [""] + [f"{i + 1}: {n}" for i, n in enumerate(names)] + ["", f"stacker coef (std): {np.round(st[-1].coef_[0], 2).tolist()}"]
    txt = "\n".join(lines); (out / "fusion_results.txt").write_text(txt, encoding="utf-8"); print(txt)


if __name__ == "__main__":
    main()
