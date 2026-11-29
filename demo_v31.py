"""v3.1 held-out evaluation on the demo benchmark (same split / groups as demo_benchmark.py).

v3.1 = max of standardized [LoRA v3.1 logit, MLP general, MLP edit]; MLPs trained on the TRAIN halves
with all 4 views (views_v31.py); DOCCI reals never used for training (unseen high-res test).
Thresholds from the validation halves over all 4 views ('ai' = best balanced accuracy).
Reports the usual demo accuracy plus per-view real false-AI rates / AI detection rates on the test halves.
Usage: python experiments/demo_v31.py <lora_v31_scores.npz> <out_dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as B  # noqa: E402
import demo_benchmark as DB  # noqa: E402
from views_v31 import N_VIEWS, VIEW_NAMES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ["OF", "OI", "GE", "OT", "RD"]


def load_all4():
    S = DB.load_all()
    for k, D in S.items():
        extra = np.load(ROOT / "data/features" / f"{DB.FILES[k]}_v23.npz")["ml"].astype(np.float32)
        D["ml"] = np.concatenate([D["ml"], extra], 1)
    return S


def not_docci(S, k, idx):
    return idx if k != "OF" else idx[S[k]["gen"][idx] != "docci"]


def pool(S, sp, part, with_edits):
    X, y = [], []
    for k in SRC:
        if k == "GE" and not with_edits:
            continue
        idx = not_docci(S, k, sp[k][part])
        for v in range(N_VIEWS):
            X.append(S[k]["ml"][idx, v]); y.append(S[k]["y"][idx])
    return np.concatenate(X), np.concatenate(y)


def main():
    cache = np.load(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    S = load_all4(); sp = DB.make_split(S); G = DB.groups(S, sp)
    fa = B.fit_mlp(*pool(S, sp, "tr", False), *pool(S, sp, "va", False))
    fe = B.fit_mlp(*pool(S, sp, "tr", True), *pool(S, sp, "va", True))

    def inputs(k, idx, v):
        return np.stack([cache[f"{k}_{v}"][idx], fa(S[k]["ml"][idx, v]), fe(S[k]["ml"][idx, v])], 1)

    va = [(k, not_docci(S, k, sp[k]["va"])) for k in SRC]
    Xv = np.concatenate([inputs(k, i, v) for k, i in va for v in range(N_VIEWS)])
    yv = np.concatenate([S[k]["y"][i] for k, i in va for v in range(N_VIEWS)])
    assert not np.isnan(Xv).any()
    mu, sd = Xv[yv == 0].mean(0), Xv[yv == 0].std(0) + 1e-6
    z = np.max((Xv - mu) / sd, 1)
    cands = np.quantile(z, np.linspace(0.01, 0.99, 400))
    accs = [((z[yv == 0] < t).mean() + (z[yv == 1] >= t).mean()) / 2 for t in cands]
    t_ai = float(cands[int(np.argmax(accs))])
    score = lambda k, i, v: np.max((inputs(k, i, v) - mu) / sd, 1) - t_ai  # noqa: E731

    res = DB.evaluate(score, G)
    print(f"v3.1 시연 정답률 {res['시연 정답률'] * 100:.1f}%", flush=True)
    # per-view robustness on test halves
    te = lambda k, m=None: sp[k]["te"] if m is None else sp[k]["te"][m(S[k])[sp[k]["te"]]]  # noqa: E731
    real_sets = {"고화질 원본(HR)": ("HR", te("HR")), "VISION 휴대폰": ("VS", te("VS")),
                 "Pexels": ("OT", te("OT", lambda D: D["gen"] == "pexels")), "OI 상품": ("OI", te("OI")),
                 "Reddit 실사진": ("RD", te("RD", lambda D: D["y"] == 0)),
                 "DOCCI(학습 제외 고화질)": ("OF", np.where(S["OF"]["gen"] == "docci")[0])}
    modern = lambda D: (D["y"] == 1) & np.array([any(m in g for m in DB.MODERN) for g in D["gen"]])  # noqa: E731
    ai_sets = {"최신 서비스": [("OF", te("OF", modern)), ("OT", te("OT", modern))],
               "GPT-image": [(k, te(k, lambda D: np.char.find(D["gen"].astype(str), "gpt-image") >= 0)) for k in ("OF", "OT")],
               "Reddit AI": [("RD", te("RD", lambda D: D["y"] == 1))], "AI 편집": [("GE", te("GE"))]}
    per_view = {}
    for v in range(N_VIEWS):
        row = {f"real 오탐: {n}": float(np.mean(score(k, i, v) >= 0)) for n, (k, i) in real_sets.items()}
        row.update({f"AI 탐지: {n}": float(np.mean(np.concatenate([score(k, i, v) >= 0 for k, i in parts if len(i)])))
                    for n, parts in ai_sets.items()})
        per_view[VIEW_NAMES[v]] = row
    info = {"t_ai": t_ai, "val_balanced_acc": float(max(accs)), "demo": res, "per_view": per_view}
    (out / "demo_v31.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = [f"v3.1 시연 정답률 {res['시연 정답률'] * 100:.1f}% (실사진 통과 {res['시연 실사진 통과율(그룹 평균)'] * 100:.1f}%, "
             f"AI 탐지 {res['시연 AI 탐지율(그룹 평균)'] * 100:.1f}%)", ""]
    lines += [k.ljust(40) + f"{v * 100:6.1f}%" for k, v in res.items()]
    lines += ["", "보기별 (테스트 절반)".ljust(32) + "".join(f"{n[:10]:>14}" for n in VIEW_NAMES)]
    for key in per_view[VIEW_NAMES[0]]:
        lines.append(key.ljust(32) + "".join(f"{per_view[n][key] * 100:13.1f}%" for n in VIEW_NAMES))
    txt = "\n".join(lines); (out / "demo_v31.txt").write_text(txt, encoding="utf-8"); print(txt)


if __name__ == "__main__":
    main()
