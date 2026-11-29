"""Compare fusions of v3 / v3.1 components on equal footing (all held-out test halves, 4 views each).

Components (all trained on TRAIN halves only):
  L3  v3 LoRA (finetune_v3)          L31 v3.1 LoRA (finetune_v31, robust augmentation, no DOCCI)
  A3/E3   MLP heads on views 0-1 (v3 recipe)      A31/E31 MLP heads on views 0-3, no DOCCI (v3.1 recipe)
Fusion = max of components standardized on validation reals; threshold rules:
  bal4 : best balanced accuracy over validation views 0-3     bal01: same over views 0-1
  fpr  : validation real FPR (all 4 views) <= 6%
Metrics: demo accuracy as in demo_benchmark (originals; re-shared view for the recompressed-AI group),
demo-style accuracy with EVERY group seen through view v (v = 0..3), and DOCCI false-AI rate.
Usage: python experiments/fusion_v31.py <out_dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as B  # noqa: E402
import demo_benchmark as DB  # noqa: E402
import demo_v31 as D31  # noqa: E402
from views_v31 import N_VIEWS, VIEW_NAMES  # noqa: E402

RES = Path(__file__).resolve().parents[1] / "experiments/results"
SRC = ["OF", "OI", "GE", "OT", "RD"]


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    S = D31.load_all4(); sp = DB.make_split(S); G = DB.groups(S, sp)
    c3 = dict(np.load(RES / "finetune_v3/lora_v3_scores.npz")); c3.update(np.load(RES / "finetune_v3/lora_v3_scores_v23.npz"))
    c31 = np.load(RES / "finetune_v31/lora_v31_scores.npz")

    def pool01(part, edits):
        X, y, _ = DB.pool(S, sp, part, SRC, 1.0 if edits else 0.0)
        return X, y
    A3, E3 = B.fit_mlp(*pool01("tr", False), *pool01("va", False)), B.fit_mlp(*pool01("tr", True), *pool01("va", True))
    pool4 = lambda p, e: D31.pool(S, sp, p, e)  # noqa: E731
    A31, E31 = B.fit_mlp(*pool4("tr", False), *pool4("va", False)), B.fit_mlp(*pool4("tr", True), *pool4("va", True))
    comp = {"L3": lambda k, i, v: c3[f"{k}_{v}"][i], "L31": lambda k, i, v: c31[f"{k}_{v}"][i],
            "A3": lambda k, i, v: A3(S[k]["ml"][i, v]), "E3": lambda k, i, v: E3(S[k]["ml"][i, v]),
            "A31": lambda k, i, v: A31(S[k]["ml"][i, v]), "E31": lambda k, i, v: E31(S[k]["ml"][i, v])}
    memo = {}

    def get(name, k, i, v):
        key = (name, k, v)
        if key not in memo:
            idx = np.arange(len(S[k]["y"]))
            vals = np.full(len(idx), np.nan, np.float32)
            ok = ~np.isnan(c3[f"{k}_{v}"]) & ~np.isnan(c31[f"{k}_{v}"])
            vals[ok] = comp[name](k, idx[ok], v)
            memo[key] = vals
        return memo[key][i]

    va = [(k, D31.not_docci(S, k, sp[k]["va"])) for k in SRC]
    yv_by_view = {v: np.concatenate([S[k]["y"][i] for k, i in va]) for v in range(N_VIEWS)}
    combos = {"v3 (L3+A3+E3)": ["L3", "A3", "E3"], "v3.1 (L31+A31+E31)": ["L31", "A31", "E31"],
              "L3+A31+E31": ["L3", "A31", "E31"], "L3+L31+A31+E31": ["L3", "L31", "A31", "E31"],
              "L31+A3+E3+A31+E31": ["L31", "A3", "E3", "A31", "E31"], "전부 (6개)": ["L3", "L31", "A3", "E3", "A31", "E31"]}
    te = lambda k, m=None: sp[k]["te"] if m is None else sp[k]["te"][m(S[k])[sp[k]["te"]]]  # noqa: E731
    docci = ("OF", te("OF", lambda D: D["gen"] == "docci"))
    results = {}
    for cname, names in combos.items():
        X = {v: np.concatenate([np.stack([get(n, k, i, v) for n in names], 1) for k, i in va]) for v in range(N_VIEWS)}
        Xr = np.concatenate([X[v][yv_by_view[v] == 0] for v in range(N_VIEWS)])
        mu, sd = Xr.mean(0), Xr.std(0) + 1e-6
        zf = lambda A: np.max((A - mu) / sd, 1)  # noqa: E731
        rules = {}
        for rname, views in (("bal4", range(N_VIEWS)), ("bal01", (0, 1))):
            z = np.concatenate([zf(X[v]) for v in views]); y = np.concatenate([yv_by_view[v] for v in views])
            cands = np.quantile(z, np.linspace(0.01, 0.99, 400))
            rules[rname] = float(cands[int(np.argmax([((z[y == 0] < t).mean() + (z[y == 1] >= t).mean()) / 2 for t in cands]))])
        zr = zf(Xr); rules["fpr6"] = float(np.quantile(zr, 0.94))
        for rname, t in rules.items():
            score = lambda k, i, v, names=names, t=t: np.max((np.stack([get(n, k, i, v) for n in names], 1) - mu) / sd, 1) - t
            r = {"시연 정답률": DB.evaluate(score, G)["시연 정답률"]}
            for v in range(N_VIEWS):
                Gv = {g: [(k, i, v) for k, i, _ in parts] for g, parts in G.items()}
                ev = DB.evaluate(score, Gv)
                r[f"보기{v} 정답률"] = ev["시연 정답률"]; r[f"보기{v} 실사진통과"] = ev["시연 실사진 통과율(그룹 평균)"]; r[f"보기{v} AI탐지"] = ev["시연 AI 탐지율(그룹 평균)"]
            r["4보기 평균 정답률"] = float(np.mean([r[f"보기{v} 정답률"] for v in range(N_VIEWS)]))
            r["DOCCI 오탐(원본)"] = float(np.mean(score(*docci, 0) >= 0)); r["DOCCI 오탐(WEBP)"] = float(np.mean(score(*docci, 2) >= 0))
            results[f"{cname} / {rname}"] = r
            print(f"{cname:22} {rname:6} 시연 {r['시연 정답률'] * 100:5.1f}  4보기평균 {r['4보기 평균 정답률'] * 100:5.1f}  "
                  + "  ".join(f"v{v} {r[f'보기{v} 정답률'] * 100:5.1f}({r[f'보기{v} 실사진통과'] * 100:4.1f}/{r[f'보기{v} AI탐지'] * 100:4.1f})" for v in range(N_VIEWS))
                  + f"  DOCCI {r['DOCCI 오탐(원본)'] * 100:4.1f}/{r['DOCCI 오탐(WEBP)'] * 100:4.1f}", flush=True)
    (out / "fusion_v31.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print("views:", VIEW_NAMES)


if __name__ == "__main__":
    main()
