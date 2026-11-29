"""Demo-scenario benchmark: people upload their own phone photos or AI images they made (ChatGPT,
Gemini, Midjourney ...) to the deployed site. "정답률" = accuracy on a 50/50 mix of real and AI uploads
= (real photos passed + AI images caught) / 2, each side pooled over the demo-like groups below.

Sources (features from extract_multilayer.py, both views: original + re-shared copy):
  OF  OpenFake core/test   reals ImageNet, DOCCI; many generators
  OT  OpenFake core/train  reals LAION, Pexels (high-quality photos); 30+ generators
  RD  OpenFake reddit      in-the-wild real + AI images shared on Reddit
  OI  Open Images product photos (1024px)     GE  SDXL AI edits of OI photos
  HR  Open Images ORIGINAL-resolution photos  VS  VISION phone photos   (both test-only)
Every source is split 50/50 (OI/GE grouped by ImageID); 20% of each train half is validation.
Recipes differ only in which sources' TRAIN halves they may use; all are tested on the same test halves.

Usage: python experiments/demo_benchmark.py <out_dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as B  # noqa: E402
from final_candidates import fit_weighted  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
F = ROOT / "data/features"
FILES = {"OF": "openfake_ml", "OT": "oftrain_ml", "RD": "reddit_ml", "OI": "openimages_ml", "GE": "generated_ml",
         "HR": "oi_hires_ml", "VS": "vision_ml"}
MODERN = ("gpt-image", "nano-banana", "imagen", "midjourney", "dalle", "ideogram", "seedream", "flux-1.1-pro", "mystic")


def load_all():
    S = {k: B.load(str(F / f"{v}.npz")) for k, v in FILES.items() if (F / f"{v}.npz").exists()}
    for D in S.values():
        D["gen"] = np.array([str(g) for g in D["gen"]])
    return S


def make_split(S):
    sp = {}
    for k, D in S.items():
        n = len(D["y"])
        if k in ("HR", "VS"):
            sp[k] = {"tr": np.zeros(0, int), "va": np.zeros(0, int), "te": np.arange(n)}
            continue
        if k in ("OI", "GE"):  # group by Open Images ImageID so an edit and its source stay together
            ids = np.array(sorted(set(S["OI"]["id"])))
            tr_ids, _ = train_test_split(ids, test_size=0.5, random_state=0)
            tr_ids = set(tr_ids)
            tr = np.array([i for i in range(n) if D["id"][i] in tr_ids]); te = np.array([i for i in range(n) if D["id"][i] not in tr_ids])
        else:
            strat = np.array([f"{y}-{g}" if np.sum((D["y"] == y) & (D["gen"] == g)) >= 4 else str(y) for y, g in zip(D["y"], D["gen"])])
            tr, te = train_test_split(np.arange(n), test_size=0.5, random_state=0, stratify=strat)
        tr, va = train_test_split(tr, test_size=0.2, random_state=0)
        sp[k] = {"tr": tr, "va": va, "te": te}
    return sp


def groups(S, sp):
    def te(k, mask=None):
        idx = sp[k]["te"]
        return idx if mask is None else idx[mask(S[k])[idx]]
    real = lambda D: D["y"] == 0  # noqa: E731
    fake = lambda D: D["y"] == 1  # noqa: E731
    modern = lambda D: (D["y"] == 1) & np.array([any(m in g for m in MODERN) for g in D["gen"]])  # noqa: E731
    G = {
        # demo reals: what people photograph with their phones
        "real: 고화질 원본(Open Images 원본)": ("HR", te("HR"), 0, 0) if "HR" in S else None,
        "real: VISION 휴대폰": ("VS", te("VS"), 0, 0),
        "real: Pexels 고화질": ("OT", te("OT", lambda D: D["gen"] == "pexels"), 0, 0),
        "real: Open Images 상품": ("OI", te("OI"), 0, 0),
        "real: Reddit 실사진": ("RD", te("RD", real), 0, 0),
        "real: DOCCI 고화질": ("OF", te("OF", lambda D: D["gen"] == "docci"), 0, 0),
        "real: LAION(웹 사진)": ("OT", te("OT", lambda D: D["gen"] == "laion"), 0, 0),
        "real: ImageNet": ("OF", te("OF", lambda D: D["gen"] == "imagenet"), 0, 0),
        # demo AI: images people make themselves with current tools
        "AI: 최신 서비스(GPT·Gemini·Imagen·MJ 등)": None,
        "AI: GPT-image": None,
        "AI: Gemini(nano-banana)": None,
        "AI: Reddit 실제 유통 AI": ("RD", te("RD", fake), 0, 1),
        "AI: AI 편집 사진": ("GE", te("GE"), 0, 1),
        "AI: 기타 생성기(OpenFake)": None,
        "AI: 재압축 AI(카톡 전송 가정)": None,
    }
    multi = {
        "AI: 최신 서비스(GPT·Gemini·Imagen·MJ 등)": [("OF", te("OF", modern), 0), ("OT", te("OT", modern), 0)],
        "AI: GPT-image": [(k, te(k, lambda D: np.char.find(D["gen"].astype(str), "gpt-image") >= 0), 0) for k in ("OF", "OT")],
        "AI: Gemini(nano-banana)": [(k, te(k, lambda D: np.char.find(D["gen"].astype(str), "nano-banana") >= 0), 0) for k in ("OF", "OT")],
        "AI: 기타 생성기(OpenFake)": [(k, te(k, lambda D: fake(D) & ~modern(D)), 0) for k in ("OF", "OT")],
        "AI: 재압축 AI(카톡 전송 가정)": [(k, te(k, fake), 1) for k in ("OF", "OT", "RD")],
    }
    out = {}
    for g, v in G.items():
        if g in multi:
            out[g] = multi[g]
        elif v is not None and len(v[1]):
            out[g] = [(v[0], v[1], v[2])]
    return out


DEMO_REAL = ["real: 고화질 원본(Open Images 원본)", "real: VISION 휴대폰", "real: Pexels 고화질", "real: Open Images 상품", "real: Reddit 실사진"]
DEMO_AI = ["AI: 최신 서비스(GPT·Gemini·Imagen·MJ 등)", "AI: Reddit 실제 유통 AI", "AI: AI 편집 사진"]

RECIPES = {
    "v2 방식 (기존 데이터만)": {"sources": ["OF", "OI", "GE"], "mode": "or"},
    "v3 단일 판정부 (+OpenFake train)": {"sources": ["OF", "OI", "GE", "OT"], "mode": "single"},
    "v3 OR (+OpenFake train)": {"sources": ["OF", "OI", "GE", "OT"], "mode": "or"},
    "v3 OR (+train +Reddit)": {"sources": ["OF", "OI", "GE", "OT", "RD"], "mode": "or"},
    "v3 단일 (+train +Reddit)": {"sources": ["OF", "OI", "GE", "OT", "RD"], "mode": "single"},
}


def pool(S, sp, part, sources, edits_w):
    X, y, w = [], [], []
    for k in sources:
        idx = sp[k][part]
        if not len(idx):
            continue
        wt = edits_w if k == "GE" else 1.0
        if wt == 0:
            continue
        for v in (0, 1):
            X.append(S[k]["ml"][idx, v]); y.append(S[k]["y"][idx]); w.append(np.full(len(idx), wt))
    return np.concatenate(X), np.concatenate(y), np.concatenate(w)


def train_recipe(S, sp, rec):
    """Returns score_fn(source, idx, view) -> margin (>= 0 means AI) and threshold info."""
    if rec["mode"] == "single":
        m = fit_weighted(*pool(S, sp, "tr", rec["sources"], 1.0))
        Xv, yv, _ = pool(S, sp, "va", rec["sources"], 1.0)
        t = np.quantile(m.decision_function(Xv[yv == 0]), 0.95)
        return lambda k, i, v: m.decision_function(S[k]["ml"][i, v]) - t
    A = fit_weighted(*pool(S, sp, "tr", rec["sources"], 0.0))
    E = fit_weighted(*pool(S, sp, "tr", rec["sources"], 1.0))
    Xv, yv, _ = pool(S, sp, "va", rec["sources"], 1.0)
    sa, se = A.decision_function(Xv[yv == 0]), E.decision_function(Xv[yv == 0])
    best = None
    for q in np.linspace(0.002, 0.05, 80):
        ta, te_ = np.quantile(sa, 1 - q), np.quantile(se, 1 - q)
        if np.mean((sa >= ta) | (se >= te_)) <= 0.05:
            best = (ta, te_)
    ta, te_ = best
    return lambda k, i, v: np.maximum(A.decision_function(S[k]["ml"][i, v]) - ta, E.decision_function(S[k]["ml"][i, v]) - te_)


def evaluate(score, G):
    res, flags = {}, {}
    for g, parts in G.items():
        f = np.concatenate([score(k, i, v) >= 0 for k, i, v in parts if len(i)]) if any(len(i) for _, i, _ in parts) else np.zeros(0)
        flags[g] = f
        res[g] = float(np.mean(f)) if len(f) else float("nan")
    real_ok = np.mean([1 - res[g] for g in DEMO_REAL if g in res and not np.isnan(res[g])])
    ai_ok = np.mean([res[g] for g in DEMO_AI if g in res and not np.isnan(res[g])])
    res["시연 실사진 통과율(그룹 평균)"] = float(real_ok)
    res["시연 AI 탐지율(그룹 평균)"] = float(ai_ok)
    res["시연 정답률"] = float((real_ok + ai_ok) / 2)
    return res


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    S = load_all(); sp = make_split(S); G = groups(S, sp)
    (out / "demo_split.json").write_text(json.dumps({k: {p: [int(x) for x in v] for p, v in d.items()} for k, d in sp.items()}), encoding="utf-8")
    print({g: sum(len(i) for _, i, _ in parts) for g, parts in G.items()}, flush=True)
    results = {}
    for name, rec in RECIPES.items():
        results[name] = evaluate(train_recipe(S, sp, rec), G)
        print(f"{name}: 시연 정답률 {results[name]['시연 정답률'] * 100:.1f}%", flush=True)
    (out / "demo_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    names = list(results); keys = list(results[names[0]])
    lines = ["지표 (real은 오탐률, AI는 탐지율)".ljust(36) + "".join(f"{i + 1:>8}" for i in range(len(names)))]
    lines += [k.ljust(36) + "".join(f"{results[n][k] * 100:7.1f}%" for n in names) for k in keys]
    lines += [""] + [f"{i + 1}: {n}" for i, n in enumerate(names)]
    txt = "\n".join(lines); (out / "demo_results.txt").write_text(txt, encoding="utf-8"); print(txt)


if __name__ == "__main__":
    main()
