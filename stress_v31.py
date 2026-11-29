"""Head-to-head stress test, v3 vs v3.1, on held-out test images put through fixed upload conditions
(views_v31.STRESS: original, JPEG, messenger-like WEBP, strong WEBP, 2x upscale).

Both models are rebuilt in their benchmark form (LoRA + MLP heads trained on TRAIN halves only, thresholds
from validation), so nothing here was trained on. Reports, per condition, real photos flagged as AI and
AI images caught, per group, and the demo-style accuracy (mean real pass + mean AI catch) / 2.
Usage: python experiments/stress_v31.py <out_dir> [--per-group 80] [--extra photo ...]
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as B  # noqa: E402
import demo_benchmark as DB  # noqa: E402
import demo_v31 as D31  # noqa: E402
from finetune_v3 import PARQ  # noqa: E402
from extract_features import DEVICE  # noqa: E402
import photo_dda_detector as dda  # noqa: E402
from views_v31 import N_VIEWS, STRESS, prep, resize_long  # noqa: E402

HIRES = 1600

ROOT = Path(__file__).resolve().parents[1]
LAYERS = [5, 11, 17, 23]
RES = ROOT / "experiments/results"


def fusion(S, sp, cache, views, pool_fn, va_parts):
    fa = B.fit_mlp(*pool_fn("tr", False), *pool_fn("va", False))
    fe = B.fit_mlp(*pool_fn("tr", True), *pool_fn("va", True))
    Xv = np.concatenate([np.stack([cache[f"{k}_{v}"][i], fa(S[k]["ml"][i, v]), fe(S[k]["ml"][i, v])], 1) for k, i in va_parts for v in views])
    yv = np.concatenate([S[k]["y"][i] for k, i in va_parts for v in views])
    mu, sd = Xv[yv == 0].mean(0), Xv[yv == 0].std(0) + 1e-6
    z = np.max((Xv - mu) / sd, 1)
    cands = np.quantile(z, np.linspace(0.01, 0.99, 400))
    t = float(cands[int(np.argmax([((z[yv == 0] < c).mean() + (z[yv == 1] >= c).mean()) / 2 for c in cands]))])
    return lambda lora, feats: np.max((np.stack([lora, fa(feats), fe(feats)], 1) - mu) / sd, 1) - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--per-group", type=int, default=80); ap.add_argument("--extra", nargs="*", default=[])
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    S = D31.load_all4(); sp = DB.make_split(S)
    c3 = np.load(RES / "finetune_v3/lora_v3_scores.npz"); c31 = np.load(RES / "finetune_v31/lora_v31_scores.npz")
    src5 = ["OF", "OI", "GE", "OT", "RD"]

    def pool3(part, edits):  # v3 benchmark recipe: views 0-1, all train sources incl. DOCCI
        X, y, _ = DB.pool(S, sp, part, src5, 1.0 if edits else 0.0)  # stacks views 0 and 1 only
        return X, y
    f3 = fusion(S, sp, c3, (0, 1), pool3, [(k, sp[k]["va"]) for k in src5 if len(sp[k]["va"])])
    f31 = fusion(S, sp, c31, range(N_VIEWS), lambda p, e: D31.pool(S, sp, p, e), [(k, D31.not_docci(S, k, sp[k]["va"])) for k in src5])
    print("fusions ready", flush=True)

    rng = np.random.default_rng(0)
    sub = lambda idx: idx if len(idx) <= args.per_group else np.sort(rng.choice(idx, args.per_group, replace=False))  # noqa: E731
    te = lambda k, m=None: sp[k]["te"] if m is None else sp[k]["te"][m(S[k])[sp[k]["te"]]]  # noqa: E731
    modern = lambda D: (D["y"] == 1) & np.array([any(m in g for m in DB.MODERN) for g in D["gen"]])  # noqa: E731
    groups = {"real: 고화질 원본(HR)": [("HR", te("HR"))], "real: VISION 휴대폰": [("VS", te("VS"))],
              "real: Pexels": [("OT", sub(te("OT", lambda D: D["gen"] == "pexels")))], "real: OI 상품": [("OI", sub(te("OI")))],
              "real: Reddit 실사진": [("RD", sub(te("RD", lambda D: D["y"] == 0)))],
              "real: DOCCI(v3.1 학습 제외)": [("OF", sub(te("OF", lambda D: D["gen"] == "docci")))],
              "AI: 최신 서비스": [("OF", te("OF", modern)), ("OT", te("OT", modern))],
              "AI: Reddit AI": [("RD", sub(te("RD", lambda D: D["y"] == 1)))], "AI: AI 편집": [("GE", sub(te("GE")))]}
    demo_real = ["real: 고화질 원본(HR)", "real: VISION 휴대폰", "real: Pexels", "real: OI 상품", "real: Reddit 실사진"]
    demo_ai = ["AI: 최신 서비스", "AI: Reddit AI", "AI: AI 편집"]
    raws = {}
    for g, parts in groups.items():
        for k, idx in parts:
            if k not in raws:
                raws[k] = [r["bytes"] for f in PARQ[k] for r in pq.read_table(ROOT / f, columns=["image"]).column("image").to_pylist()]

    model = dda._load_model(use_adapted_head=False).to(DEVICE).eval()
    vit = model.base_model.model
    params = dict(model.named_parameters())
    tuned = {name: {n: t.to(DEVICE) for n, t in torch.load(RES / p, map_location="cpu", weights_only=True).items()}
             for name, p in (("v3", "finetune_v3/lora_v3.pt"), ("v31", "finetune_v31/lora_v31.pt"))}
    official = {n: params[n].detach().clone() for n in tuned["v3"]}

    def load(w):
        with torch.no_grad():
            for n, t in w.items():
                params[n].copy_(t)

    @torch.inference_mode()
    def run(imgs):
        x = torch.stack([prep(im) for im in imgs]).to(DEVICE)
        with torch.autocast(DEVICE, dtype=torch.float16):
            load(official)
            outs = vit.get_intermediate_layers(x, n=LAYERS, return_class_token=True, norm=True)
            feats = torch.cat([torch.cat([cls, patch.mean(1)], 1) for patch, cls in outs], 1).float().cpu().numpy()
            lg = {}
            for name in ("v3", "v31"):
                load(tuned[name]); lg[name] = model(x).float().flatten().cpu().numpy()
            load(official)
        return f3(lg["v3"], feats), f31(lg["v31"], feats)

    def judge(imgs, fmts):
        """flags for v3, v3.1 and v3.2 (WEBP -> v3.1; else v3, and for long side > 1600 also the
        1024px copy must say AI)."""
        z3, z31 = run(imgs)
        big = [j for j, im in enumerate(imgs) if max(im.size) > HIRES and fmts[j] != "WEBP"]
        z3s = z3.copy()
        if big:
            small, _ = run([resize_long(imgs[j], 1024, Image.Resampling.LANCZOS, allow_up=False) for j in big])
            z3s[big] = np.minimum(z3[big], small)
        z32 = np.where(np.array(fmts) == "WEBP", z31, z3s)
        return z3 >= 0, z31 >= 0, z32 >= 0

    results = {}
    for cond, fn in STRESS.items():
        results[cond] = {}
        for g, parts in groups.items():
            flags = {"v3": [], "v31": [], "v32": []}
            items = [(k, int(i)) for k, idx in parts for i in idx]
            for s in range(0, len(items), 16):
                ims = [Image.open(io.BytesIO(raws[k][i])) for k, i in items[s:s + 16]]
                fmts = ["WEBP" if "WEBP" in cond else (im.format if cond == "원본" else "JPEG") for im in ims]
                imgs = [fn(im.convert("RGB")) for im in ims]
                a, b, c = judge(imgs, fmts); flags["v3"] += list(a); flags["v31"] += list(b); flags["v32"] += list(c)
            results[cond][g] = {m: float(np.mean(f)) for m, f in flags.items()} | {"n": len(items)}
        for m in ("v3", "v31", "v32"):
            rp = np.mean([1 - results[cond][g][m] for g in demo_real]); ac = np.mean([results[cond][g][m] for g in demo_ai])
            results[cond][f"정답률 {m}"] = float((rp + ac) / 2)
        print(cond, {m: round(results[cond][f"정답률 {m}"] * 100, 1) for m in ("v3", "v31", "v32")}, flush=True)

    extra = {}
    for p in args.extra:
        with Image.open(p) as im:
            a, b, c = judge([im.convert("RGB")], [im.format])
        extra[Path(p).name] = {"v3": bool(a[0]), "v31": bool(b[0]), "v32": bool(c[0])}
    (out / "stress_v31.json").write_text(json.dumps({"results": results, "extra": extra}, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["조건 / 그룹 (real은 AI 오판율, AI는 탐지율)".ljust(40) + f"{'v3':>8}{'v3.1':>8}{'v3.2':>8}{'n':>6}"]
    for cond, r in results.items():
        lines.append(f"[{cond}]  정답률 v3 {r['정답률 v3'] * 100:.1f}% / v3.1 {r['정답률 v31'] * 100:.1f}% / v3.2 {r['정답률 v32'] * 100:.1f}%")
        lines += [f"  {g}".ljust(40) + f"{r[g]['v3'] * 100:7.1f}%{r[g]['v31'] * 100:7.1f}%{r[g]['v32'] * 100:7.1f}%{r[g]['n']:6d}" for g in groups]
    if extra:
        lines += ["", "추가 사진 (AI 판정 여부): " + json.dumps(extra, ensure_ascii=False)]
    txt = "\n".join(lines); (out / "stress_v31.txt").write_text(txt, encoding="utf-8"); print(txt)


if __name__ == "__main__":
    main()
