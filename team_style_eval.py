"""Team-style fixed evaluation: 400 images (200 real + 200 AI), score = number correct out of 400.

The team's own 400-image set is not in the repository, so the same format is rebuilt from the held-out TEST
halves of the demo benchmark (never trained on by any v3/v3.1 part in their benchmark form):
  real 200 = high-res originals 26 + VISION phones 25 + Pexels 50 + OpenImages products 50 + Reddit real 49
  AI   200 = modern services (GPT-image, Midjourney, Imagen, ...) 100 + Reddit AI 50 + AI edits 50
Models on the identical 400:
  team : production predict_dda (official DDA + team adapted head, center crop, sigmoid > 0.5)
  v3   / v3.1 / v3.2 : benchmark form as in stress_v31.py (MLPs on train halves, thresholds from validation)
Conditions: original files, and the same 400 sent as messenger-style WEBP (768px, q60).
Usage: python experiments/team_style_eval.py <out_dir>
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_benchmark as DB  # noqa: E402
import demo_v31 as D31  # noqa: E402
from extract_features import DEVICE  # noqa: E402
from finetune_v3 import PARQ  # noqa: E402
import photo_dda_detector as dda  # noqa: E402
from stress_v31 import HIRES, LAYERS, RES, ROOT, fusion  # noqa: E402
from views_v31 import N_VIEWS, STRESS, prep, resize_long  # noqa: E402

PLAN_REAL = [("고화질 원본", "HR", None, 26), ("휴대폰(VISION)", "VS", None, 25), ("Pexels", "OT", "pexels", 50),
             ("상품(OpenImages)", "OI", None, 50), ("Reddit 실사진", "RD", "real", 49)]
PLAN_AI = [("최신 서비스", "OF+OT", "modern", 100), ("Reddit AI", "RD", "ai", 50), ("AI 편집", "GE", None, 50)]
CONDS = {"원본": STRESS["원본"], "메신저형 WEBP": next(fn for c, fn in STRESS.items() if "메신저" in c)}


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    S = D31.load_all4(); sp = DB.make_split(S)
    rng = np.random.default_rng(400)
    te = lambda k: sp[k]["te"]  # noqa: E731
    modern = lambda k: te(k)[np.array([S[k]["y"][i] == 1 and any(m in S[k]["gen"][i] for m in DB.MODERN) for i in te(k)], bool)]  # noqa: E731

    def pick(k, kind, n):
        if kind == "modern":
            pool = [(kk, int(i)) for kk in ("OF", "OT") for i in modern(kk)]
        else:
            idx = te(k)
            if kind == "pexels": idx = idx[S[k]["gen"][idx] == "pexels"]
            if kind == "real": idx = idx[S[k]["y"][idx] == 0]
            if kind == "ai": idx = idx[S[k]["y"][idx] == 1]
            pool = [(k, int(i)) for i in idx]
        assert len(pool) >= n, (k, kind, len(pool), n)
        return [pool[j] for j in sorted(rng.choice(len(pool), n, replace=False))]

    items = [(name, 0, it) for name, k, kind, n in PLAN_REAL for it in pick(k, kind, n)]
    items += [(name, 1, it) for name, k, kind, n in PLAN_AI for it in pick(k, kind, n)]
    assert len(items) == 400 and sum(y for _, y, _ in items) == 200
    for _, y, (k, i) in items:
        assert S[k]["y"][i] == y

    raws = {k: [r["bytes"] for f in PARQ[k] for r in pq.read_table(ROOT / f, columns=["image"]).column("image").to_pylist()]
            for k in {k for _, _, (k, _) in items}}

    src5 = ["OF", "OI", "GE", "OT", "RD"]
    c3 = np.load(RES / "finetune_v3/lora_v3_scores.npz"); c31 = np.load(RES / "finetune_v31/lora_v31_scores.npz")
    f3 = fusion(S, sp, c3, (0, 1), lambda p, e: DB.pool(S, sp, p, src5, 1.0 if e else 0.0)[:2],
                [(k, sp[k]["va"]) for k in src5 if len(sp[k]["va"])])
    f31 = fusion(S, sp, c31, range(N_VIEWS), lambda p, e: D31.pool(S, sp, p, e), [(k, D31.not_docci(S, k, sp[k]["va"])) for k in src5])

    model = dda._load_model(use_adapted_head=True).to(DEVICE).eval()  # exactly the team's production head
    vit = model.base_model.model
    params = dict(model.named_parameters())
    tuned = {n: {p: t.to(DEVICE) for p, t in torch.load(RES / f, map_location="cpu", weights_only=True).items()}
             for n, f in (("v3", "finetune_v3/lora_v3.pt"), ("v31", "finetune_v31/lora_v31.pt"))}
    official = {p: params[p].detach().clone() for p in tuned["v3"]}  # official LoRA + team adapted fc

    def load(w):
        with torch.no_grad():
            for p, t in w.items():
                params[p].copy_(t)

    @torch.inference_mode()
    def run(imgs):
        x = torch.stack([prep(im) for im in imgs]).to(DEVICE)
        with torch.autocast(DEVICE, dtype=torch.float16):
            load(official)
            team = model(x).float().sigmoid().flatten().cpu().numpy()
            outs = vit.get_intermediate_layers(x, n=LAYERS, return_class_token=True, norm=True)
            feats = torch.cat([torch.cat([cls, patch.mean(1)], 1) for patch, cls in outs], 1).float().cpu().numpy()
            lg = {}
            for n in ("v3", "v31"):
                load(tuned[n]); lg[n] = model(x).float().flatten().cpu().numpy()
            load(official)
        return team, f3(lg["v3"], feats), f31(lg["v31"], feats)

    results = {}
    for cond, fn in CONDS.items():
        flags = {m: [] for m in ("team", "v3", "v31", "v32")}
        for s in range(0, 400, 16):
            batch = items[s:s + 16]
            ims = [Image.open(io.BytesIO(raws[k][i])) for _, _, (k, i) in batch]
            fmts = ["WEBP" if "WEBP" in cond else im.format for im in ims]
            imgs = [fn(im.convert("RGB")) for im in ims]
            team, z3, z31 = run(imgs)
            big = [j for j, im in enumerate(imgs) if max(im.size) > HIRES and fmts[j] != "WEBP"]
            z3s = z3.copy()
            if big:
                _, small, _ = run([resize_long(imgs[j], 1024, Image.Resampling.LANCZOS, allow_up=False) for j in big])
                z3s[big] = np.minimum(z3[big], small)
            z32 = np.where(np.array(fmts) == "WEBP", z31, z3s)
            flags["team"] += list(team > 0.5); flags["v3"] += list(z3 >= 0); flags["v31"] += list(z31 >= 0); flags["v32"] += list(z32 >= 0)
        y = np.array([yy for _, yy, _ in items]); names = [n for n, _, _ in items]
        r = {}
        for m, f in flags.items():
            f = np.array(f)
            r[m] = {"정답": int((f == y).sum()), "AI 탐지": int(f[y == 1].sum()), "오탐": int(f[y == 0].sum()),
                    "그룹": {g: int((f[[n == g for n in names]] == y[[n == g for n in names]]).sum()) for g in dict.fromkeys(names)}}
        results[cond] = r
        print(cond, {m: r[m]["정답"] for m in r}, flush=True)

    label = {"team": "팀 현재 모델", "v3": "v3", "v31": "v3.1", "v32": "v3.2 (최종)"}
    sizes = {name: n for name, _, _, n in PLAN_REAL + PLAN_AI}
    lines = []
    for cond, r in results.items():
        lines += [f"[{cond}] 400장 (AI 200 + 실제 200)", f"{'모델':14}{'정답':>10}{'AI 탐지':>12}{'오탐':>10}"]
        lines += [f"{label[m]:14}{r[m]['정답']:>6}/400{r[m]['AI 탐지']:>8}/200{r[m]['오탐']:>6}/200" for m in r]
        lines.append("  그룹별 정답: " + " | ".join(f"{g}({sizes[g]}) " + "/".join(str(r[m]["그룹"][g]) for m in r) for g in sizes) + "  (팀/v3/v3.1/v3.2)")
        lines.append("")
    txt = "\n".join(lines)
    (out / "team_style_eval.txt").write_text(txt, encoding="utf-8")
    (out / "team_style_eval.json").write_text(json.dumps({"results": results, "items": [[n, y, k, i] for n, y, (k, i) in items]},
                                                         ensure_ascii=False, indent=1), encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
