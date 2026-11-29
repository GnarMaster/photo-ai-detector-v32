"""Fine-tune DDA's LoRA adapters + head on the benchmark train split, evaluate on its test split.

Starts from the official DDA weights with the TEAM head (not our retrained heads, which saw test
data). Trainable: LoRA A/B matrices in every block + fc. Augmentation per sample: random
downscale + JPEG (q50-95) with p=0.5, center-or-random 336 crop, horizontal flip.
Balanced real/AI batches. Best checkpoint chosen by validation AUC (center + re-shared views).
Evaluation reuses the benchmark groups and threshold rule (FPR 5% on validation reals).

Usage: python experiments/finetune_lora.py <split.json> <out_dir> [--steps 2400] [--lr 2e-4]
Data: data/openfake_core_test.parquet, data/openimages.parquet, data/generated.parquet
"""
from __future__ import annotations

import argparse
import io
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import roc_auc_score
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "AI" / "Multimodal" / "inference"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import photo_dda_detector as dda  # noqa: E402
from extract_features import degrade, prep  # noqa: E402

DEV = "cuda"
NORM = T.Normalize([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])


def load_bytes(path):
    t = pq.read_table(path, columns=["image", "model"])
    return [r["bytes"] for r in t.column("image").to_pylist()], np.array(t.column("model").to_pylist())


def augment(raw: bytes, rng: random.Random) -> torch.Tensor:
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    if rng.random() < 0.5:
        s = rng.uniform(0.4, 1.0)
        w, h = img.size
        img = img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.Resampling.BILINEAR)
        buf = io.BytesIO(); img.save(buf, "JPEG", quality=rng.randint(50, 95)); buf.seek(0)
        img = Image.open(buf).convert("RGB")
    w, h = img.size
    if rng.random() < 0.5 or w < 336 or h < 336:
        crop = TF.center_crop(img, [336, 336])
    else:
        x, y = rng.randint(0, w - 336), rng.randint(0, h - 336)
        crop = img.crop((x, y, x + 336, y + 336))
    if rng.random() < 0.5:
        crop = TF.hflip(crop)
    return NORM(TF.to_tensor(crop))


def score_images(model, raws, view):
    out = []
    model.eval()
    with torch.inference_mode(), torch.autocast(DEV, dtype=torch.float16):
        for i in range(0, len(raws), 32):
            batch = []
            for raw in raws[i:i + 32]:
                img = Image.open(io.BytesIO(raw)).convert("RGB")
                batch.append(prep(img) if view == 0 else prep(degrade(img)))
            out.append(model(torch.stack(batch).to(DEV)).float().flatten().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split"); ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=2400); ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=8); ap.add_argument("--accum", type=int, default=2)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    split = {k: np.array(v, dtype=int) for k, v in json.loads(Path(args.split).read_text()).items()}
    OF, of_gen = load_bytes(ROOT / "data/openfake_core_test.parquet")
    OI, _ = load_bytes(ROOT / "data/openimages.parquet")
    GE, ge_gen = load_bytes(ROOT / "data/generated.parquet")
    src = {"OF": OF, "OI": OI, "GE": GE}

    def items(prefix):
        reals = [("OF", i) for i in split[f"im_{prefix}"]] + [("OI", i) for i in split[f"oi_{prefix}"]]
        fakes = [("OF", i) for i in split[f"of_fake_{prefix}"]] + [("GE", i) for i in split[f"ge_{prefix}"]]
        return reals, fakes

    tr_real, tr_fake = items("tr")
    va_real, va_fake = items("va")
    model = dda._load_model(use_adapted_head=True).to(DEV)  # team head as the starting point
    for p in model.parameters():
        p.requires_grad = False
    lora = [p for n, p in model.named_parameters() if "lora_" in n]
    fc = list(model.base_model.fc.parameters())
    for p in lora + fc:
        p.requires_grad = True
    lora_ids = {id(p) for p in lora}
    print(f"trainable params: LoRA {sum(p.numel() for p in lora):,} + fc {sum(p.numel() for p in fc):,}", flush=True)
    # LoRA params are stored fp32; keep them fp32 (autocast handles matmuls)
    opt = torch.optim.AdamW([{"params": lora, "lr": args.lr}, {"params": fc, "lr": args.lr * 5}], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr, args.lr * 5], total_steps=args.steps // args.accum + 1, pct_start=0.1)
    scaler = torch.amp.GradScaler()
    rng = random.Random(0)

    def validate():
        s0 = score_images(model, [src[s][i] for s, i in va_real + va_fake], 0)
        s1 = score_images(model, [src[s][i] for s, i in va_real + va_fake], 1)
        y = np.r_[np.zeros(len(va_real)), np.ones(len(va_fake))]
        return float(roc_auc_score(np.r_[y, y], np.r_[s0, s1]))

    best_auc = validate(); best_state = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    print(f"step 0 val AUC {best_auc:.4f}", flush=True)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        model.train()
        half = args.batch // 2
        batch = [(rng.choice(tr_real), 0) for _ in range(half)] + [(rng.choice(tr_fake), 1) for _ in range(args.batch - half)]
        x = torch.stack([augment(src[s][i], rng) for (s, i), _ in batch]).to(DEV)
        y = torch.tensor([lab for _, lab in batch], dtype=torch.float32, device=DEV)
        with torch.autocast(DEV, dtype=torch.float16):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x).float().flatten(), y) / args.accum
        scaler.scale(loss).backward()
        if step % args.accum == 0:
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
        if step % 300 == 0 or step == args.steps:
            auc = validate()
            mem = torch.cuda.max_memory_allocated() / 2**30
            print(f"step {step} loss {loss.item() * args.accum:.3f} val AUC {auc:.4f} ({(time.time() - t0) / 60:.1f} min, {mem:.1f} GB)", flush=True)
            if auc > best_auc:
                best_auc = auc; best_state = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in best_state:
                p.copy_(best_state[n])
    torch.save({k: v.cpu() for k, v in best_state.items()}, out / "lora_finetuned.pt")
    print(f"best val AUC {best_auc:.4f}; saved trainable weights", flush=True)

    # ---- benchmark-style evaluation ----
    va_real_raw = [src[s][i] for s, i in va_real]
    thr = float(np.quantile(np.r_[score_images(model, va_real_raw, 0), score_images(model, va_real_raw, 1)], 0.95))
    te = split["of_fake_te"]
    groups = {
        "real: ImageNet": (OF, split["im_te"], 0), "real: Open Images 상품": (OI, split["oi_te"], 0),
        "real: Open Images 상품(재압축)": (OI, split["oi_te"], 1), "real: DOCCI(처음 보는 출처)": (OF, split["docci"], 0),
        "AI: OpenFake": (OF, te, 0), "AI: OpenFake(재압축)": (OF, te, 1),
        "AI: FLUX.2": (OF, te[of_gen[te] == "flux.2-klein-9b"], 0), "AI: GPT-image": (OF, te[of_gen[te] == "gpt-image-1.5"], 0),
        "AI: 부분 편집(상품만)": (GE, split["ge_te"][ge_gen[split["ge_te"]] == "edit-local"], 0),
        "AI: 전체 편집": (GE, split["ge_te"][ge_gen[split["ge_te"]] == "edit-global"], 0),
        "AI: 편집(재압축)": (GE, split["ge_te"], 1),
    }
    res, cache = {"threshold": thr, "best_val_auc": best_auc}, {}
    for g, (S, idx, view) in groups.items():
        s = score_images(model, [S[i] for i in idx], view); cache[g] = s
        res[g] = float(np.mean(s >= thr))
    r = np.r_[cache["real: ImageNet"], cache["real: Open Images 상품"]]
    f = np.r_[cache["AI: OpenFake"], cache["AI: 부분 편집(상품만)"], cache["AI: 전체 편집"]]
    res["AUC"] = float(roc_auc_score(np.r_[np.zeros(len(r)), np.ones(len(f))], np.r_[r, f]))
    (out / "finetune_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in res.items():
        print(f"{k:34} {v:.3f}" if k in ("AUC", "threshold", "best_val_auc") else f"{k:34} {v * 100:.1f}%")


if __name__ == "__main__":
    main()
