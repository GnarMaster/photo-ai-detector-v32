"""LoRA fine-tuning of DDA on the demo-benchmark train halves of every source, evaluated with the
demo benchmark groups (same test halves as demo_benchmark.py).

Trainable: LoRA A/B in every block + fc, starting from the official DDA weights + team head.
Batches: half real, half AI; each half samples a source uniformly first (so small sources count),
then an image. Augmentation: p=0.5 random downscale 0.4-1.0 + JPEG q50-95, center or random 336 crop, hflip.
Checkpoint chosen by validation AUC (both views).

Usage: python experiments/finetune_v3.py <demo_split.json> <out_dir> [--steps 4000] [--lr 2e-4]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_benchmark as DB  # noqa: E402
from finetune_lora import augment, score_images, DEV  # noqa: E402
import photo_dda_detector as dda  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PARQ = {"OF": ["data/openfake_core_test.parquet"],
        "OT": ["data/openfake_extra/core_train.parquet"],
        "RD": ["data/openfake_extra/reddit_test-00000-of-00001.parquet"],
        "OI": ["data/openimages.parquet"], "GE": ["data/generated.parquet"],
        "HR": ["data/oi_hires.parquet"], "VS": ["data/vision.parquet"]}


def load_raw():
    raw = {}
    for k, files in PARQ.items():
        raw[k] = [r["bytes"] for f in files for r in pq.read_table(ROOT / f, columns=["image"]).column("image").to_pylist()]
    return raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split"); ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=4000); ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=8); ap.add_argument("--accum", type=int, default=2)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    S = DB.load_all()
    split = {k: {p: np.array(v, dtype=int) for p, v in d.items()} for k, d in json.loads(Path(args.split).read_text()).items()}
    G = DB.groups(S, split)
    raw = load_raw()
    for k in raw:
        assert len(raw[k]) == len(S[k]["y"]), (k, len(raw[k]), len(S[k]["y"]))
    train_src = ["OF", "OT", "RD", "OI", "GE"]

    def items(part, label):
        by = {}
        for k in train_src:
            idx = split[k][part]
            sel = idx[S[k]["y"][idx] == label]
            if len(sel):
                by[k] = [(k, int(i)) for i in sel]
        return by

    tr_real, tr_fake = items("tr", 0), items("tr", 1)
    va = [it for d in (items("va", 0), items("va", 1)) for v in d.values() for it in v]
    va_y = np.array([S[k]["y"][i] for k, i in va])
    print({k: len(v) for k, v in tr_real.items()}, {k: len(v) for k, v in tr_fake.items()}, "val", len(va), flush=True)

    model = dda._load_model(use_adapted_head=True).to(DEV)
    for p in model.parameters():
        p.requires_grad = False
    lora = [p for n, p in model.named_parameters() if "lora_" in n]
    fc = list(model.base_model.fc.parameters())
    for p in lora + fc:
        p.requires_grad = True
    opt = torch.optim.AdamW([{"params": lora, "lr": args.lr}, {"params": fc, "lr": args.lr * 5}], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr, args.lr * 5], total_steps=args.steps // args.accum + 1, pct_start=0.1)
    scaler = torch.amp.GradScaler()
    rng = random.Random(0)

    def validate():
        raws = [raw[k][i] for k, i in va]
        s = np.r_[score_images(model, raws, 0), score_images(model, raws, 1)]
        return float(roc_auc_score(np.r_[va_y, va_y], s))

    def pick(by):
        k = rng.choice(list(by)); return rng.choice(by[k])

    best_auc = validate(); best = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    print(f"step 0 val AUC {best_auc:.4f}", flush=True)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        model.train()
        half = args.batch // 2
        batch = [(pick(tr_real), 0) for _ in range(half)] + [(pick(tr_fake), 1) for _ in range(args.batch - half)]
        x = torch.stack([augment(raw[k][i], rng) for (k, i), _ in batch]).to(DEV)
        y = torch.tensor([lab for _, lab in batch], dtype=torch.float32, device=DEV)
        with torch.autocast(DEV, dtype=torch.float16):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x).float().flatten(), y) / args.accum
        scaler.scale(loss).backward()
        if step % args.accum == 0:
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
        if step % 500 == 0 or step == args.steps:
            auc = validate()
            print(f"step {step} val AUC {auc:.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
            if auc > best_auc:
                best_auc = auc; best = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in best:
                p.copy_(best[n])
    torch.save({k: v.cpu() for k, v in best.items()}, out / "lora_v3.pt")
    print(f"best val AUC {best_auc:.4f}; saved", flush=True)

    # cache test-group scores (logits) so thresholds / fusion can be explored offline
    cache = {}
    for k in S:
        idx = np.unique(np.concatenate([split[k]["va"], split[k]["te"]]))
        for v in (0, 1):
            s = score_images(model, [raw[k][i] for i in idx], v)
            full = np.full(len(S[k]["y"]), np.nan, np.float32); full[idx] = s
            cache[f"{k}_{v}"] = full
    np.savez(out / "lora_v3_scores.npz", **cache)
    va_s = np.r_[[cache[f"{k}_0"][i] for k, i in va], [cache[f"{k}_1"][i] for k, i in va]]
    thr = float(np.quantile(va_s[np.r_[va_y, va_y] == 0], 0.95))
    res = DB.evaluate(lambda k, i, v: cache[f"{k}_{v}"][i] - thr, G)
    res["threshold"] = thr; res["best_val_auc"] = best_auc
    (out / "lora_v3_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in res.items():
        print(f"{k:36} {v:.3f}" if k in ("threshold", "best_val_auc") else f"{k:36} {v * 100:.1f}%")


if __name__ == "__main__":
    main()
