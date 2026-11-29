"""v3.1 LoRA fine-tuning: finetune_v3.py with compression/scale-robust training (views_v31.augment_v31,
applied to real and AI images alike) and DOCCI high-res reals held out entirely (never trained on, so
they stay an "unseen kind of high-res photo" test set together with the test-only HR originals and VISION).

Same demo-benchmark split as v3. Checkpoint chosen by validation AUC over views 0-2 (original,
re-shared JPEG, WEBP). Caches logits for views 0-3 of every va/te image (+ every DOCCI image).
Usage: python experiments/finetune_v31.py <demo_split.json> <out_dir> [--steps 5000]
"""
from __future__ import annotations

import argparse
import io
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_benchmark as DB  # noqa: E402
from finetune_v3 import load_raw  # noqa: E402
from finetune_lora import DEV  # noqa: E402
import photo_dda_detector as dda  # noqa: E402
from views_v31 import N_VIEWS, augment_v31, prep, view  # noqa: E402

TRAIN_SRC = ["OF", "OT", "RD", "OI", "GE"]


def is_docci(S, k, i):
    return k == "OF" and S[k]["gen"][i] == "docci"


def score_view(model, raws, keys, v):
    out = []
    model.eval()
    with torch.inference_mode(), torch.autocast(DEV, dtype=torch.float16):
        for s in range(0, len(raws), 32):
            x = torch.stack([prep(view(Image.open(io.BytesIO(r)).convert("RGB"), v, key))
                             for r, key in zip(raws[s:s + 32], keys[s:s + 32])]).to(DEV)
            out.append(model(x).float().flatten().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split"); ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=5000); ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=8); ap.add_argument("--accum", type=int, default=2)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    S = DB.load_all()
    split = {k: {p: np.array(v, dtype=int) for p, v in d.items()} for k, d in json.loads(Path(args.split).read_text()).items()}
    raw = load_raw()

    def items(part, label):
        by = {}
        for k in TRAIN_SRC:
            idx = split[k][part]
            sel = [int(i) for i in idx if S[k]["y"][i] == label and not is_docci(S, k, i)]
            if sel:
                by[k] = [(k, i) for i in sel]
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
    va_raw = [raw[k][i] for k, i in va]; va_key = [f"{k}:{i}" for k, i in va]

    def validate():
        s = np.concatenate([score_view(model, va_raw, va_key, v) for v in (0, 1, 2)])
        return float(roc_auc_score(np.tile(va_y, 3), s))

    def pick(by):
        k = rng.choice(list(by)); return rng.choice(by[k])

    best_auc = validate(); best = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    print(f"step 0 val AUC {best_auc:.4f}", flush=True)
    pool = ThreadPoolExecutor(8)  # PIL decode/resize/encode release the GIL

    def make_batch():
        half = args.batch // 2
        batch = [(pick(tr_real), 0) for _ in range(half)] + [(pick(tr_fake), 1) for _ in range(args.batch - half)]
        seeds = [rng.getrandbits(32) for _ in batch]
        xs = pool.map(lambda a: augment_v31(raw[a[0][0][0]][a[0][0][1]], random.Random(a[1])), zip(batch, seeds))
        return xs, [lab for _, lab in batch]

    t0 = time.time()
    nxt = pool.submit(make_batch)
    for step in range(1, args.steps + 1):
        model.train()
        xs, labs = nxt.result()
        x = torch.stack(list(xs)).to(DEV)
        nxt = pool.submit(make_batch)
        y = torch.tensor(labs, dtype=torch.float32, device=DEV)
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
    torch.save({k: v.cpu() for k, v in best.items()}, out / "lora_v31.pt")
    print(f"best val AUC {best_auc:.4f}; saved", flush=True)

    cache = {}
    for k in S:
        parts = [split[k]["va"], split[k]["te"]]
        if k == "OF":
            parts.append(np.where(S[k]["gen"] == "docci")[0])
        idx = np.unique(np.concatenate(parts)).astype(int)
        for v in range(N_VIEWS):
            s = score_view(model, [raw[k][i] for i in idx], [f"{k}:{i}" for i in idx], v)
            full = np.full(len(S[k]["y"]), np.nan, np.float32); full[idx] = s
            cache[f"{k}_{v}"] = full
        print("cached", k, flush=True)
    np.savez(out / "lora_v31_scores.npz", **cache)
    (out / "lora_v31_results.json").write_text(json.dumps({"best_val_auc": best_auc, "steps": args.steps}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
