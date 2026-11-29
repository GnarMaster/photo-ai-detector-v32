"""Extract multi-layer DDA/DINOv2 features (CLS + mean patch token from several depths).

Low-level generation traces live in earlier transformer blocks; the team head only sees the
final CLS token. For each image we store two views - the production center crop and the
"re-shared" copy (50% downscale + JPEG q75) - so heads can be trained with JPEG augmentation.

Output npz: ml (n, 2 views, L*2048) float16 with layers LAYERS (0-based block index), view
order (center, jpeg); last (n, 2, 1024) = final normed CLS (identical to the team head input).
Usage: python experiments/extract_multilayer.py <dataset.parquet> <out.npz> [--limit N]
"""
from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_features import DEVICE, degrade, prep  # noqa: E402
import photo_dda_detector as dda  # noqa: E402  (path added by extract_features)

LAYERS = [5, 11, 17, 23]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet"); ap.add_argument("out"); ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    model = dda._load_model(use_adapted_head=False).to(DEVICE).eval()
    vit = model.base_model.model
    table = pq.read_table(args.parquet, columns=["image", "label", "model"])
    n = table.num_rows if not args.limit else min(args.limit, table.num_rows)
    ml = np.zeros((n, 2, len(LAYERS) * 2048), np.float16)
    last = np.zeros((n, 2, 1024), np.float16)
    labels, gens, names, sizes = [], [], [], []
    t0 = time.time()
    batch_imgs, batch_idx = [], []

    def flush():
        x = torch.stack(batch_imgs).to(DEVICE)
        with torch.inference_mode(), torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
            outs = vit.get_intermediate_layers(x, n=LAYERS, return_class_token=True, norm=True)
        feats = torch.cat([torch.cat([cls, patch.mean(1)], 1) for patch, cls in outs], 1).float().cpu().numpy()
        lastcls = outs[-1][1].float().cpu().numpy()
        for k, (i, v) in enumerate(batch_idx):
            ml[i, v] = feats[k]; last[i, v] = lastcls[k]
        batch_imgs.clear(); batch_idx.clear()

    for i in range(n):
        row = table.column("image")[i].as_py()
        img = Image.open(io.BytesIO(row["bytes"])).convert("RGB")
        labels.append(1 if str(table.column("label")[i].as_py()).lower() in ("fake", "1", "ai") else 0)
        gens.append(str(table.column("model")[i].as_py())); names.append(row.get("path") or str(i)); sizes.append(img.size)
        batch_imgs.extend([prep(img), prep(degrade(img))]); batch_idx.extend([(i, 0), (i, 1)])
        if len(batch_imgs) >= 32:
            flush()
        if (i + 1) % 200 == 0:
            print(f"{i + 1}/{n} {(i + 1) / (time.time() - t0):.1f} img/s", flush=True)
    if batch_imgs:
        flush()
    np.savez_compressed(args.out, ml=ml, last=last, label=np.array(labels), gen=np.array(gens),
                        name=np.array(names), size=np.array(sizes), layers=np.array(LAYERS))
    print(f"done {n} images in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
