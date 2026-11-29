"""Extract multi-layer features (official DDA weights, blocks 5/11/17/23, CLS + mean patch) for the two
new v3.1 views (2 = WEBP, 3 = high-res zoom; see views_v31.py) of every source.
Row order = finetune_v3.PARQ order (the same order as the existing *_ml.npz files; asserted by size).
Output: data/features/<name>_v23.npz with ml (n, 2, 8192) float16.
Usage: python experiments/extract_views_v31.py [SRC ...]
"""
from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_features import DEVICE  # noqa: E402
import photo_dda_detector as dda  # noqa: E402
import demo_benchmark as DB  # noqa: E402
from finetune_v3 import PARQ  # noqa: E402
from views_v31 import prep, view  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LAYERS = [5, 11, 17, 23]


def main():
    srcs = sys.argv[1:] or list(PARQ)
    model = dda._load_model(use_adapted_head=False).to(DEVICE).eval()
    vit = model.base_model.model
    for k in srcs:
        out = ROOT / "data/features" / f"{DB.FILES[k]}_v23.npz"
        if out.exists():
            print(k, "exists, skip"); continue
        raws = [r["bytes"] for f in PARQ[k] for r in pq.read_table(ROOT / f, columns=["image"]).column("image").to_pylist()]
        n_ref = len(np.load(ROOT / "data/features" / f"{DB.FILES[k]}.npz")["label"])
        assert len(raws) == n_ref, (k, len(raws), n_ref)
        ml = np.zeros((len(raws), 2, len(LAYERS) * 2048), np.float16)
        buf, idx = [], []
        t0 = time.time()

        def flush():
            x = torch.stack(buf).to(DEVICE)
            with torch.inference_mode(), torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
                outs = vit.get_intermediate_layers(x, n=LAYERS, return_class_token=True, norm=True)
            feats = torch.cat([torch.cat([cls, patch.mean(1)], 1) for patch, cls in outs], 1).float().cpu().numpy()
            for j, (i, v) in enumerate(idx):
                ml[i, v] = feats[j]
            buf.clear(); idx.clear()

        for i, raw in enumerate(raws):
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            for v in (2, 3):
                buf.append(prep(view(img, v, f"{k}:{i}"))); idx.append((i, v - 2))
            if len(buf) >= 32:
                flush()
            if (i + 1) % 500 == 0:
                print(f"{k} {i + 1}/{len(raws)} {(i + 1) / (time.time() - t0):.1f} img/s", flush=True)
        if buf:
            flush()
        np.savez_compressed(out, ml=ml)
        print(f"{k} done {len(raws)} in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
