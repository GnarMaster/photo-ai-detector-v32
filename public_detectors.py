"""Score every image with public Hugging Face AI-image detectors (for ensemble tests).

For each parquet, writes <out_prefix>_<model>.npz with p_ai[n, 2] (views: original image as the
model's own processor sees it, and the re-shared copy = 50% downscale + JPEG q75), row order
identical to the parquet / feature files.
Usage: python experiments/public_detectors.py <dataset.parquet> <out_prefix>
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
from transformers import AutoImageProcessor, AutoModelForImageClassification

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_features import degrade  # noqa: E402

MODELS = {
    "umm": "umm-maybe/AI-image-detector",
    "siglip": "Ateeqq/ai-vs-human-image-detector",
    "swinv2": "haywoodsloan/ai-image-detector-deploy",
}
AI_WORDS = ("artificial", "ai", "fake", "generated", "synthetic")


def main():
    parquet, prefix = sys.argv[1], sys.argv[2]
    table = pq.read_table(parquet, columns=["image"])
    raws = [r["bytes"] for r in table.column("image").to_pylist()]
    for short, repo in MODELS.items():
        out = Path(f"{prefix}_{short}.npz")
        if out.exists():
            print(f"{short}: exists, skip", flush=True); continue
        proc = AutoImageProcessor.from_pretrained(repo)
        model = AutoModelForImageClassification.from_pretrained(repo).to("cuda").eval().half()
        labels = {int(k): v.lower() for k, v in model.config.id2label.items()}
        ai_idx = [k for k, v in labels.items() if v in AI_WORDS or v.startswith(AI_WORDS)]
        assert len(ai_idx) == 1, labels
        ai_idx = ai_idx[0]
        p = np.zeros((len(raws), 2), np.float32)
        t0 = time.time()
        for view in (0, 1):
            for i in range(0, len(raws), 32):
                imgs = []
                for raw in raws[i:i + 32]:
                    img = Image.open(io.BytesIO(raw)).convert("RGB")
                    imgs.append(img if view == 0 else degrade(img))
                with torch.inference_mode():
                    x = proc(images=imgs, return_tensors="pt")["pixel_values"].to("cuda").half()
                    p[i:i + len(imgs), view] = model(pixel_values=x).logits.float().softmax(-1)[:, ai_idx].cpu().numpy()
        np.savez(out, p_ai=p, labels=str(labels))
        print(f"{short}: {len(raws)} images in {(time.time() - t0) / 60:.1f} min (AI label = {labels[ai_idx]})", flush=True)
        del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
