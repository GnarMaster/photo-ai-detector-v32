"""Create AI-edited versions of real Open Images product photos with SDXL inpainting (local GPU).

Two edit types, alternating per source photo (one edit per photo, same ImageID kept for splits):
  local  : only the product's bounding box is regenerated (new color), the rest of the photo is
           pasted back from the original - like "generative fill" edits.
  global : the whole photo is re-rendered (img2img via full mask, strength 0.45-0.65) with a new
           product color - like asking a chatbot to "change the color".
Outputs JPEG q92 (same format family as the real sources) + metadata CSV.
Usage: python experiments/generate_edits.py <openimages_dir> <boxes.csv> <out_dir> [--limit N]
"""
from __future__ import annotations

import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL, StableDiffusionXLInpaintPipeline
from PIL import Image, ImageDraw, ImageFilter

COLORS = ["red", "blue", "black", "white", "green", "pink", "yellow", "silver", "brown", "purple", "orange", "navy"]


def fit(img: Image.Image) -> Image.Image:
    """Resize so both sides are multiples of 8 and the long side is ~1024 (SDXL native)."""
    w, h = img.size
    s = 1024 / max(w, h)
    return img.resize((max(8, round(w * s / 8) * 8), max(8, round(h * s / 8) * 8)), Image.Resampling.LANCZOS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("boxes"); ap.add_argument("out"); ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16)
    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
        "diffusers/stable-diffusion-xl-1.0-inpainting-0.1", vae=vae, torch_dtype=torch.float16, variant="fp16")
    # Keep only the active component on the GPU: 12 GB is shared with the desktop, and overflowing
    # into system memory makes every step ~5x slower.
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    pipe.set_progress_bar_config(disable=True)
    rows = list(csv.DictReader(open(args.boxes, encoding="utf-8")))
    rows.sort(key=lambda r: r["ImageID"])
    if args.limit:
        rows = rows[: args.limit]
    meta_path = out / "edits.csv"
    done = set()
    if meta_path.exists():
        done = {r["ImageID"] for r in csv.DictReader(open(meta_path, encoding="utf-8"))}
    meta = open(meta_path, "a", newline="", encoding="utf-8")
    writer = csv.writer(meta)
    if not done:
        writer.writerow(["ImageID", "cls", "type", "color", "strength", "file"])
    t0, made = time.time(), 0
    for i, r in enumerate(rows):
        if r["ImageID"] in done:
            continue
        rng = random.Random(r["ImageID"])
        kind = "local" if i % 2 == 0 else "global"
        color = rng.choice(COLORS)
        src = Image.open(Path(args.src) / f"{r['ImageID']}.jpg").convert("RGB")
        img = fit(src)
        w, h = img.size
        cls = r["cls"].lower()
        gen = torch.Generator("cuda").manual_seed(int(r["ImageID"][:8], 16))
        if kind == "local":
            x0, x1 = float(r["xmin"]) * w, float(r["xmax"]) * w
            y0, y1 = float(r["ymin"]) * h, float(r["ymax"]) * h
            pad = 0.04 * max(w, h)
            box = (max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad))
            mask = Image.new("L", (w, h), 0)
            ImageDraw.Draw(mask).rectangle(box, fill=255)
            strength = 0.99
            prompt = f"a {color} {cls}, realistic photo, natural lighting"
        else:
            mask = Image.new("L", (w, h), 255)
            strength = round(rng.uniform(0.45, 0.65), 2)
            prompt = f"a photo of a {color} {cls}, realistic, natural lighting"
        with torch.inference_mode():
            res = pipe(prompt=prompt, negative_prompt="blurry, distorted, cartoon, text, watermark",
                       image=img, mask_image=mask, width=w, height=h, strength=strength,
                       num_inference_steps=24, guidance_scale=7.0, generator=gen).images[0]
        if kind == "local":  # paste back untouched pixels outside the (feathered) edit region
            soft = mask.filter(ImageFilter.GaussianBlur(6))
            res = Image.composite(res, img, soft)
        name = f"{kind}_{r['ImageID']}.jpg"
        res.save(out / name, "JPEG", quality=92)
        writer.writerow([r["ImageID"], r["cls"], kind, color, strength, name]); meta.flush()
        made += 1
        if made % 25 == 0:
            rate = made / (time.time() - t0)
            print(f"{made} made ({rate * 60:.1f}/min), eta {(len(rows) - len(done) - made) / rate / 60:.0f} min", flush=True)
    print(f"done: {made} new edits in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
