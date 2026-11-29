"""Extract DDA penultimate features for several image views, plus the legacy v12 score.

One pass per image produces every view needed by evaluate.py, so each improvement
idea can be scored from cached features without re-running the 300M-param backbone.

Usage: python experiments/extract_features.py <dataset.parquet> <out.npz> [--limit N]
"""
from __future__ import annotations

import argparse
import io
import math
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.transforms import functional as TF
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "AI" / "Multimodal" / "inference"))
import photo_dda_detector as dda  # noqa: E402  (team code, unchanged)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CROP = 336
MAX_TILES_PER_SIDE = 4
NORM = T.Normalize([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])
TO_T = T.ToTensor()


def prep(img: Image.Image) -> torch.Tensor:
    """Same as production _TRANSFORM (CenterCrop pads small images with zeros)."""
    return NORM(TO_T(TF.center_crop(img, [CROP, CROP])))


def degrade(img: Image.Image) -> Image.Image:
    """Simulate a re-shared marketplace upload: downscale 50% and re-encode JPEG q=75."""
    w, h = img.size
    small = img.resize((max(1, w // 2), max(1, h // 2)), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    small.save(buf, "JPEG", quality=75)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def tile_boxes(w: int, h: int):
    """Evenly spaced 336px tiles covering the whole image (capped at 4x4)."""
    def starts(length):
        if length <= CROP:
            return [None]
        n = min(MAX_TILES_PER_SIDE, math.ceil(length / CROP))
        return [round(i * (length - CROP) / (n - 1)) for i in range(n)] if n > 1 else [(length - CROP) // 2]
    return [(x, y) for y in starts(h) for x in starts(w)]


def views(img: Image.Image) -> tuple[list[torch.Tensor], list[str]]:
    w, h = img.size
    out, names = [], []
    out.append(prep(img)); names.append("center")
    out.append(prep(TF.hflip(img))); names.append("flip")
    # Corners exactly as production predict_dda_regions (pads undersized first).
    corners = dda._dda_region_tensors(img)[1:]
    out.extend(corners); names.extend(["tl", "tr", "bl", "br"])
    out.append(prep(TF.resize(img, CROP))); names.append("resize")
    out.append(NORM(TO_T(img.resize((CROP, CROP), Image.Resampling.BICUBIC)))); names.append("squash")
    out.append(prep(degrade(img))); names.append("jpeg")
    for x, y in tile_boxes(w, h):
        if x is None or y is None:
            crop = TF.center_crop(img, [CROP, CROP]) if (x is None and y is None) else (
                TF.center_crop(img.crop((x, 0, x + CROP, h)), [CROP, CROP]) if y is None else
                TF.center_crop(img.crop((0, y, w, y + CROP)), [CROP, CROP]))
        else:
            crop = img.crop((x, y, x + CROP, y + CROP))
        out.append(NORM(TO_T(crop))); names.append("tile")
    return out, names


# ---- legacy v12 comparison model (copied from the inference server, unchanged logic) ----
def load_v12():
    import open_clip, timm

    class TripleFusionImageV12Model(nn.Module):
        def __init__(self, clip_feat_dim: int = 512):
            super().__init__()
            self.rgb_branch = timm.create_model("efficientnet_b4", pretrained=False, num_classes=0)
            self.fft_branch = timm.create_model("efficientnet_b4", pretrained=False, num_classes=0)
            self.clip_proj = nn.Sequential(nn.Linear(clip_feat_dim, 512), nn.ReLU(), nn.Dropout(0.2))
            f = self.rgb_branch.num_features
            self.fusion_head = nn.Sequential(nn.Linear(f + f + 512, 512), nn.ReLU(), nn.Dropout(0.3),
                                             nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 2))

        def forward(self, a, b, c):
            return self.fusion_head(torch.cat([self.rgb_branch(a), self.fft_branch(b), self.clip_proj(c)], 1))

    bundle = ROOT / "AI" / "Image" / "models" / "image_model_bundle" / "versionv12"
    ckpt = bundle / "weights" / "best.pt"
    clipw = bundle / "open_clip" / "timm_vit_base_patch32_clip_224.openai" / "open_clip_pytorch_model.bin"
    if not ckpt.exists() or not clipw.exists():
        print("[v12] weights missing; skipping legacy model", flush=True)
        return None
    model = TripleFusionImageV12Model().to(DEVICE)
    sd = torch.load(ckpt, map_location=DEVICE, weights_only=True)
    for key in ("model_state_dict", "state_dict", "model"):
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
            sd = sd[key]
            break
    model.load_state_dict(sd)
    model.eval()
    clip, _, clip_pre = open_clip.create_model_and_transforms("ViT-B-32", pretrained=str(clipw), device=DEVICE)
    clip.eval()
    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    return model, clip, clip_pre, tf


def v12_fake(img: Image.Image, state) -> float:
    import cv2
    model, clip, clip_pre, tf = state
    arr = cv2.resize(np.asarray(img), (224, 224), interpolation=cv2.INTER_AREA)  # production resize
    pil = Image.fromarray(arr)
    rgb = tf(pil)
    x = rgb.numpy()
    u, v = np.fft.fftfreq(x.shape[1]), np.fft.fftfreq(x.shape[2])
    uu, vv = np.meshgrid(u, v, indexing="ij")
    mask = 1 / (1 + np.exp(-10.0 * (np.sqrt(uu ** 2 + vv ** 2) - 0.1)))
    fft = np.stack([np.clip(np.fft.ifft2(np.fft.fft2(c) * mask).real, -1, 1) for c in x]).astype(np.float32)
    with torch.no_grad():
        cf = clip.encode_image(clip_pre(pil).unsqueeze(0).to(DEVICE))
        cf = (cf / cf.norm(dim=-1, keepdim=True).clamp_min(1e-8)).float()
        logits = model(rgb.unsqueeze(0).to(DEVICE), torch.from_numpy(fft).unsqueeze(0).to(DEVICE), cf)
    return float(torch.softmax(logits, 1)[0, 0])  # index 0 = fake, as in production


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    model = dda._load_model(use_adapted_head=False).to(DEVICE)  # pretrained fc; heads applied later
    fc_pre = {k: v.detach().cpu().float().numpy() for k, v in model.base_model.fc.state_dict().items()}
    head_path = ROOT / ".local" / "dda-head-adaptation" / "candidate-head.pt"
    head = torch.load(head_path, map_location="cpu", weights_only=True)
    fc_adapt = {k: head[k].float().numpy() for k in ("weight", "bias")}
    v12 = load_v12()

    table = pq.read_table(args.parquet, columns=["image", "label", "model", "type"])
    n = table.num_rows if not args.limit else min(args.limit, table.num_rows)
    feats, owners, kinds = [], [], []
    labels, gens, fmts, sizes, v12s, fp32_check = [], [], [], [], [], []
    t0 = time.time()
    for i in range(n):
        row = {c: table.column(c)[i].as_py() for c in ("image", "label", "model")}
        raw = row["image"]["bytes"]
        src = Image.open(io.BytesIO(raw))
        fmts.append(src.format or "?")
        img = src.convert("RGB")
        sizes.append(img.size)
        labels.append(1 if str(row["label"]).lower() in ("fake", "1", "ai", "generated") else 0)
        gens.append(str(row["model"]))
        tensors, names = views(img)
        batch = torch.stack(tensors).to(DEVICE)
        with torch.inference_mode(), torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
            f, _ = model(batch, return_feature=True)
        f = f.float().cpu().numpy()
        if i < 24:  # verify fp16 autocast matches fp32 on the production view
            with torch.inference_mode():
                f32, _ = model(batch[:1].float(), return_feature=True)
            fp32_check.append(float(np.abs(f32.cpu().numpy()[0] @ fc_pre["weight"][0] - f[0] @ fc_pre["weight"][0])))
        feats.append(f.astype(np.float16))
        owners.extend([i] * len(names))
        kinds.extend(names)
        v12s.append(v12_fake(img, v12) if v12 else np.nan)
        if (i + 1) % 50 == 0:
            rate = (i + 1) / (time.time() - t0)
            print(f"{i + 1}/{n}  {rate:.2f} img/s  eta {(n - i - 1) / rate / 60:.1f} min", flush=True)

    np.savez_compressed(
        args.out,
        feats=np.concatenate(feats), owner=np.array(owners), kind=np.array(kinds),
        label=np.array(labels), gen=np.array(gens), fmt=np.array(fmts), size=np.array(sizes),
        v12=np.array(v12s, dtype=np.float32),
        fc_pre_w=fc_pre["weight"], fc_pre_b=fc_pre["bias"],
        fc_adapt_w=fc_adapt["weight"], fc_adapt_b=fc_adapt["bias"],
    )
    print(f"done {n} images in {(time.time() - t0) / 60:.1f} min; fp16-vs-fp32 max logit diff "
          f"{max(fp32_check) if fp32_check else float('nan'):.4f}", flush=True)


if __name__ == "__main__":
    main()
