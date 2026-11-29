"""v3.1 robustness: image views, training augmentation and stress conditions shared by the v3.1 scripts.

Why: v3 learned two shortcuts. (1) WEBP / heavy compression -> "AI": every WEBP file in training was an AI
image, so a real phone photo sent as a small WEBP was flagged (real photos: 0% flagged as originals,
60-86% after WEBP q50). (2) Very smooth, zoomed-in crops -> "AI": a 336px center crop of a high-res photo
is a smooth patch, while AI images are ~1024px. Fix: apply the same compression / rescaling to real and AI
images alike, so neither property separates the classes.

Views (fixed per image, used for MLP features, thresholds and checkpoint selection):
  0 original | 1 re-shared (50% + JPEG q75) | 2 WEBP (long side <=1024, q 30-80 by image)
  3 high-res zoom (long side resized to 2048, up or down, bicubic, JPEG q92)
"""
from __future__ import annotations

import io
import random
import zlib

import torch
import torchvision.transforms.functional as TF
from PIL import Image

from extract_features import degrade, prep, NORM  # noqa: F401  (prep = production CenterCrop 336 + CLIP norm)

N_VIEWS = 4
VIEW_NAMES = ["원본", "재공유(50%+JPEG75)", "WEBP(1024, q30-80)", "고화질 확대(2048)"]


def encode(img: Image.Image, fmt: str, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, fmt, quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def resize_long(img: Image.Image, long: float, resample=Image.Resampling.BICUBIC, allow_up=True) -> Image.Image:
    s = long / max(img.size)
    if s >= 1 and not allow_up:
        return img
    return img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), resample)


def view(img: Image.Image, v: int, key: str = "") -> Image.Image:
    if v == 0:
        return img
    if v == 1:
        return degrade(img)
    if v == 2:
        q = 30 + zlib.crc32(key.encode()) % 51
        return encode(resize_long(img, 1024, Image.Resampling.LANCZOS, allow_up=False), "WEBP", q)
    if v == 3:
        return encode(resize_long(img, 2048), "JPEG", 92)
    raise ValueError(v)


_RESAMPLE = [Image.Resampling.BILINEAR, Image.Resampling.BICUBIC, Image.Resampling.LANCZOS]


def augment_v31(raw: bytes, rng: random.Random) -> torch.Tensor:
    """Same random treatment for real and AI images: rescale (down to 512 or up to 2.5x / 2600px),
    then none / JPEG q30-95 / WEBP q20-90, sometimes a second JPEG pass; center or random crop; hflip."""
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    if rng.random() < 0.5:
        long = rng.uniform(512, 1280) if rng.random() < 0.5 else rng.uniform(1280, 2600)
        long = min(long, max(img.size) * 2.5)
        img = resize_long(img, long, rng.choice(_RESAMPLE))
    c = rng.random()
    if c < 0.35:
        img = encode(img, "JPEG", rng.randint(30, 95))
    elif c < 0.65:
        img = encode(img, "WEBP", rng.randint(20, 90))
    if c < 0.65 and rng.random() < 0.15:
        img = encode(img, "JPEG", rng.randint(60, 95))
    w, h = img.size
    if rng.random() < 0.5 or w < 336 or h < 336:
        crop = TF.center_crop(img, [336, 336])
    else:
        x, y = rng.randint(0, w - 336), rng.randint(0, h - 336)
        crop = img.crop((x, y, x + 336, y + 336))
    if rng.random() < 0.5:
        crop = TF.hflip(crop)
    return NORM(TF.to_tensor(crop))


# fixed stress conditions for the final check (what a phone photo may go through before upload)
STRESS = {
    "원본": lambda im: im,
    "1024px JPEG q85": lambda im: encode(resize_long(im, 1024, Image.Resampling.LANCZOS, allow_up=False), "JPEG", 85),
    "메신저 가정 768px WEBP q60": lambda im: encode(resize_long(im, 1024 * 0.75, Image.Resampling.LANCZOS, allow_up=False), "WEBP", 60),
    "1024px WEBP q75": lambda im: encode(resize_long(im, 1024, Image.Resampling.LANCZOS, allow_up=False), "WEBP", 75),
    "1024px WEBP q50": lambda im: encode(resize_long(im, 1024, Image.Resampling.LANCZOS, allow_up=False), "WEBP", 50),
    "1024px WEBP q30": lambda im: encode(resize_long(im, 1024, Image.Resampling.LANCZOS, allow_up=False), "WEBP", 30),
    "2배 확대(최대 4096px)": lambda im: resize_long(im, min(max(im.size) * 2, 4096)),
}
