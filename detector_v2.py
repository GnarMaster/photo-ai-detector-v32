"""v2 single-photo AI detector for the 중고나라 use case (drop-in helper next to photo_dda_detector).

Same backbone and preprocessing as production (official DDA checkpoint, CenterCrop 336, CLIP norm);
instead of the final CLS token only, it reads CLS + mean patch token from blocks 6/12/18/24 and
applies two linear heads (see train_v2.py):
  general : AI-generated photos, tuned for generators it has not seen
  edit    : real photos partly or wholly re-rendered by an AI editor
Verdict tiers ('ai' / 'review' / 'ok') use out-of-fold thresholds at 5% / 15% real-photo FPR.

    from detector_v2 import DetectorV2
    det = DetectorV2()                    # loads DDA_ckpt.pth + experiments/results/v2_heads.npz
    det.predict(PIL.Image.open(path))     # -> {"tier", "score", "general", "edit", ...}

`score` = sigmoid(max(general - t_general, edit - t_edit)) at the 'ai' thresholds, so score >= 0.5 is
exactly the 'ai' tier. It is a ranking score, not a calibrated probability.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "AI" / "Multimodal" / "inference"))
import photo_dda_detector as dda  # noqa: E402  team code, unchanged

HEADS = ROOT / "experiments" / "results" / "v2_heads.npz"


def _sig(x: float) -> float:
    return 1 / (1 + math.exp(-max(-40.0, min(40.0, x))))


class DetectorV2:
    def __init__(self, heads_path: Path = HEADS, device: str | None = None, model=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model if model is not None else dda._load_model(use_adapted_head=False).to(self.device).eval()
        self.vit = self.model.base_model.model
        h = np.load(heads_path)
        self.layers = [int(x) for x in h["layers"]]
        self.heads = {k: ((h[f"{k}_coef"] / h[f"{k}_scale"]).astype(np.float32),
                          float(h[f"{k}_intercept"] - np.sum(h[f"{k}_coef"] * h[f"{k}_mean"] / h[f"{k}_scale"])))
                      for k in ("A", "E")}  # StandardScaler folded into the linear weights
        self.thr_ai = [float(x) for x in h["thr_ai"]]
        self.thr_review = [float(x) for x in h["thr_review"]]

    @torch.inference_mode()
    def features(self, tensors: torch.Tensor) -> np.ndarray:
        with torch.autocast(self.device, dtype=torch.float16, enabled=self.device == "cuda"):
            outs = self.vit.get_intermediate_layers(tensors.to(self.device), n=self.layers, return_class_token=True, norm=True)
        return torch.cat([torch.cat([cls, patch.mean(1)], 1) for patch, cls in outs], 1).float().cpu().numpy()

    def scores(self, feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        (wa, ba), (we, be) = self.heads["A"], self.heads["E"]
        return feats @ wa + ba, feats @ we + be

    def verdict(self, general: float, edit: float) -> dict:
        m_ai = max(general - self.thr_ai[0], edit - self.thr_ai[1])
        m_rv = max(general - self.thr_review[0], edit - self.thr_review[1])
        tier = "ai" if m_ai >= 0 else "review" if m_rv >= 0 else "ok"
        return {"tier": tier, "score": _sig(m_ai), "general": float(general), "edit": float(edit),
                "general_flag": general >= self.thr_ai[0], "edit_flag": edit >= self.thr_ai[1]}

    def predict(self, img: Image.Image) -> dict:
        x = dda._TRANSFORM(img.convert("RGB")).unsqueeze(0)
        a, e = self.scores(self.features(x))
        return self.verdict(float(a[0]), float(e[0]))


if __name__ == "__main__":
    det = DetectorV2()
    for p in sys.argv[1:]:
        with Image.open(p) as im:
            print(p, det.predict(im))
