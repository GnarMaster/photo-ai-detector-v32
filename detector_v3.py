"""v3 single-photo AI detector (demo scenario: people upload their own phone photos or AI images).

One DDA backbone (official checkpoint, same preprocessing as production: CenterCrop 336 + CLIP norm),
two sets of LoRA weights swapped in per image (they are small, ~3M params):
  official LoRA  -> 4 intermediate-layer features -> MLP 'general' (AI images) and MLP 'edit' (AI edits)
  fine-tuned LoRA (finetune_v3.py) + its head    -> logit 'lora'
Each score is standardized on validation real photos; v3 margin = max of the three.
Tiers: 'ai' (margin >= t_ai, best balanced accuracy on validation), 'review' (>= t_review), else 'ok'.
Held-out demo-benchmark accuracy: 95.5% (demo_fusion.py). `score` = sigmoid(margin - t_ai): a ranking
score where >= 0.5 is exactly the 'ai' tier, not a calibrated probability.

    from detector_v3 import DetectorV3
    det = DetectorV3()
    det.predict(PIL.Image.open(path))   # {"tier", "score", "parts": {"lora", "general", "edit"}, ...}
"""
from __future__ import annotations

import math
import sys
import threading
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "AI" / "Multimodal" / "inference"))
import photo_dda_detector as dda  # noqa: E402  team code, unchanged

HEADS = ROOT / "experiments" / "results" / "v3_heads.pt"


def _mlp(d, hidden):
    return torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(d, hidden), torch.nn.GELU(),
                               torch.nn.Dropout(0.3), torch.nn.Linear(hidden, 1))


class DetectorV3:
    def __init__(self, heads_path: Path = HEADS, device: str | None = None, model=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model if model is not None else dda._load_model(use_adapted_head=False).to(self.device).eval()
        self.vit = self.model.base_model.model
        h = torch.load(heads_path, map_location="cpu", weights_only=False)
        self.layers, self.t_ai, self.t_review = h["layers"], float(h["t_ai"]), float(h["t_review"])
        self.mu, self.sd = h["fuse_mu"].numpy(), h["fuse_sd"].numpy()
        self.mlps = {}
        for name in ("general", "edit"):
            net = _mlp(len(self.layers) * 2048, h["hidden"]); net.load_state_dict(h[name]["state"]); net.eval()
            self.mlps[name] = (net.to(self.device), h[name]["mu"].to(self.device), h[name]["sd"].to(self.device))
        params = dict(self.model.named_parameters())
        tuned = torch.load(ROOT / h["lora_weights"], map_location="cpu", weights_only=True)
        self.tuned = {n: t.to(self.device) for n, t in tuned.items()}
        self.official = {n: params[n].detach().clone() for n in self.tuned}  # official LoRA + current fc
        self._params = {n: params[n] for n in self.tuned}
        self._lock = threading.Lock()

    def _load(self, weights):
        with torch.no_grad():
            for n, p in self._params.items():
                p.copy_(weights[n])

    @torch.inference_mode()
    def raw_scores(self, x: torch.Tensor) -> np.ndarray:
        """x: (n, 3, 336, 336) normalized crops -> (n, 3) [lora, general, edit] raw scores."""
        x = x.to(self.device)
        with self._lock, torch.autocast(self.device, dtype=torch.float16, enabled=self.device == "cuda"):
            self._load(self.official)
            outs = self.vit.get_intermediate_layers(x, n=self.layers, return_class_token=True, norm=True)
            feats = torch.cat([torch.cat([cls, patch.mean(1)], 1) for patch, cls in outs], 1).float()
            self._load(self.tuned)
            lora = self.model(x).float().flatten()
            self._load(self.official)  # leave the shared backbone as the team code expects it
        cols = [lora]
        for name in ("general", "edit"):
            net, mu, sd = self.mlps[name]
            cols.append(net((feats - mu) / sd).squeeze(1))
        return torch.stack(cols, 1).cpu().numpy()

    def verdict(self, raw: np.ndarray) -> dict:
        z = (raw - self.mu) / self.sd
        m = float(np.max(z))
        tier = "ai" if m >= self.t_ai else "review" if m >= self.t_review else "ok"
        names = ("lora", "general", "edit")
        return {"tier": tier, "score": 1 / (1 + math.exp(-max(-40.0, min(40.0, m - self.t_ai)))),
                "margin": m - self.t_ai, "parts": {n: float(z[i]) for i, n in enumerate(names)},
                "flags": {n: bool(z[i] >= self.t_ai) for i, n in enumerate(names)}}

    def predict(self, img: Image.Image) -> dict:
        x = dda._TRANSFORM(img.convert("RGB")).unsqueeze(0)
        return self.verdict(self.raw_scores(x)[0])


if __name__ == "__main__":
    det = DetectorV3()
    for p in sys.argv[1:]:
        with Image.open(p) as im:
            print(p, det.predict(im))
