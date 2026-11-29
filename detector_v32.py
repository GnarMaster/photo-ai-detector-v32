"""v3.2 detector = v3 and v3.1 on one shared DDA backbone, chosen by the uploaded file's format.

  WEBP file          -> v3.1 (trained with WEBP / heavy compression on real and AI images alike; v3 flags
                        32-96% of real photos once they are saved as WEBP, v3.1 does not)
  JPEG / PNG / other -> v3   (best on originals and JPEG; JPEG compression alone does not fool it)
                        and, when the long side is > 1600px, the 1024px copy must ALSO reach the tier
                        (high-res consensus: a 336px center crop of a big photo is a smooth zoomed-in
                        patch that can look "AI"; the downscaled copy shows normal texture density)
Tiers as in v3 ('ai' / 'review' / 'ok'); `score` >= 0.5 is exactly the 'ai' tier (not a probability).

    det = DetectorV32()
    with Image.open(path) as im:
        det.predict(im)          # needs the PIL image as opened (im.format is used)
"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detector_v3 import DetectorV3, dda  # noqa: E402

RES = Path(__file__).resolve().parents[1] / "experiments" / "results"
HIRES = 1600


class DetectorV32:
    def __init__(self, device: str | None = None, model=None):
        self.v3 = DetectorV3(RES / "v3_heads.pt", device=device, model=model)
        self.v31 = DetectorV3(RES / "v31_heads.pt", device=self.v3.device, model=self.v3.model)
        self.v31._lock = self.v3._lock  # one backbone, weights swapped per call: one lock for both
        self.model, self.device = self.v3.model, self.v3.device

    def _one(self, det: DetectorV3, img: Image.Image) -> dict:
        return det.verdict(det.raw_scores(dda._TRANSFORM(img).unsqueeze(0))[0])

    def predict(self, img: Image.Image, fmt: str | None = None) -> dict:
        fmt = (fmt or img.format or "").upper()
        rgb = img.convert("RGB")
        if fmt == "WEBP":
            out = self._one(self.v31, rgb); out["branch"] = "v3.1 (WEBP)"
            return out
        out = self._one(self.v3, rgb); out["branch"] = "v3"
        if max(rgb.size) > HIRES:
            s = 1024 / max(rgb.size)
            small = self._one(self.v3, rgb.resize((round(rgb.width * s), round(rgb.height * s)), Image.Resampling.LANCZOS))
            out["hires_check"] = {"original_tier": out["tier"], "small_tier": small["tier"], "small_margin": small["margin"]}
            if small["margin"] < out["margin"]:  # both must agree -> keep the less suspicious verdict
                small["hires_check"] = out["hires_check"]; small["branch"] = "v3 (고화질 확인)"
                out = small
        return out


if __name__ == "__main__":
    det = DetectorV32()
    for p in sys.argv[1:]:
        with Image.open(p) as im:
            r = det.predict(im)
        print(p, r["branch"], r["tier"], round(r["score"], 3), r.get("hires_check", ""))
