"""Train the final retrained head on all available data and save it in the team's head format.

Training data: real = ImageNet + DOCCI + Open Images product photos (+ VISION phones if given),
AI = all OpenFake images; every image also contributes its 50%-downscale + JPEG q75 copy.
Class-balanced logistic regression on DDA features (same 1024-d input as the team's fc layer).
Intended use: together with the team head (both flag -> "AI 의심", one flags -> "확인 필요").

Outputs (team code unchanged; swap by pointing active-head.json at the new file):
  .local/dda-head-adaptation/phone-head.pt     weight/bias + provenance keys checked by _apply_adapted_head
  experiments/results/phone-head-manifest.json training description (its SHA-256 = manifest_sha256)
  experiments/results/active-head.phone.json   ready-to-use config (does not overwrite the team's)
  experiments/results/phone_head.npz           same weights for the demo server
Usage: python experiments/export_team_head.py <openfake.npz> <openimages.npz> [vision.npz]
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import Data  # noqa: E402
from retrain_phone import probe_balanced  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "AI" / "Multimodal" / "inference"))
import photo_dda_detector as dda  # noqa: E402

OF, OI = Data(sys.argv[1]), Data(sys.argv[2])
VS = Data(sys.argv[3]) if len(sys.argv) > 3 else None
reals = np.where(OF.y == 0)[0]
fakes = np.where(OF.y == 1)[0]
real_parts = [OF.view["center"][reals], OF.view["jpeg"][reals], OI.view["center"], OI.view["jpeg"]]
if VS is not None:
    real_parts += [VS.view["center"], VS.view["jpeg"]]
Xr = np.concatenate(real_parts)
Xf = np.concatenate([OF.view["center"][fakes], OF.view["jpeg"][fakes]])
X = np.concatenate([Xr, Xf])
y = np.concatenate([np.zeros(len(Xr)), np.ones(len(Xf))]).astype(int)
clf = probe_balanced(X, y)
sc, lr = clf.named_steps["standardscaler"], clf.named_steps["logisticregression"]
w = (lr.coef_[0] / sc.scale_).astype(np.float32)
b = np.float32(lr.intercept_[0] - np.sum(lr.coef_[0] * sc.mean_ / sc.scale_))
assert np.allclose(1 / (1 + np.exp(-(X[:50] @ w + b))), clf.predict_proba(X[:50])[:, 1], atol=1e-3)

team_cfg = json.loads((ROOT / ".local" / "dda-detector" / "active-head.json").read_text(encoding="utf-8"))
manifest = {
    "description": "Retrained head (use with team head): class-balanced logistic regression on DDA features with JPEG augmentation",
    "real_sources": {"imagenet": int(np.sum(OF.gen == "imagenet")), "docci": int(np.sum(OF.gen == "docci")),
                     "openimages_products": int(OI.n),
                     "vision_phones_original": int(np.sum([g.startswith("vision-nat") for g in VS.gen])) if VS is not None else 0,
                     "vision_phones_whatsapp": int(np.sum([g.startswith("vision-wa") for g in VS.gen])) if VS is not None else 0},
    "ai_sources": {g: int(np.sum((OF.gen == g) & (OF.y == 1))) for g in sorted(set(OF.gen[OF.y == 1]))},
    "augmentation": "each image + copy downscaled 50% and re-encoded JPEG q75",
    "regularization_C": float(lr.C),
    "datasets": {"OpenFakeTiny core/test": "CC-BY-NC-4.0", "Open Images (Flickr photos)": "CC-BY-2.0 per image", "VISION (Univ. Florence)": "CC-BY-SA-4.0 (if used)"},
    "preprocessing": team_cfg["preprocessing"],
}
results = ROOT / "experiments" / "results"
manifest_path = results / "phone-head-manifest.json"
manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

head_path = ROOT / ".local" / "dda-head-adaptation" / "phone-head.pt"
torch.save({"weight": torch.from_numpy(w).reshape(1, -1).contiguous(), "bias": torch.tensor([float(b)], dtype=torch.float32),
            "base_checkpoint_sha256": team_cfg["base_checkpoint_sha256"], "manifest_sha256": manifest_sha,
            "preprocessing": team_cfg["preprocessing"]}, head_path)
head_sha = hashlib.sha256(head_path.read_bytes()).hexdigest()
cfg = {"version": 1, "head_path": ".local/dda-head-adaptation/phone-head.pt", "head_sha256": head_sha,
       "base_checkpoint_sha256": team_cfg["base_checkpoint_sha256"], "manifest_sha256": manifest_sha,
       "preprocessing": team_cfg["preprocessing"]}
cfg_path = results / "active-head.phone.json"
cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
np.savez(results / "phone_head.npz", w=w, b=b, C=lr.C)

# Prove the team loader accepts it unchanged (all hash/shape/dtype checks run).
class _Stub(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.base_model = torch.nn.Module()
        self.base_model.fc = torch.nn.Linear(1024, 1)
stub = _Stub()
dda._apply_adapted_head(stub, cfg_path)
assert torch.allclose(stub.base_model.fc.weight[0], torch.from_numpy(w))
print(f"saved {head_path.name} (C={lr.C}); team loader accepted it: {stub._photo_dda_info}")
