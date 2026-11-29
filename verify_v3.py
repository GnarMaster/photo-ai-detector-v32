"""detector_v3 on raw images vs. the cached numbers it was built from (LoRA logits from finetune_v3,
MLP scores from cached 4-layer features), on validation images of every source.
Usage: python experiments/verify_v3.py"""
import io, json, sys
from pathlib import Path
import numpy as np, pyarrow.parquet as pq, torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_benchmark as DB
from detector_v3 import DetectorV3
from finetune_v3 import PARQ
ROOT = Path(__file__).resolve().parents[1]
det = DetectorV3()
S = DB.load_all(); sp = DB.make_split(S)
cache = np.load(ROOT / "experiments/results/finetune_v3/lora_v3_scores.npz")
d_lora, d_mlp, agree, n = [], [], 0, 0
for k in ("OF", "OT", "RD", "OI", "GE"):
    idx = sp[k]["va"][:12]
    raws = pq.read_table(ROOT / PARQ[k][0], columns=["image"]).column("image").to_pylist()
    for i in idx:
        img = Image.open(io.BytesIO(raws[i]["bytes"])).convert("RGB")
        live = det.raw_scores(torch.stack([__import__("photo_dda_detector")._TRANSFORM(img)]))[0]
        feats = torch.tensor(S[k]["ml"][i, 0], dtype=torch.float32, device=det.device)[None]
        cached_mlp = [float(net((feats - mu) / sd)[0, 0]) for net, mu, sd in (det.mlps["general"], det.mlps["edit"])]
        ref = np.array([cache[f"{k}_0"][i], *cached_mlp])
        d_lora.append(abs(live[0] - ref[0])); d_mlp.append(np.max(np.abs(live[1:] - ref[1:])))
        agree += det.verdict(live)["tier"] == det.verdict(ref)["tier"]; n += 1
print(f"{n} images: max |LoRA diff| {max(d_lora):.3f}, max |MLP diff| {max(d_mlp):.3f}, tier agreement {agree}/{n}")
