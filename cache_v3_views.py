"""Cache the v3 LoRA logits for the v3.1 views 2-3 (va/te + all DOCCI) to compare fusions on equal views.
Output: results/finetune_v3/lora_v3_scores_v23.npz (keys "{k}_{v}" for v in 2, 3)."""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_benchmark as DB
from finetune_v3 import load_raw
from finetune_v31 import score_view
from finetune_lora import DEV
import photo_dda_detector as dda
ROOT = Path(__file__).resolve().parents[1]
S = DB.load_all(); sp = DB.make_split(S); raw = load_raw()
model = dda._load_model(use_adapted_head=True).to(DEV)
w = torch.load(ROOT / "experiments/results/finetune_v3/lora_v3.pt", map_location="cpu", weights_only=True)
params = dict(model.named_parameters())
with torch.no_grad():
    for n, t in w.items(): params[n].copy_(t)
cache = {}
for k in S:
    parts = [sp[k]["va"], sp[k]["te"]] + ([np.where(S[k]["gen"] == "docci")[0]] if k == "OF" else [])
    idx = np.unique(np.concatenate(parts)).astype(int)
    for v in (2, 3):
        full = np.full(len(S[k]["y"]), np.nan, np.float32)
        full[idx] = score_view(model, [raw[k][i] for i in idx], [f"{k}:{i}" for i in idx], v); cache[f"{k}_{v}"] = full
    print("cached", k, flush=True)
np.savez(ROOT / "experiments/results/finetune_v3/lora_v3_scores_v23.npz", **cache)
