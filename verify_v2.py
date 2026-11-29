"""(1) detector_v2 on raw images == heads applied to cached features; (2) unseen-phone check: VISION 25
(WhatsApp-shared / native phone photos) scored by the or_rule setup that never saw VISION.
Usage: python experiments/verify_v2.py <benchmark_split.json>"""
import io, json, sys
from pathlib import Path
import numpy as np, pyarrow.parquet as pq, torch
from PIL import Image
from sklearn.model_selection import train_test_split
sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as B
from final_candidates import fit_weighted
from detector_v2 import DetectorV2
ROOT = Path(__file__).resolve().parents[1]; F = ROOT / "data/features"
det = DetectorV2()
for pq_path, npz in (("data/openfake_core_test.parquet", "openfake_ml.npz"), ("data/generated.parquet", "generated_ml.npz")):
    raws = [r["bytes"] for r in pq.read_table(ROOT / pq_path, columns=["image"]).column("image").to_pylist()[:40]]
    live = [det.predict(Image.open(io.BytesIO(r))) for r in raws]
    ml = np.load(F / npz)["ml"][:40, 0].astype(np.float32)
    a, e = det.scores(ml)
    cached = [det.verdict(x, y) for x, y in zip(a, e)]
    agree = np.mean([l["tier"] == c["tier"] for l, c in zip(live, cached)])
    diff = np.max(np.abs([l["general"] - c["general"] for l, c in zip(live, cached)]))
    print(f"{npz}: tier agreement {agree * 100:.0f}%, max |general score diff| {diff:.3f}")
# unseen phones
split = {k: np.array(v, dtype=int) for k, v in json.loads(Path(sys.argv[1]).read_text()).items()}
OF, OI, GE, VS = (B.load(str(F / f"{k}_ml.npz")) for k in ("openfake", "openimages", "generated", "vision"))
d_tr, _ = train_test_split(split["docci"], test_size=0.5, random_state=0)
d_tr, d_va = train_test_split(d_tr, test_size=0.2, random_state=0); ds = {"tr": d_tr, "va": d_va}
def pool(prefix, ew):
    parts = [(OF, split[f"im_{prefix}"], 0, 1.), (OI, split[f"oi_{prefix}"], 0, 1.), (OF, ds[prefix], 0, 1.), (OF, split[f"of_fake_{prefix}"], 1, 1.)]
    if ew: parts.append((GE, split[f"ge_{prefix}"], 1, 1.))
    return (np.concatenate([D["ml"][i, v] for D, i, _, _ in parts for v in (0, 1)]),
            np.concatenate([np.full(len(i), l) for _, i, l, _ in parts for v in (0, 1)]),
            np.concatenate([np.full(len(i), w) for _, i, _, w in parts for v in (0, 1)]))
A, E = fit_weighted(*pool("tr", 0)), fit_weighted(*pool("tr", 1))
Xv, yv, _ = pool("va", 0); sa, sb = A.decision_function(Xv[yv == 0]), E.decision_function(Xv[yv == 0])
for q in np.linspace(0.002, 0.05, 60):
    ta, tb = np.quantile(sa, 1 - q), np.quantile(sb, 1 - q)
    if np.mean((sa >= ta) | (sb >= tb)) <= 0.05: best = (ta, tb)
ta, tb = best
hd = torch.load(ROOT / ".local/dda-head-adaptation/candidate-head.pt", map_location="cpu", weights_only=True)
tw, tbias = hd["weight"][0].numpy(), float(hd["bias"][0])
sw = np.load(F / "pub_vision_swinv2.npz")["p_ai"]
for v, name in ((0, "원본"), (1, "재압축")):
    X = VS["ml"][:, v]
    flag = (A.decision_function(X) >= ta) | (E.decision_function(X) >= tb)
    team = (VS["last"][:, v] @ tw + tbias) >= 0
    print(f"VISION 폰 25장 ({name}): v2 방식 오탐 {flag.sum()}/25, 팀 모델 오탐 {team.sum()}/25, SwinV2 오탐 {(sw[:, v] >= 0.5).sum()}/25")
