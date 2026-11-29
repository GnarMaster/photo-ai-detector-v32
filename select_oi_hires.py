"""Pick Open Images photos whose ORIGINAL (Flickr, full resolution) file is large, for the
high-resolution real-photo gap. Product-like classes typical of second-hand listings, excluding
every ImageID already used (data/openimages_selected.csv). Output: data/oi_hires_candidates.csv
Usage: python experiments/select_oi_hires.py <meta_dir with {validation,test}-images.csv, classes.csv> <bbox_dir> [n]
"""
import csv, random, sys
from collections import defaultdict
from pathlib import Path
meta, bbox_dir = Path(sys.argv[1]), Path(sys.argv[2]); n = int(sys.argv[3]) if len(sys.argv) > 3 else 450
CLASSES = ["Mobile phone", "Laptop", "Headphones", "Watch", "Handbag", "Backpack", "Footwear", "Camera",
           "Computer keyboard", "Computer mouse", "Tablet computer", "Sunglasses", "Bicycle", "Guitar",
           "Teddy bear", "Toy", "Lamp", "Chair", "Television", "Book", "Bottle", "Mug", "Wallet", "Suitcase",
           "Clock", "Hat", "Jacket", "Dress", "Shirt", "Jeans", "Boot", "High heels", "Sandal", "Luggage and bags"]
mid2name = {r[0]: r[1] for r in csv.reader(open(meta / "classes.csv", encoding="utf-8"))}
want = {m for m, nm in mid2name.items() if nm in CLASSES}
used = {r["ImageID"] for r in csv.DictReader(open("data/openimages_selected.csv", encoding="utf-8"))}
best = {}  # ImageID -> (class, box area)
for f in ("validation-bbox.csv", "test-bbox.csv"):
    for r in csv.DictReader(open(bbox_dir / f, encoding="utf-8")):
        if r["LabelName"] in want and r["IsGroupOf"] == "0" and r["IsDepiction"] == "0":
            a = (float(r["XMax"]) - float(r["XMin"])) * (float(r["YMax"]) - float(r["YMin"]))
            if a >= 0.10 and a > best.get(r["ImageID"], ("", 0))[1]:
                best[r["ImageID"]] = (mid2name[r["LabelName"]], a)
info = {}
for f in ("validation-images.csv", "test-images.csv"):
    for r in csv.DictReader(open(meta / f, encoding="utf-8")):
        info[r["ImageID"]] = r
by_cls = defaultdict(list)
for iid, (cls, a) in best.items():
    r = info.get(iid)
    if not r or iid in used or r["Rotation"] not in ("", "0", "0.0"):
        continue
    size = int(r["OriginalSize"] or 0)
    if 1_500_000 <= size <= 9_000_000 and r["OriginalURL"].startswith("https://"):
        by_cls[cls].append((iid, cls, r["OriginalURL"], size, r["License"], r["Author"], r["OriginalLandingURL"]))
rng = random.Random(0); picked = []
for v in by_cls.values(): rng.shuffle(v)
while len(picked) < n and any(by_cls.values()):  # round-robin over classes
    for c in sorted(by_cls):
        if by_cls[c] and len(picked) < n: picked.append(by_cls[c].pop())
with open("data/oi_hires_candidates.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["ImageID", "cls", "url", "size", "license", "author", "landing"]); w.writerows(picked)
from collections import Counter
print(len(picked), "picked;", f"{sum(p[3] for p in picked) / 1e9:.2f} GB if all download")
print(Counter(p[1] for p in picked).most_common())
