"""Pack a folder of images into a parquet with the same columns extract_features.py reads.

VISION file names (D01_I_nat_0001.jpg / D01_I_natWA_0001.jpg) become model="vision-nat-D01" /
"vision-wa-D01" so experiments can hold out whole devices. Other folders: pass --label and --source.
Usage: python experiments/pack_folder.py <folder> <out.parquet> [--label real|fake] [--source NAME]
"""
import argparse
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("folder"); ap.add_argument("out")
ap.add_argument("--label", default="real"); ap.add_argument("--source", default="")
args = ap.parse_args()

rows = {"image": [], "label": [], "model": [], "type": []}
for path in sorted(Path(args.folder).iterdir()):
    if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
        continue
    m = re.match(r"(D\d+)_I_(nat|natWA)_\d+", path.stem)
    e = re.match(r"(local|global)_[0-9a-f]+$", path.stem)
    if m:
        source = f"vision-{'wa' if m[2] == 'natWA' else 'nat'}-{m[1]}"
    elif e:  # AI edits from generate_edits.py: local_<ImageID>.jpg / global_<ImageID>.jpg
        source = f"edit-{e[1]}"
    else:
        source = args.source or path.parent.name
    rows["image"].append({"bytes": path.read_bytes(), "path": path.name})
    rows["label"].append(args.label); rows["model"].append(source); rows["type"].append("phone")
pq.write_table(pa.table(rows), args.out)
print(f"packed {len(rows['label'])} images -> {args.out}")
