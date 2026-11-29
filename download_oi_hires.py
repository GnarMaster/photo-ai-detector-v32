"""Download original-resolution Open Images photos (Flickr, CC BY 2.0) listed by select_oi_hires.py.
Keeps a file only if it is a valid image with long side >= 1600 px. Stops at --max images or --max-gb.
Writes data/oi_hires/<ImageID>.jpg and data/oi_hires/attribution.csv (author, license, landing page).
Usage: python -I experiments/download_oi_hires.py [--max 330] [--max-gb 1.2]
"""
import argparse, csv, io, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument("--max", type=int, default=330); ap.add_argument("--max-gb", type=float, default=1.2); ap.add_argument("--delay", type=float, default=3.0)
args = ap.parse_args()
root = Path(__file__).resolve().parents[1]
out = root / "data/oi_hires"; out.mkdir(parents=True, exist_ok=True)
rows = list(csv.DictReader(open(root / "data/oi_hires_candidates.csv", encoding="utf-8")))
lock, stats = threading.Lock(), {"ok": 0, "bytes": 0, "fail": 0, "small": 0}
kept = []
def stop():
    return stats["ok"] >= args.max or stats["bytes"] >= args.max_gb * 1e9
def fetch(r):
    if stop(): return
    dst = out / f"{r['ImageID']}.jpg"
    if dst.exists():  # resume: keep earlier downloads
        with Image.open(dst) as im: w, h = im.size
        with lock:
            stats["ok"] += 1; stats["bytes"] += dst.stat().st_size
            kept.append([r["ImageID"], r["cls"], w, h, r["author"], r["license"], r["landing"]])
        return
    try:
        req = urllib.request.Request(r["url"], headers={"User-Agent": "research-dataset-fetch/1.0"})
        for attempt in range(4):  # Flickr answers 429 when hurried: back off and retry
            try:
                data = urllib.request.urlopen(req, timeout=60).read(); break
            except urllib.error.HTTPError as e:
                if e.code != 429 or attempt == 3: raise
                time.sleep(30 * (attempt + 1))
        time.sleep(args.delay)
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
        if max(w, h) < 1600:
            with lock: stats["small"] += 1
            return
        with lock:
            if stop(): return
            dst.write_bytes(data); stats["ok"] += 1; stats["bytes"] += len(data)
            kept.append([r["ImageID"], r["cls"], w, h, r["author"], r["license"], r["landing"]])
            if stats["ok"] % 25 == 0: print(stats, flush=True)
    except Exception:
        with lock: stats["fail"] += 1
t0 = time.time()
with ThreadPoolExecutor(1) as ex:  # sequential + delay: polite to Flickr
    list(ex.map(fetch, rows))
with open(out / "attribution.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["ImageID", "cls", "width", "height", "author", "license", "landing"]); w.writerows(kept)
print("done", stats, f"{(time.time() - t0) / 60:.1f} min", flush=True)
