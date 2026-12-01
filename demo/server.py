"""Local demo: upload one image, compare the team model with the tested improvement ideas.

Runs on http://127.0.0.1:7860 . The team score is computed exactly like production
(photo_dda_detector: CenterCrop 336 + adapted head); the others reuse the same backbone pass.
"""
from __future__ import annotations

import io
import json
import math
import os
import sys
import tempfile
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "AI" / "Multimodal" / "inference"))
import photo_dda_detector as dda  # noqa: E402  team code, unchanged
from provenance_inspector import inspect_provenance  # noqa: E402
sys.path.insert(0, str(ROOT / "experiments"))
from detector_v2 import DetectorV2  # noqa: E402
from detector_v32 import DetectorV32  # noqa: E402

HOST = os.environ.get("HOST", "127.0.0.1")  # deploy: HOST=0.0.0.0
PORT = int(os.environ.get("PORT", "7860"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CROP = 336
MAX_BYTES = 25 * 1024 * 1024
LOCK = threading.Lock()

print("[demo] loading DDA ...", flush=True)
MODEL = dda._load_model(use_adapted_head=False).to(DEVICE)
FC_PRE = {k: v.detach().float().cpu().numpy() for k, v in MODEL.base_model.fc.state_dict().items()}
_head = torch.load(ROOT / ".local" / "dda-head-adaptation" / "candidate-head.pt", map_location="cpu", weights_only=True)
FC_TEAM = {k: _head[k].float().numpy() for k in ("weight", "bias")}
_demo = np.load(ROOT / "experiments" / "results" / "demo_head.npz")
DEMO_W, DEMO_B = _demo["w"].astype(np.float32), float(_demo["b"])
TUNED_THR = float(_demo["team_tuned_threshold"])
_phone = np.load(ROOT / "experiments" / "results" / "phone_head.npz")
NEW_W, NEW_B = _phone["w"].astype(np.float32), float(_phone["b"])
V2 = DetectorV2(device=DEVICE, model=MODEL)  # same backbone pass, 4 intermediate layers + 2 heads
V32 = DetectorV32(device=DEVICE, model=MODEL)  # v3 + v3.1 on the same backbone (LoRA swapped per call, then restored)
V3 = V32.v3
print(f"[demo] ready on {DEVICE}; tuned threshold {TUNED_THR:.3f}", flush=True)


def sig(x):
    return float(1 / (1 + math.exp(-max(-40.0, min(40.0, float(x))))))


def axis_starts(length: int) -> list[int]:
    if length <= CROP:
        return [(length - CROP) // 2]  # negative = padded (same as CenterCrop)
    n = min(4, math.ceil(length / CROP))
    return [round(i * (length - CROP) / (n - 1)) for i in range(n)]


def crop_tensor(img: Image.Image, x: int, y: int) -> torch.Tensor:
    # PIL crop pads out-of-bounds areas with black, matching CenterCrop's zero padding before normalization
    return dda._TRANSFORM.transforms[1](img.crop((x, y, x + CROP, y + CROP)))


def analyze(raw: bytes, filename: str) -> dict:
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="pv_demo_") as tmp:
        suffix = "".join(c for c in Path(filename).suffix.lower() if c.isalnum() or c == ".")[:8]
        path = Path(tmp) / ("upload" + suffix)  # never use the client's file name on disk (shared over the internet)
        path.write_bytes(raw)
        provenance = inspect_provenance(path)
        with Image.open(path) as src:
            fmt = src.format
            img = src.convert("RGB")
    w, h = img.size
    norm = dda._TRANSFORM.transforms[2]
    center = dda._TRANSFORM(img)  # production view
    regions = dda._dda_region_tensors(img)  # center, tl, tr, bl, br (production five-crop code)
    cx, cy = (w - CROP) // 2, (h - CROP) // 2
    rboxes = [(cx, cy), (0, 0), (max(w - CROP, 0), 0), (0, max(h - CROP, 0)), (max(w - CROP, 0), max(h - CROP, 0))]
    tiles = [(x, y) for y in axis_starts(h) for x in axis_starts(w)]
    tile_t = [norm(crop_tensor(img, x, y)) for x, y in tiles]
    batch = torch.stack([center, *regions, *tile_t]).to(DEVICE)
    with LOCK, torch.inference_mode(), torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
        feats, _ = MODEL(batch, return_feature=True)
        v2 = V2.verdict(*[float(s[0]) for s in V2.scores(V2.features(batch[:1]))])
        v3 = V3.verdict(V3.raw_scores(batch[:1])[0])
        v31 = V32.v31.verdict(V32.v31.raw_scores(batch[:1])[0])
        v32 = V32.predict(img, fmt)
    f = feats.float().cpu().numpy()
    team = lambda v: sig(v @ FC_TEAM["weight"][0] + FC_TEAM["bias"][0])  # noqa: E731
    p_team = team(f[0])
    p_pre = sig(f[0] @ FC_PRE["weight"][0] + FC_PRE["bias"][0])
    p_regions = [team(v) for v in f[1:6]]
    p_tiles = [team(v) for v in f[6:]]
    top2 = float(np.mean(sorted(p_tiles)[-2:]))
    p_demo = sig(f[0] @ DEMO_W + DEMO_B)
    p_new = sig(f[0] @ NEW_W + NEW_B)
    tier = v32["tier"]

    def method(key, name, score, thr, stats, note=""):
        return {"key": key, "name": name, "score": score, "threshold": thr, "flag": score >= thr,
                "stats": stats, "note": note}

    methods = [
        method("v32", "★ v3.2 최종 모델 (파일 형식별 v3/v3.1 + 고화질 이중 확인)", v32["score"], 0.5, [94.8, 93.2, 3.5],
               f"이 사진: {v32['branch']} 판정. 원본 94.8%, 메신저식 WEBP 85.9% (v3는 65.8%)"),
        method("v3", "v3 (참고, JPEG·PNG 담당)", v3["score"], 0.5, [95.5, 94.0, 3.0],
               "원본 사진에 가장 강함. WEBP로 저장된 실제 사진은 32~96%를 AI로 오판"),
        method("v31", "v3.1 (참고, WEBP 담당)", v31["score"], 0.5, [93.2, 94.4, 7.9],
               "WEBP·강한 압축·크기 변경을 실제/AI 양쪽에 섞어 재학습. 원본에서는 v3보다 약간 약함"),
        method("v2", "v2 모델 (참고, 중간층 4개 · 일반+편집 판정부)", v2["score"], 0.5, [89.8, 87.4, 7.8],
               f"일반 판정부 {'AI' if v2['general_flag'] else '통과'} · 편집 판정부 {'AI' if v2['edit_flag'] else '통과'} (둘 중 하나라도 걸리면 AI 의심)"),
        method("team", "팀 현재 모델", p_team, 0.5, [85.6, 76.8, 6.0], "실제 서비스와 같은 계산 (가운데 336px, 추가 학습 판정부)"),
        method("i1", "① 임계값 재조정", p_team, TUNED_THR, [87.2, 88.0, 13.5], f"같은 점수, 기준만 {TUNED_THR:.2f}로 낮춤"),
        method("i2", "② 5영역 최댓값", max(p_regions), 0.5, [87.3, 85.1, 10.5], "가운데·네 모서리 중 가장 의심스러운 곳"),
        method("i10", "⑩ 전체 타일 스캔 (상위 2개 평균)", top2, 0.5, [88.1, 88.2, 11.9], f"사진 전체를 {len(tiles)}칸으로 나눠 검사"),
        method("new", "⑪ 재학습 판정부 (상품 사진 포함)", p_new, 0.5, [None, 95.2, 2.7],
               "실제 상품 사진(Open Images)+JPEG 증강으로 재학습. 처음 보는 종류의 고화질 사진은 오탐 위험"),
        method("i8", "⑧ 재학습 판정부 (OpenFake만, 참고)", p_demo, 0.5, [96.4, 96.1, 3.2],
               "실제 상품 사진 없이 재학습. 상품 사진 오탐이 커서 쓰지 않음"),
        method("b0", "원본 DDA 판정부 (참고)", p_pre, 0.5, [78.9, 63.9, 6.9], "팀이 추가 학습하기 전"),
    ]
    return {
        "ok": True, "file": Path(filename).name, "format": fmt, "width": w, "height": h,
        "padded": w < CROP or h < CROP,
        "tier": tier, "final": v32, "v3": v3, "v31": v31, "v2": v2, "votes": {"team": p_team >= 0.5, "new": p_new >= 0.5},
        "methods": methods,
        "regions": [{"x": x, "y": y, "size": CROP, "score": s} for (x, y), s in zip(rboxes, p_regions)],
        "tiles": [{"x": x, "y": y, "size": CROP, "score": s} for (x, y), s in zip(tiles, p_tiles)],
        "provenance": {k: provenance.get(k) for k in ("status", "claims", "xmp_status", "c2pa", "notice")},
        "seconds": round(time.perf_counter() - started, 2),
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print("[demo]", fmt % args, flush=True)

    def send(self, status, body: bytes, ctype: str):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.send(HTTPStatus.OK, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/style.css":
            self.send(HTTPStatus.OK, (HERE / "style.css").read_bytes(), "text/css; charset=utf-8")
        elif self.path == "/healthz":
            self.send(HTTPStatus.OK, b"ok", "text/plain")
        else:
            self.send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

    def do_POST(self):
        if self.path != "/analyze":
            return self.send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BYTES:
                raise ValueError("이미지는 25MB 이하여야 합니다.")
            raw = self.rfile.read(length)
            name = self.headers.get("X-Filename", "upload")
            from urllib.parse import unquote
            result = analyze(raw, unquote(name))
            status = HTTPStatus.OK
        except Exception as error:  # noqa: BLE001
            result, status = {"ok": False, "message": f"분석 실패: {error}"}, HTTPStatus.BAD_REQUEST
        self.send(status, json.dumps(result, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")


if __name__ == "__main__":
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
