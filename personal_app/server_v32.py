"""Personal launcher: the team's inference server (port 8001) with the photo AI verdict swapped to v3.2.

Team files are NOT modified. This script imports the team server module, replaces its DDA calls
(`predict_dda`, `select_photo_score`) and post-processes `analyze_image_runtime`'s explanation texts,
then starts the same server. The team UI (vite on 5174, proxying to 8001) works unchanged.

    cd <repo root>; python -B -u experiments/personal_app/server_v32.py
"""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "AI" / "Multimodal" / "inference"))
sys.path.insert(0, str(ROOT / "experiments"))

import torch  # noqa: E402
from PIL import Image  # noqa: E402

import multimodal_inference_server as srv  # noqa: E402  team code, imported as-is
import photo_dda_detector as dda  # noqa: E402
from detector_v32 import DetectorV32  # noqa: E402

_DET: DetectorV32 | None = None
_DET_LOCK = threading.Lock()
_LAST = threading.local()  # v3.2 details of the current request (one request per server thread)

TIER_KO = {"ai": "AI 의심", "review": "애매함(추가 확인)", "ok": "AI 신호 약함"}
MODEL_NOTE = ("v3.2 개인 적용본: JPEG·PNG는 v3, WEBP는 v3.1이 판정하고, 긴 변 1600px 초과 사진은 1024px 사본도 "
              "AI로 나와야 AI로 봅니다. 학습에 쓰지 않은 시연형 평가에서 원본 94.8%, 메신저형 WEBP 85.9% 정답. "
              "실제 서비스 전체 정확도를 보장하지 않습니다.")


def detector() -> DetectorV32:
    global _DET
    with _DET_LOCK:
        if _DET is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = dda._load_model().to(device).eval()  # team loader; v3.2 swaps its own LoRA/fc per call
            _DET = DetectorV32(device=device, model=model)
            print(f"[v3.2] detector ready on {device}", flush=True)
        return _DET


def predict_dda_v32(image_path: Path) -> float:
    with Image.open(image_path) as im:
        out = detector().predict(im)
    _LAST.out = out
    print(f"[v3.2] {Path(image_path).name}: {out['branch']} {out['tier']} score={out['score']:.3f}", flush=True)
    return float(out["score"])  # >= 0.5 is exactly the 'ai' tier, matching the team's 0.5 rule


_team_select = srv.select_photo_score


def select_photo_score_v32(existing_fake: float, dda_fake: float) -> dict:
    comp = _team_select(existing_fake, dda_fake)
    out = getattr(_LAST, "out", None) or {}
    comp["ddaModel"] = {"variant": "v3.2", "branch": out.get("branch"), "tier": out.get("tier"),
                        "hiresCheck": out.get("hires_check")}
    comp["rule"] = "v3.2 primary (score >= 0.5 = AI tier); existing model is comparison only"
    return comp


_team_analyze = srv.analyze_image_runtime


def analyze_image_runtime_v32(image_path: Path, selected_mode: str, image_scope: str = "full-scene") -> dict:
    _LAST.out = None
    result = _team_analyze(image_path, selected_mode, image_scope)
    out = getattr(_LAST, "out", None)
    if not out:
        return result
    tier, branch = out["tier"], out["branch"]
    if tier == "review":
        result["summary"] = ("v3.2가 AI 신호를 약하게 감지했습니다(애매함). AI라고 단정할 수 없으니 "
                             "다른 각도 사진이나 원본 파일로 추가 확인하세요.")
    elif tier == "ai" and not result["detectorComparison"].get("disagreement"):
        result["summary"] = "v3.2 모델이 AI 생성 쪽으로 판단했습니다. 모델 점수만으로 생성 여부를 확정할 수는 없습니다."
    elif tier == "ok" and not result["detectorComparison"].get("disagreement"):
        result["summary"] = "v3.2 모델이 비AI 쪽으로 판단했습니다. AI 생성 가능성이 배제된 것은 아닙니다."
    result["reasoning"][0] = {"title": "v3.2 판별",
                              "body": f"판정 경로: {branch}, 단계: {TIER_KO[tier]}, 점수 {out['score'] * 100:.1f}% "
                                      f"(50% 이상이면 AI 의심). 기존 이미지 모델 점수는 비교용입니다. 검증된 생성 확률이 아닙니다."}
    for item in result.get("modalityJudgments", []):
        if item.get("label") == "DDA 이미지 판별":
            item["label"] = "v3.2 이미지 판별"
            item["verdict"] = TIER_KO[tier]
            item["reason"] = f"판정 경로 {branch}. " + MODEL_NOTE
    for item in result.get("modelTraits", []):
        if item.get("model") == "DDA":
            item["model"] = "DDA v3.2"
            item["contribution"] = MODEL_NOTE
    for item in result.get("metrics", []):
        if item.get("label") == "Model route":
            item["value"] = f"v3.2 · {branch}"
    for item in result.get("fusionSteps", []):
        if item.get("title") == "최종 모델":
            item["weight"] = "v3.2"
            item["logic"] = "v3.2 점수가 50% 이상이면 AI 의심, 그보다 조금 낮은 구간은 애매함으로 안내합니다."
    for bar in result.get("xai", {}).get("modalityBars", []):
        if bar.get("label") == "DDA 이미지 판별":
            bar["label"] = "v3.2 이미지 판별"
    return result


srv.predict_dda = predict_dda_v32
srv.select_photo_score = select_photo_score_v32
srv.analyze_image_runtime = analyze_image_runtime_v32

if __name__ == "__main__":
    detector()  # load before accepting requests
    srv.main()
