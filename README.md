# 중고거래 사진 AI 판별 v3.2

중고거래 상대가 보낸 사진 **한 장**만 보고 AI 생성 사진인지 판별하는 모델입니다. 팀 프로젝트
[photo-verification](https://github.com/junha100/photo-verification)의 모델 성능 개선을 맡아 만든 개인 저장소입니다.
팀 저장소의 DDA 모델을 그대로 백본으로 쓰고, 그 위에 판정부와 학습 방식을 새로 만들었습니다.

## 성능

팀 평가와 같은 형식(실제 사진 200장 + AI 사진 200장, 정답 수)으로, 학습에 쓰지 않은 사진 400장을 채점했습니다.

| 같은 400장 | 정답 | AI 탐지 | 실제 사진 오탐 |
|---|---|---|---|
| 팀 현재 모델, 원본 파일 | 355/400 (88.8%) | 168/200 | 13/200 |
| **v3.2, 원본 파일** | **380/400 (95.0%)** | 184/200 | 4/200 |
| 팀 현재 모델, 메신저형 WEBP | 305/400 (76.3%) | 163/200 | 58/200 |
| **v3.2, 메신저형 WEBP** | **335/400 (83.8%)** | 160/200 | 25/200 |

팀이 발표한 303/400은 다른 사진 400장 기준이라 직접 비교할 수 없습니다. 실험 과정과 전체 수치는 [RESULTS.md](RESULTS.md)에 있습니다.

## 동작 방식

1. **파일 형식으로 담당 모델 선택**: WEBP 파일은 v3.1, JPEG·PNG는 v3.
2. **DDA 백본**(DINOv2 ViT-L/14 + LoRA): 사진을 줄이지 않고 가운데 336×336을 잘라 특징을 뽑습니다.
3. **판정자 세 개**: 미세조정한 LoRA 판정, 중간층(5·11·17·23층) 특징의 일반 판정부(MLP), AI 편집 판정부(MLP).
   각 점수를 실제 사진 분포로 표준화한 뒤 최댓값을 씁니다.
4. **고화질 이중 확인**: 긴 변이 1600px을 넘는 JPEG·PNG는 1024px 사본도 AI여야 AI로 판정합니다.
5. **3단계 결과**: AI 의심(점수 50% 이상) / 애매함 / AI 신호 약함. 점수는 확률이 아니라 기준선과의 거리입니다.

v3.1은 실제 사진과 AI 사진 양쪽에 WEBP·JPEG 압축과 크기 변경을 똑같이 섞어 다시 학습한 모델입니다.
v3는 학습 데이터의 WEBP 파일이 전부 AI여서 WEBP로 저장된 실제 사진을 AI로 오판했고, 이를 고치려고 만들었습니다.

## 설치와 실행

이 저장소는 팀 저장소 안의 `experiments` 폴더 자리에 놓고 씁니다. 팀 저장소의 DDA 코드와 체크포인트를 불러옵니다.

1. 팀 저장소를 받고 팀 README대로 `설치.cmd`를 실행해 모델(`.local/dda-detector/DDA_ckpt.pth` 등)을 받습니다.
2. 팀 저장소 폴더 안에서 이 저장소를 `experiments`라는 이름으로 받습니다.
   ```
   git clone <이 저장소 주소> experiments
   ```
3. Python 3.12 환경에 `requirements.txt`를 설치합니다. NVIDIA GPU가 있으면 CUDA용 PyTorch를 설치하세요.
   CPU로도 돌지만 사진 1장에 수 초~수십 초가 걸립니다.
4. 팀 저장소 폴더에서 실행합니다.
   ```
   python experiments/demo/server.py          # 시연 페이지: http://127.0.0.1:7860
   python experiments/detector_v32.py 사진.jpg  # 사진 한 장 판정
   ```

## 주요 파일

| 파일 | 내용 |
|---|---|
| `detector_v32.py` | 최종 판정기 (형식 분기 + 고화질 이중 확인) |
| `detector_v3.py` | v3/v3.1 공통 판정기 (LoRA 교체, 판정자 세 개, 3단계) |
| `results/v3_heads.pt`, `results/v31_heads.pt` | 판정부 가중치와 기준선 |
| `results/finetune_v3/lora_v3.pt`, `results/finetune_v31/lora_v31.pt` | 미세조정한 LoRA 가중치 |
| `demo/` | 시연용 웹 페이지와 서버 |
| `personal_app/server_v32.py` | 팀 앱 서버를 고치지 않고 판정만 v3.2로 바꿔 실행하는 스크립트 |
| `finetune_v3.py`, `finetune_v31.py`, `train_v3.py`, `train_v31.py` | 학습 코드 |
| `team_style_eval.py`, `stress_v31.py`, `demo_v31.py` | 평가 코드 |

학습·평가 코드를 다시 돌리려면 팀 저장소의 `data/` 폴더에 학습 데이터가 있어야 합니다. 데이터는 라이선스와 용량 때문에 포함하지 않았습니다.

## 한계

- 메신저형 WEBP로 바뀐 최신 서비스 AI 사진은 100장 중 72장만 잡습니다.
- 일부만 AI로 고친 사진은 전체 편집보다 덜 잡고(94.2% 대 99.2%), 가운데 336px 밖을 고친 경우는 보지 못합니다.
- 점수만으로 AI 여부를 확정하거나 보증할 수 없습니다.

## 출처와 라이선스

- DDA: https://github.com/roy-ch/Dual-Data-Alignment (Apache-2.0)
- DINOv2: https://github.com/facebookresearch/dinov2 (Apache-2.0)
- 학습 데이터에 비상업 라이선스(OpenFake 등, CC-BY-NC) 데이터가 포함되어, 이 저장소의 가중치는 수업·연구용으로만 사용합니다.
