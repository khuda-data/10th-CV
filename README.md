# KHUDA 10기 CV 팀 작업공간 (`SelfiePreference v4`)

> **목표 (마감: 2027-01-06)**: macOS · Windows 데스크톱 로컬 웹캠 앱을 기반으로 **① 왼얼사/오얼사 판정 · ② 최적 각도 추천 · ③ 인과적으로 검증 가능한 4슬롯 부위 설명(XAI)**을 단일 동결 `DINOv2-base` 아키텍처로 통합하고, K-Face 160명 투표 · London 15인 투표 · K-Face 201명 조명 강건성 3축으로 검증합니다.

## 팀 협업 문서

| 문서 | 내용 |
|---|---|
| [docs/RFC_v4.md](docs/RFC_v4.md) | 7개 독립 검토(EGM)를 거쳐 확정한 v4 아키텍처 RFC |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | `E1`–`E8` 실험 분담표, Go/No-Go 기준, 마감·핸드오프 일정 |
| [docs/CONTRACTS.md](docs/CONTRACTS.md) | 공통 계약 (`yaw` 부호, 마스크/XAI, 번들/API 스키마) |
| [experiments/README.md](experiments/README.md) | 실험 폴더 구조 및 커밋 규칙 |

- **공개 저장소 보안 규칙**: 이 저장소는 **Public**입니다. 데이터셋 원본(`SCUT`/`London`/`BIWI`/`K-Face`), 암호화 팩(`*.enc`), 모델 체크포인트, 얼굴 이미지/캡처(`SelfieV3_*/`, `SelfieV4_*/`), 피드백 로그(`feedback*.jsonl`), 비밀번호·API 키는 절대 커밋하지 마세요(`.gitignore`로 차단됨).

---

# SelfiePreference v4

노트북 웹캠으로 촬영한 사진에서 **왼얼사·오얼사 판정**, **최적 각도 추천**, **4슬롯 개입 기반 부위 설명(XAI)**을 모두 내 컴퓨터에서만 계산하는 로컬 웹 앱입니다. 원본 영상은 외부 서버로 전송·저장되지 않습니다.

## 핵심 모델 구조 (`weights/v4`)

v4는 이전 v3의 3모델 앙상블(`A`/`A-Q`/`C`, DINOv2 + OpenCLIP)을 **단일 동결 `DINOv2-base` (`1536D`, OpenCLIP 제거)** 파이프라인으로 통합했습니다.

$$S_{\text{sym}}(x, \theta) = \big(w_{\text{vl}}^\top f_{\text{even}}(x) + b_{\text{vl}}\big) + c^\top \psi(|\theta|)$$

- **특징 추출 (`core/model.py`)**: 동결 `facebook/dinov2-base` (`f9e44c814b77203eaa57a6bdbbd535f21ede1415`) 원본과 좌우반전 이미지를 통과시킨 `1536D L2-norm([CLS, patch_mean])` 평균($f_{\text{even}}(x)$)을 사용해 모델의 좌우 방향 편향을 구조적으로 `0`으로 강제합니다.
- **시각 스코어러 (`scut_w`, `scut_b`)**: SCUT-FBP5500 매력도 회귀에 K-Face 반대 조명 페어의 판정 분산 공분산 페널티를 결합한 소프트 조명 불변 Ridge 정규화(`verdict_light_g0.3`) 가중치입니다.
- **대칭 각도 곡선 (`yaw_spline`)**: 짝함수 기저 $[u, u^2, u^3]$ ($u = \min(|\theta|, 30^\circ) / 30^\circ$)에 3개 가중치(`head_w[2:5] = [+0.88545, -0.02734, -0.90325]`)를 적용합니다. `S(+θ) - S(-θ)` 계산에서는 정확히 상쇄되어 Stage 1 좌우 판정에 영향을 주지 않습니다.
- **비활성 슬롯**: 번들 스키마(`selfie_bundle_v1`) 호환을 위해 `weights/v4/weights.npz`의 저차원 투영 행렬 `P`(`head_w[0]`)와 MediaPipe 기하 피처 8개 가중치(`head_w[5:13]`)는 모두 `0.0`으로 비활성화되어 있습니다.
- **MediaPipe의 실제 역할**: 3D 자세 추정(`yaw/pitch/roll`, `yaw < 0` = 왼쪽 얼굴 / `yaw > 0` = 오른쪽 얼굴), 정면 뺨 밝기 비대칭(`ΔL_cheek > 0.20`) 조명 게이트, 4슬롯 XAI 해부학적 픽셀 가림 마스크 생성에 사용됩니다.

## 4슬롯 픽셀 개입 XAI & 보류 규칙

- **4개 상호배타 영역**: `눈·눈썹`(`eyes_brows`), `코`(`nose`), `턱·하관`(`jaw_lower`), `얼굴 윤곽·피부톤`(`skin_global`).
- **개입 방식 (`pixel_occlusion_4region` / `loo_4slot`)**: 각 영역을 얼굴 평균색(`face_mean_rgb`)으로 가린 뒤 배치 1회(반전 포함 10장)로 점수 변화 `Δ = v_full - v_without_slot`을 계산합니다.
- **정직한 설명 원칙**:
  - `Δ > 0`인 활성 부위만 "유리하게/도움이 된 근거"로 언급하며, 점수를 깎은 `Δ < 0` 부위는 별도로 구분 표시합니다.
  - 공통 각도 스플라인이 포함되므로 부위별 `%` 정규화 대신 실제 `Δ` 변화량을 표시합니다.
  - `yaw_sign_mismatch`, 랜드마크 누락, 측면 조명(`|ΔL_cheek| > 0.20`), 추천 각도 대칭 쌍의 자세 오차(`> 4.0°`), 마스크 픽셀 부족, 노이즈 이하 점수 차이에서는 억지로 설명을 만들지 않고 **능동 보류**합니다.

## macOS에서 시작하기

macOS 13 이상에서 Apple Silicon(M 시리즈, MPS `float32` CPU 패리티 자동 검증)과 Intel Mac(CPU)을 지원합니다.

1. GitHub에서 **Code → Download ZIP**을 선택하거나 저장소를 clone합니다.
2. [Python 3.12.10 macOS 64-bit universal2 installer](https://www.python.org/downloads/release/python-31210/)로 Python 3.12를 설치합니다.
3. 터미널에서 폴더로 이동한 뒤 아래 명령을 실행합니다.

~~~bash
bash SelfiePreference_v3.command
~~~

첫 실행 시 `.venv` 생성, 필수 패키지 설치, 공개 모델([MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker), [DINOv2-base](https://huggingface.co/facebook/dinov2-base)) 다운로드 및 `weights/v4/manifest.json` 기준 SHA-256 검증을 자동으로 수행합니다. 종료하려면 Control+C를 누르세요.

## Windows에서 시작하기

1. 폴더를 쓰기 가능한 경로에 준비합니다.
2. [Python 3.12.10 Windows installer (64-bit)](https://www.python.org/downloads/release/python-31210/)를 설치합니다.
3. **SelfiePreference_v3.cmd**를 더블클릭합니다. 첫 실행 후에는 실행 창을 열어 둔 채 브라우저에서 사용합니다.

## 사용법

1. 정면에서 카메라 권한을 허용하고 상단 조명 배지를 확인합니다.
2. **촬영 시작**을 누른 뒤 고개를 좌우(`±30°`)로 천천히 돌립니다. 7개 구간(`-30, -20, -10, 0, +10, +20, +30°`, 허용 폭 `±3.0°`) 중 가장 선명하고 중앙에 가까운 프레임을 자동 수집하며, **정면(0°) + 대칭 2쌍 이상**을 모으면 조기 분석할 수 있습니다.
3. 결과 화면에서 최적 각도·추천 대역·좌우 판정·4슬롯 XAI 설명·평활화 각도 곡선을 확인하고, 원하면 1~5점 만족도 스칼라 피드백을 남길 수 있습니다.

## 코드 구조

| 단계 | 파일 | 역할 |
|---|---|---|
| 자세·크롭·마스크 | [core/pose.py](core/pose.py), [core/crop.py](core/crop.py), [core/masks.py](core/masks.py) | 정규 `yaw` 변환, 롤 보정 부호 검증, `blazeface_135` 크롭, `ΔL_cheek`, 4슬롯 폴리곤 |
| 번들·모델 | [core/artifact.py](core/artifact.py), [core/model.py](core/model.py) | `weights/v4` SHA-256 검증 로더, `1536D` `DINOv2-base`, `UnifiedScorer`, `occlude_pixels` |
| XAI·설명문 | [core/xai.py](core/xai.py), [core/feedback.py](core/feedback.py) | NW 가우시안 평활화, `loo_4slot`, 8단계 보류 FSM, 한국어 설명 생성, 스칼라 피드백 검증 |
| 캡처·엔진·서버 | [src/capture.py](src/capture.py), [src/v3_engine.py](src/v3_engine.py), [src/v3_server.py](src/v3_server.py) | `±30°` 7구간 수집, 스레드 안전 세션, 루프백 HTTP + CSP/토큰 인증 |
| UI | [web_v3/index.html](web_v3/index.html), [web_v3/app.js](web_v3/app.js), [web_v3/style.css](web_v3/style.css) | V4 한국어 인터페이스, XAI 막대, SVG 곡선, 연속 각도 다이얼 |

## 저장 파일 및 테스트

- **결과 저장** 버튼 클릭 시 `SelfieV4_YYYYMMDD_HHMMSS_ffffff/` 폴더에 `bucket_*.png`, `scores_v4.csv`, `summary_v4.json`이 저장됩니다. 개인 사진이 포함되므로 공유하지 마세요.
- 선택형 피드백은 이미지 없이 수치만 `feedback_v4.jsonl`에 기록됩니다.
- 계약·회귀 테스트 실행:

~~~bash
.venv/bin/python -m unittest discover -s tests -v
~~~

Windows:

~~~powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~
