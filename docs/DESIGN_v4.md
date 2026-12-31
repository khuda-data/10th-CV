# SelfiePreference v4: 왼얼/오얼 판정, 최적 각도 추천, 입력 개입 기반 XAI 통합 설계

*   **Author:** ashcircle03
*   **Status:** Approved (Post Stage 5–9 Review — Option B)
*   **Date:** 2026-12-31
*   **Target Repository:** `khuda-data/10th-CV` (`main`) *(별도 연구·학습 워크스페이스: `khuda10th`)*

--------------------------------------------------------------------------------

## Overview

이 문서는 팀 공용 데스크톱 웹캠 앱 저장소 `khuda-data/10th-CV`(`jinhyuk1003/SelfiePreference` 기반, macOS · Windows 전용)를 2027-01-06 컨퍼런스 발표 전까지 개편하는 설계서다. 단일 동결 백본(`DINOv2-base`) 위에서 아래 세 기능을 하나의 수학 구조와 버전 관리 번들로 통합한다(**Option A**, 저자 선택: 2026-12-31 Stage 9 해결 시 유지 확정).

1. **왼얼/오얼 판정** — 본인 기준 왼쪽 뺨 노출(`왼얼`) vs 오른쪽 뺨 노출(`오얼`) 대칭 각도 비교
2. **최적 각도 추천** — 프레임별 노이즈 변동을 평활화한 연속 각도 곡선과 추천 대역 추정
3. **입력 개입 기반(모델 내부 인과적) XAI** — 모델에 들어가는 3개 얼굴 부위 토큰(및 대응 기하 특징)을 제거했을 때 출력이 어떻게 변하는지 정확 Shapley로 분해하고, 근거가 조명 잡음·마진 기준에 미달하면 능동 보류(abstention)

> **용어 표기**: 본 설계의 XAI는 모델 입력 개입(interventional feature removal)에 따른 출력 기여도 분해이며, 실제 사람의 미적 인식 인과(data-generating causality)를 증명하지 않는다. 안전 대체안 **Option B**(`verdict_light` 재스윕 + 4슬롯 픽셀 occlusion)는 `Fallback / Contingency` 절에 별도 유지한다.

최종 평가는 3축 + XAI 보조 지표로 고정한다: (a) K-Face 160명 고화질 블라인드 투표(`b3_train+b4_train` 80명 학습·보정 / `b1_test+b2_test` 80명 최종 검증), (b) Face Research Lab London Set 15인 블라인드 투표(전체 202쌍, 1,662표), (c) K-Face 201명 옆빛 강건성 평가, (d) XAI 충실도 및 보류율(Risk-Coverage 곡선).

## The Problem

현재 `khuda-data/10th-CV` 베이스라인 코드와 초기 v4 가설에는 실측 및 코드 대조로 확인된 4가지 결함이 있다.

1. **조명 변화에 따른 좌우 판정 붕괴**: K-Face 201명 실측(`artifacts/kface_experiments/kface_experiment_report.json`)에서 `verdict_light_g0.3`(조명 불변 정규화 γ=0.3)도 `±27°` 기준 `between_subj_sd = 0.0732`, `within_subj_light_sd = 0.1230`(`lighting_snr = between_subj_sd / within_subj_light_sd = 0.5954`)으로 조명 잡음이 개인차보다 크다. 반대 옆빛 뒤집힘률은 `L19↔L25 62.2%`, `L16↔L28 54.2%`이고, 9개 조명 대비 정면 `L1` 평균 뒤집힘률(`mean_flip_vs_L1`)은 비정규화 SCUT 기준선 `0.4008` 대비 `0.4074`로 소폭 악화되었다. 팀원 3명×4세션(12세션, `experiments/e5_capture_field/capture_tool.py` 예비 실측) 웹캠 데이터에서도 정면광(`\|ΔL_cheek\|` 중앙값 `0.029~0.183`)과 측면광(`0.217~0.560`)이 갈렸으며, 측면광에서는 3명 중 2명의 사람 셀프 판정 자체도 조명 방향에 따라 뒤집혔다.
2. **이중 백본·별도 헤드 충돌 및 80명 과적합**: 현재 `khuda-data/10th-CV`는 `DINOv2`와 `OpenCLIP`을 병용하며 `src/v3_engine.py`는 `allowed(info['side'])` 기반 hard gating으로 Stage 1(좌우)과 Stage 2(각도)를 연결한다(학습 목표·크롭·척도가 달라 `0°` 근처 불연속이나 방향 모순이 발생한다). 또한 K-Face 투표 학습 분할(`b3_train+b4_train`)은 80명(320장, 한쪽 측면, 정면광 `L1`만)뿐이므로 768~1,536차원 헤드를 직접 맞추면 과적합된다.
3. **Layer-12 패치 풀링 XAI의 비인과성**: register 토큰이 없는 `DINOv2-base`는 12개 전역 Self-Attention 층을 거치며 모든 패치 토큰에 얼굴 전체 정보가 섞이고 배경/경계 패치에 고노름 아티팩트 토큰이 생긴다(Darcet et al., ICLR 2024). 기존 `khuda10th/shared/model/siamese_ranker.py`의 `DINOv2Backbone`은 `F.normalize(cat([CLS, patch_mean]))`(1,536차원)을 반환해 비공간 `CLS`(768D)와 공통 L2 분모 때문에 부위별 가법 분해가 성립하지 않는다.
4. **촬영 UX 및 좌표·플랫폼 불일치**: 기존 `src/capture.py`의 17구간 순차 정지(각도당 3장, 총 51장; 내부 클래스명 `Burst`) 방식은 소요 시간과 조작 부담이 크다. `khuda10th`(`yaw < 0 = 왼얼`)와 레거시 `src/recommendation.py`/`src/capture.py`(`yaw > 0 = 왼얼`, `arcsin` 사용)의 부호가 반대이고, UI 각도 미리보기 스프라이트 `web_v3/angles.webp`(17장, `±40°`, `5°` 간격)와 평가 범위(`±30°`)가 어긋난다. `web_v3/app.js`의 `showAngle()`은 `angles.indexOf(angle)`을 써서 연속 `optimal_yaw_deg`에서 `-1`을 반환한다. `requirements.txt`와 `requirements-macos.txt`의 패키지 버전(`opencv-contrib-python`, `mediapipe`, `numpy`, `torch`, `pillow`, `open_clip_torch`)도 크게 어긋나 있으며, `src/v3_server.py`는 이미 루프백/`Host`/`Origin`/`X-App`/CSP(`<script src="/app.js" defer>`)를 갖췄으나 MediaPipe 호출(`det`, `mesh`)이 `guard` 락 안에서 실행된다. 또한 `src/capture.py`는 이미 `model_asset_buffer`와 `src/v3_server.py:110`의 `.close()`를 사용 중이고 Haar 폴백은 없다(단, `khuda10th/shared/features/face_crop.py`에서 코드를 이관할 때는 암묵적 Haar 폴백을 제외해야 한다).

이 설계(Option A)는 단일 동결 `DINOv2-base` 위의 좌우반전 대칭 잠재함수 `S_sym(x)`로 Stage 1/2 모순을 대수적으로 제거하고, `f_even(x)` 기반 조명 제거 부분공간 `P`(`k ≤ 8`), `ΔL_cheek` 조명 조정 요청 및 능동 보류, 입력 개입 기반 3부위 Shapley XAI(미달 시 Option B / 4슬롯 occlusion 전환), 버전 관리 번들(`manifest.json` + `weights.npz`)로 나머지 결함을 완화·감지·보류하는 것을 목표로 한다.

### 기준 모델 · 데이터셋 · 실험 범례

#### 기준 모델

| 식별자 | 백본 · 입력 | 학습 · 보정 방식 | 비고 |
|---|---|---|---|
| `A` | `DINOv2-base` (`1,536D`, `float64`) | SCUT-FBP5500 Ridge 회귀 | `10th-CV/weights/A.npz` |
| `A-Q` (`AQ`) | `DINOv2-base` (`1,536D`, `float64`) | `A` + Qwen 801쌍 선호 학습 | `10th-CV/weights/AQ.npz` |
| `C` (`OpenCLIP C`) | `OpenCLIP ViT-B-16` (`512D`, `float64`) | 각도 선호 헤드 | `10th-CV/weights/C.npz` |
| `verdict_light` / `verdict_light_g0.3` | `DINOv2-base` | SCUT 매력도 + `kface_train` 조명 불변 정규화(`γ=0.3`) | 가중치 위치: `khuda10th/artifacts/kface_experiments/best_kface_inv` |
| `v2` | Qwen2.5-VL 대리 라벨 + HDTF | VLM 대리 라벨 학습 | London `pilot_50` `52.1%` (기각 근거) |
| `Option A Zero-Shot` | `DINOv2-base` (`patch_mean` `768D`) | 동결 SCUT 1D prior + `f_even` 부분공간 `P` (선호 라벨 0장) | Tier 1 기준 모델 |

#### 데이터셋 · 분할 · 조명 코드

| 식별자 | 설명 |
|---|---|
| `kface_train` (199명) / `kface_test` (201명) | K-Face 총 400명 인물 단위 분할(`kface_light201` = `kface_test` 옆빛 평가 별칭; 요약표 일부 `200명` 오차는 `Risks & Limits`에서 확인 대상으로 추적) |
| K-Face 고화질 투표팩 160명 | 400명에서 조건·층화 추출(`864×576` → `384×384` JPEG q=88). `b3_train+b4_train`(80명 ⊆ `kface_train`, 각 4장 한쪽 측면 `0°/13°/27°/41°`, 정면광 `L1`), `b1_test+b2_test`(80명 ⊆ `kface_test`, 별칭 `kface_test80`). Stage 1 투표 각도: `C5(-27.18°)` vs `C9(+26.66°)` (`±27°`) |
| `L1`, `L16↔L28`, `L19↔L25` | `L1`: 정면 기준광. `L16↔L28`, `L19↔L25`: 좌/우 반대 옆빛 쌍. `mean_flip_vs_L1`: 정면 `L1` 대비 9개 조명 조건 평균 판정 뒤집힘률 |
| `london_15raters` / `pilot_50` | Face Research Lab London Set 102명×2표정(202쌍), 동아리 15인 블라인드 투표 1,662표. `pilot_50`은 문항당 15표가 완수된 핵심 50쌍(`v3`: `68.8% → 70.8%`, `McNemar p=1.0`) |
| `front_1`, `front_2`, `side_L`, `side_R` | 팀원 실측 세션 태그(`front_1/2`: 정면광 재측정, `side_L`: 왼쪽 뺨 측면광 `ΔL>0`, `side_R`: 오른쪽 뺨 측면광 `ΔL<0`) |

#### 실험 ID 매핑 (`E1`–`E8-B`)

| ID | 담당 (환경) | 목적 및 Go/No-Go 기준 |
|---|---|---|
| `E1` | 본인 (Aurora GPU) | `f_even(x)` 기반 조명 제거 부분공간 `P`(`k ∈ {4,6,8}`, `k=12` 진단) + `verdict_light` `ALPHAS_GRID` 재스윕(`khuda10th/ml/eval/kface_robustness_and_invariance.py:55`에 `np.logspace(-3,4,29)` 이미 로컬 반영) + 임베딩 캐시 생성 |
| `E2` | 본인 (Aurora GPU) | XAI 게이트(2027-01-02 오후): 물리적 토큰 삭제 vs `[MASK]` 치환 vs 4슬롯 픽셀 occlusion. 정확도 하락 `≤ 2%p` 및 충실도 통과 시 주력 유지 |
| `E3-A` / `E3-B` | 팀원 1 (로컬 CPU) | 3부위 `16×16` 패치 그리드 커버리지·반전 동변성(`< 1e-5`), 기하 특징 8개 반전 일관성 검증 |
| `E4` | 본인 (Aurora GPU) | `weights/{A,AQ,C}.npz`(`float64` 레거시 로더) 및 `verdict_light`를 London 15인·`kface_test`·`b1/b2_test`에 통일 평가 |
| `E5-A` / `E5-B` / `E5-C` | 팀원 2 (로컬 CPU·웹캠) | 15→9→7구간 소요 시간·재촬영 오차(`≤ 5°`), `ΔL_cheek` 현장 임계값, macOS Apple Silicon `MPS`↔CPU `float32` 오차(`< 1e-4`) 실측 |
| `E6` | 팀원 1 (로컬 CPU) | K-Face 160명 투표 QC(`Fleiss' κ`, 반분 일치율 상한, 무성의/오클릭 `< 400ms` 클릭 수, 연령·성별 분포, `isdisjoint` 단언) |
| `E7` | 본인 (Aurora GPU/CPU) | Tier 1 Zero-Shot vs Tier 2 `b3/b4_train` 5-fold 교차검증(CV) → `b1/b2_test` 단 1회 평가 + 최종 `σ_side`/`σ_angle`/`σ_phi` 산출·번들 생성 |
| `E8-A` / `E8-B` | 팀원 1 (CPU) / 팀원 2 (웹캠) | `E7` 예측 CSV 기반 `*_k` Risk-Coverage 곡선·Wilson 95% 신뢰구간(CI)·McNemar 검정(`E8-A`), 10~15명 최종 앱 실측(`E8-B`) |

## Goals

*   **G1 (조명 강건성 개선)**: 기존 `verdict_light_g0.3` 대비 K-Face 201명 반대 옆빛 뒤집힘률을 낮추고(`L16↔L28 < 54.2%`, `L19↔L25 < 62.2%`), `lighting_snr`을 올리며(`> 0.5954`), London `pilot_50` 다수결 정확도를 `≥ 68%`로 유지한다.
*   **G2 (단일 잠재함수 일관성 및 각도 재현성)**: 단일 좌우반전 대칭 함수 `S_sym(x)`로 Stage 1/2 모순을 대수적으로 제거한다. 동일 인물 재촬영(`front_1` vs `front_2`) 간 예측 최적 각도 오차를 `5°` 이하로 유지한다(대칭 쌍봉 피크는 가장 가까운 피크 쌍 거리로 계산).
*   **G3 (입력 개입 기반 XAI 및 능동 보류)**: 유지 캔버스(`skin_global`)를 고정하고 3부위(`eyes_brows`, `nose`, `jaw_lower`) 토큰과 대응 기하 특징을 동시 마스킹하는 정확 Shapley(`2³ = 8`)로 좌우 대조(`x(θ*)` vs `flip(x(-θ*))`)와 각도 대조(`x(θ*)` vs `x(0°)`)를 분해한다. `E2` 게이트(`b3/b4_train` CV 및 London `pilot_50`에서 비드롭아웃 동일 헤드 대비 정확도 하락 `≤ 2%p`, 충실도 평균 `|Δs_top| > |Δs_bottom|` 및 `> |Δs_random|`, Windows CPU 지연 `≤ 5s`) 미달 시 `Fallback / Contingency`로 전환한다.
*   **G4 (누수 차단 3축 + XAI 평가)**: Tier 1(Zero-Shot, K-Face 선호 라벨 0장)과 Tier 2(`b3/b4_train` 80명 5-fold CV → `b1/b2_test` 80명 단 1회 평가)를 분리하고, 정규화 ID 기준 `train_ids.isdisjoint(test_ids)` 단언과 `b1/b2_test` 실행 해시 기록을 강제한다.
*   **G5 (데스크톱 앱 안정성 및 계약 준수)**:
    *   런타임: `khuda-data/10th-CV`에서 macOS Apple Silicon MPS(`float32`, CPU 대비 최대 절대 오차 `< 1e-4` 통과 시 활성)와 Windows CPU로 기동 가능해야 한다.
    *   캡처·조명: `±30°` 7구간 또는 9구간 자유 회전 스윕(`0°` + 대칭 2쌍 이상 필수), 정면 `|yaw| ≤ 5°` 기준 `ΔL_cheek` 조명 조정 요청 및 미해결 시 Stage 1 능동 보류를 구현한다.
    *   계약·로그: 버전 관리 번들(`weights/v4/manifest.json` + `weights.npz`, `allow_pickle=False`, SHA-256), `negative_left_face_exposed` 부호 통일, 원시 사진 없는 스칼라 피드백 JSONL(`feedback_v4.jsonl`, opt-in)을 제공한다.

## Non-Goals

*   모바일(iOS/Android) 앱 개발 및 브라우저 온디바이스 WASM/WebGPU 추론
*   실시간 사용자 취향 보정 슬라이더(모델 기본 성능 평가 우선)
*   `MEBeauty` 데이터셋 신규 수집·정제·통합(후속 연구 이월)
*   시각언어모델(VLM) 대리 라벨 약지도 학습, 부위 정답 없는 다중인스턴스학습(MIL)/클래스활성화맵(CAM) 약지도 학습, VLM/LLM 사후 텍스트 설명 생성
*   피드백 수집 시 원시 얼굴 JPEG 저장 및 개인 촬영 데이터(`local_captures/`, `*.zip`, `*.npz`, `feedback*.jsonl`)의 공개 저장소 커밋
*   시연 앱 전용 160명 재적합 모델의 수치를 발표 평가표에 기재하는 행위

## Open Questions

*   **OQ1 (`E2` XAI 게이트, 2027-01-02 오후)**: `Layer-0` 물리적 토큰 삭제와 `[MASK]` 토큰 치환 중 어느 쪽이 정확도 하락 `≤ 2%p`, 충실도, Windows CPU 지연(`≤ 5s`)을 통과하는가? 미달 시 Option B / 4슬롯 픽셀 occlusion으로 전환한다.
*   **OQ2 (`E5-A` / `E5-B` 버킷 수 및 조명 임계값)**: 12세션 예비 실측(`front` 중앙값 `|ΔL_cheek|` `0.029~0.183` vs `side` `0.217~0.560`, 7·9구간 각각 평균 `8.7s` vs 15구간 평균 `9.4s`) 및 `kface_train`의 `(|ΔL_cheek|, S_sym 뒤집힘률)` 곡선을 바탕으로 `lighting_warn_threshold`를 `0.25`로 유지할지 `0.20~0.22`로 조정할지, 최종 앱 버킷을 7구간(`SUBSET_7`)과 9구간(`SUBSET_9`) 중 무엇으로 고정할지 결정이 필요하다.
*   **OQ3 (`E4` / `E7` 단일 백본 각도 성능)**: `b3/b4_train` 5-fold CV의 Best-Worst Scaling(BWS) 순서 정확도에서 단일 `DINOv2-base` 각도 점수가 `OpenCLIP C` 대비 **`> 5%p` 열세**이면 이중 백본 유지를 재검토한다.
*   **OQ4 (`E6` K-Face 160명 투표 품질)**: `2027-01-02 23:00 KST` 마감 시 평가자 수, `Fleiss' κ`, 반분 일치율 상한, 30대 집중(`89.4%`)이 Tier 2 보정 안정성에 미치는 영향을 확인한다.
*   **OQ5 (`E3-A` `±30°` 패치 커버리지)**: `blazeface_135` `224×224`(`16×16` 패치 그리드, 패치 `14×14px`)에서 3부위 폴리곤이 `±30°` 회전 시 패치별 면적 중첩 하한 `min_patch_weight = 0.5` 기준으로 0-패치 붕괴율 `0%`를 달성하는지 검증한다.

## Critical User Journeys (CUJs)

### CUJ 1: 균일 조명에서 자유 회전 촬영 후 판정·최적 각도·부위 설명 확인

*   **Given**: 사용자가 macOS 또는 Windows 데스크톱에서 `khuda-data/10th-CV` 앱을 실행하고 `weights/v4/manifest.json` + `weights.npz` 및 `dinov2-base` 가중치 SHA-256 검증이 통과했으며, 정면(`|yaw| ≤ 5°`) 좌우 뺨 조명 편차 `|ΔL_cheek|`가 `lighting_warn_threshold` 이하다.
*   **When**: 사용자가 카메라 앞에서 고개를 천천히 좌우(`-30° ~ +30°`)로 돌려 최소 `0°`와 대칭 2쌍 이상(기본 7~9구간)을 채운다.
*   **Then**: 품질 게이트를 통과한 구간별 대표 프레임이 메모리에 저장되고, 단일 `S_sym` 추론으로 왼얼/오얼 판정(또는 노이즈 범위 내 대칭), 연속 각도 곡선, 최적 각도 `θ*` 및 추천 대역이 표시된다. 이어서 `side_xai`(좌우 대조)와 `angle_xai`(각도 대조)의 3부위 Shapley 기여도가 독립적으로 출력되며(임계값 미만이면 보류 사유 표시), 사용자가 동의하고 제출한 경우에만 사진 없는 스칼라 피드백이 `feedback_v4.jsonl`에 기록된다.

### CUJ 2: 측면광 감지 시 조명 조정 요청 및 미해결 시 Stage 1 능동 보류

*   **Given**: 사용자가 창가나 스탠드 등 한쪽 조명 환경(`|ΔL_cheek| > lighting_warn_threshold`)에서 촬영을 시작한다.
*   **When**: 캡처 화면이 조명 불균형을 감지해 조명 조정 요청을 표시한다.
*   **Then**: 사용자가 조명을 정면에 가깝게 고쳐 임계값 안으로 들어오면 CUJ 1로 진행된다. 불균형이 해결되지 않은 채 완료하면 앱은 `better_side = "abstained"`, `stage1_abstained = true`, `side_xai.abstention_reason = "lighting_uneven"`을 반환하며, Stage 2 곡선·추천 각도는 **조명 경고 동반 참고치**로만 표시해 잘못된 왼얼/오얼 단정을 막는다.

### CUJ 3: 대칭/노이즈 미달 시 XAI 능동 보류

*   **Given**: 사용자가 균일 조명에서 촬영을 마쳤으나 좌우 점수 차이가 `side_abstain_k * σ_side` 이하이거나, 개별 대조 마진·부위 기여도가 기준 미만이다.
*   **When**: 서버가 추론과 3부위 Shapley 분해를 완료한다.
*   **Then**: 좌우 차이가 작으면 `better_side = "symmetric_within_noise"`, `side_xai.abstention_reason = "side_symmetric"`으로 좌우 설명을 보류하고 `angle_xai`는 독립 평가한다. 양측 대칭 피크 시 복수 구간(`recommended_bands`)을 표시하며, 근거 미달 부위 텍스트는 생성하지 않는다.

### CUJ 4: 오프라인 학습·3축 검증 후 버전 관리 번들 교체 및 앱 재기동

*   **Given**: Aurora GPU에서 `E1`·`E2`·`E4`·`E7` 및 `E8-A`가 완료되어 `weights/v4/manifest.json`과 `weights.npz`(`allow_pickle=False`, SHA-256 포함)가 생성되었다.
*   **When**: 새 번들을 `khuda-data/10th-CV/weights/v4/`에 배치하고 앱을 재기동한다(충실도 미달로 `xai.method`가 `pixel_occlusion_4region`인 번들 또는 Option B 전체 번들 포함).
*   **Then**: 앱과 서버 코드를 수정하지 않고 `manifest.json`과 `weights.npz`의 설정·가중치를 읽어 동작하며, SHA-256 불일치나 누락 필드가 있으면 즉시 시작을 거부한다.

--------------------------------------------------------------------------------

## Technical Plan (Architecture)

### 1. 전체 데이터 흐름

오프라인 학습·평가(Aurora RTX 3090 GPU)와 데스크톱 런타임(`khuda-data/10th-CV`, macOS MPS / Windows CPU)은 `weights/v4/` 번들(`manifest.json` + `weights.npz`)로만 연결한다.

```text
[오프라인: Aurora RTX 3090 GPU + 로컬 CPU]
  kface_train (199명, 선호 라벨 없음/메타데이터 사용)
    ├─► f_even(x) 임베딩 1회 캐시 ──► 일반화 고유값 분해 (Σ_yaw vs Σ_light + λI) ──► 부분공간 P (768×k, k ≤ 8)
    └─► (대조) verdict_light ALPHAS_GRID 재스윕 [Option B 기준선]
  SCUT-FBP5500 ──► 동결 DINOv2 patch_mean 위 선형 1D prior (scut_w, scut_b)
  b3/b4_train (80명, 정면 L1, BWS 4각도)
    └─► [E7] 5-fold 인물 CV (fold 내 StandardScaler + 3부위 토큰 드롭아웃 + Bradley-Terry)
             │
             ├─► [E2] XAI 게이트: 토큰 삭제 vs [MASK] 치환 vs 4슬롯 픽셀 occlusion (충실도/정확도/지연)
             ├─► [후행 σ 산출] 최종 S_sym으로 kface_train(|ΔL_cheek| ≤ θ) ──► σ_side, σ_angle, σ_phi[r]
             ├─► [E8-A] b3/b4_train CV Risk-Coverage ──► *_k 확정 → manifest.json 패치·재해시
             ▼
  번들 동결 (weights/v4/manifest.json + weights.npz + SHA-256)
             │
    ┌────────┴───────────────────────────────┐
    ▼                                        ▼
[오프라인 최종 평가 (3축 + XAI)]          [데스크톱 웹캠 런타임: khuda-data/10th-CV]
  · Tier 1 (Zero-Shot) vs Tier 2            브라우저 (미리보기만 CSS 반전, 원본 미반전 전송)
  · b1/b2_test (80명, 단 1회 해시 기록)             │
  · london_15raters (1,662표)                      ▼
  · kface_light201 (옆빛 뒤집힘/SNR)         자유 스윕 캡처 + 품질 게이트 + 정면 ΔL_cheek 감시
  · XAI 충실도·보류율                         (session_lock → inference_lock 단방향 락)
                                                   │
                                      ┌────────────┴────────────┐
                                      ▼ (landmark_missing 등)   ▼ (정상)
                               조기 종료 / 보류 응답    FaceCropper (blazeface_135, crop_meta)
                                                        + 3부위 마스크(원본 1회, 반전 flip)
                                                        + extract_geom_features (8개)
                                                                │
                                                                ▼
                                                        동결 DINOv2-base (patch_mean 768D) + S_sym(x)
                                                        ├─ lighting_uneven 시 Stage 1/side_xai 보류
                                                        ├─ Stage 1: Δ_side(θ*) & 자세 편차 게이트
                                                        ├─ Stage 2: NW 가우시안 평활 + recommended_bands
                                                        └─ XAI: 최대 48회 순전파 (LOO 폴백 포함)
                                                                │
                                                                ▼
                                                        JSON 응답 (side_xai / angle_xai 분리)
                                                        └─ 브라우저 UI: angles.webp 스프라이트 어댑터
                                                        └─ (사용자 동의 제출 시) feedback_v4.jsonl
```

### 2. 좌표계, 크롭 변환, `ΔL_cheek`, 3부위 마스크, 기하 계약

1. **표준 Yaw 부호 및 해부학적 검증 (`core/pose.py`)**:
   * 내부 표준 `yaw_sign_convention = "negative_left_face_exposed"`(`yaw_deg < 0`: 본인 왼쪽 뺨 노출, `yaw_deg > 0`: 본인 오른쪽 뺨 노출).
   * `rotation_matrix_to_canonical_ypr(rot)`: 입력 `3×3` 또는 `4×4` 좌상단 회전 행렬에 `YXZ` 내재 분해(`atan2`)를 적용하고 부호를 반전해 `(yaw_deg, pitch_deg, roll_deg)`를 반환한다(`experiments/e5_capture_field/capture_tool.py` 구현 이관; 레거시 `src/capture.py`의 `arcsin` 대체).
   * `legacy_to_canonical_yaw(yaw_legacy) = -yaw_legacy`.
   * `check_yaw_sign_anatomical(yaw_deg, landmarks_px) -> bool`: 미반전 전면 카메라 영상(가로 `x`가 좌→우 증가)에서 본인 왼쪽 뺨이 노출되면 코끝(인덱스 `1`)이 본인 오른쪽 어깨 방향(이미지 왼쪽)으로 이동한다. 따라서 `|yaw_deg| >= 10°`일 때 `(yaw_deg < 0) == ((nose_x - eye_mid_x) < 0)`(눈 중앙: `[33, 133]` 및 `[263, 362]` 평균의 중점)를 검사하고 `|yaw_deg| < 10°` 또는 `|dx| < 1e-3`이면 `True`를 반환한다. 불일치 시 `yaw_sign_mismatch`로 판정을 중단한다.
2. **UI 스프라이트 어댑터 격리 (`web_v3/angles.webp`)**:
   * `web_v3/angles.webp`(17프레임, `-40°..+40°`, `5°` 간격 각도 미리보기 시트)는 브라우저 UI 표시 계층에만 격리한다.
   * 변환 식: `sprite_idx = clamp(round((sign_mult * yaw_deg + 40) / 5), 0, 16)`. `sign_mult ∈ {-1, +1}`는 구현 시 `yaw_deg = -20°` 입력이 본인 왼쪽 뺨 스프라이트를 가리키는지 육안 확인 + 단위 테스트 단언으로 확정해 `manifest.json`에 저장한다. 서버가 `sprite_idx`를 계산하지 않고 JS가 `manifest.json`의 `sprite_sign_mult`로 단일 계산한다.
3. **크롭 변환 보존 및 Fail-Closed 검출 (`core/crop.py`)**:
   * `blazeface_135`: MediaPipe `FaceDetector`(`model_asset_buffer`) 바운딩 박스 기반 `crop_margin = 1.35` 정방형 크롭(`224×224`, 검정 0 패딩, 축소 `INTER_AREA` / 확대 `INTER_LINEAR`).
   * `(crop_rgb_224, crop_meta)` 반환: `crop_meta = (x1, y1, side, pad)` (`pad = (pad_left, pad_top, pad_right, pad_bottom)` 4-tuple). 원본 랜드마크 `p` → 크롭 좌표 `p' = (p - [x1, y1] + [pad_left, pad_top]) * (224 / side)`.
   * 검출 실패 시 `None`을 반환(fail-closed, `landmark_missing`). `khuda10th/shared/features/face_crop.py`에서 이관 시 암묵적 Haar 폴백은 제외한다.
4. **뺨 밝기 비대칭 `ΔL_cheek` 수식 (`capture_tool.py` 일치)**:
   * 색공간: `Y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)`.
   * ROI 인덱스(미반전 영상 기준): 본인 오른쪽 뺨(화면 왼쪽) `[50, 101, 118, 119, 123, 205]`, 본인 왼쪽 뺨(화면 오른쪽) `[280, 330, 347, 348, 352, 425]`.
   * 각 중심 주위 반경 `half = max(6, int(0.06 * face_w))` 사각 패치 평균 `L_right`, `L_left`.
   * `delta_l_cheek = (L_left - L_right) / max(1.0, 0.5 * (L_left + L_right))` (양수 = 왼쪽 뺨이 더 밝음).
   * **측정 기준 프레임**: 회전 시 Lambertian 음영 오경보를 막기 위해 **정면 프레임(`|yaw_deg| ≤ 5°`)**에서 판정한다.
5. **3부위 소프트 마스크 (`core/masks.py`)**:
   * 정규 부위 ID(고정 순서): `["eyes_brows", "nose", "jaw_lower"]`, 유지 캔버스: `skin_global` (`4슬롯` 공통 계약).
   * MediaPipe 468 폴리곤 그룹:
     * `eyes_brows`: 좌/우 눈·눈썹 윤곽(`[70, 63, 105, 66, 107, 336, 296, 334, 293, 300, 383, 374, 386, 362, 133, 145, 159, 33, 156, 124]` 볼록껍질, 좌/우 분리 합집합).
     * `nose`: 콧등·콧볼(`[168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 327, 48, 278, 102, 331]` 볼록껍질).
     * `jaw_lower`: 입술·하관·턱선(`[234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 454, 61, 291, 0, 17]` 하부 폴리곤).
     * `skin_global`: 위 3부위 외 얼굴 내부·헤어·윤곽 패치.
   * **계산 위치 및 이산 드롭 규칙**: 이미 크롭된 `224×224` 영상 좌표계에서 픽셀 래스터화 후 `14×14` 평균 풀링으로 `(3, 16, 16)` 연속 면적 중첩 비율을 단 1회 계산한다. `flip(I)`용 마스크는 `torch.flip(mask, dims=[-1])`로 반전한다(검증 비교 대상: 반전된 랜드마크로 재계산한 마스크, `max_err < 1e-5`). 이산 토큰 제거는 `weight >= min_patch_weight (0.5)`인 패치에 적용하며, 경계 중복 패치는 최대 가중치 부위 1곳에만 귀속한다.
6. **기하 특징 (`core/geometry.py`) — 8개 비율 및 부위 매핑**:
   * `extract_geom_features(landmarks_px, yaw_deg, frame_is_mirrored=False) -> dict[str, float]` (`frame_is_mirrored=True`이면 내부에서 `x` 반전 후 계산).

| 특징 키 | 수식 개요 | 반전 대칭성 | 귀속 부위 (Shapley 동시 마스킹) |
|---|---|---|---|
| `ear_mean` | `(EAR_L + EAR_R) / 2` | 짝수 (`+`) | `eyes_brows` |
| `ear_diff` | `EAR_L - EAR_R` | 홀수 (`-`) | `eyes_brows` |
| `eye_width_ratio_diff` | `(w_eye_L - w_eye_R) / max(1, w_eye_L + w_eye_R)` | 홀수 (`-`) | `eyes_brows` |
| `brow_eye_height_asym` | `(h_brow_L - h_brow_R) / max(1, face_h)` | 홀수 (`-`) | `eyes_brows` |
| `nose_offset_norm` | `(nose_x - eye_mid_x) / max(1, face_w)` | 홀수 (`-`) | `nose` |
| `nose_width_to_eye` | `dist(alar_L, alar_R) / max(1, inter_ocular)` | 짝수 (`+`) | `nose` |
| `jaw_taper_ratio` | `dist(gonion_L, gonion_R) / max(1, zygoma_w)` | 짝수 (`+`) | `jaw_lower` |
| `mouth_corner_asym` | `(y_corner_L - y_corner_R) / max(1, face_h)` | 홀수 (`-`) | `jaw_lower` |

### 3. 단일 잠재함수 `S_sym(x)` 및 저자유도 캘리브레이션

1. **백본 풀링 확정 및 단일 백본 `SCUT prior`**:
   * 동결 `DINOv2-base`에서 비공간 `CLS`를 제외하고 **`patch_mean`(`768D`, L2 정규화 전 원시 평균)**을 특징 `f(x)`로 사용한다(토큰 드롭핑과 동일한 공간 토큰 집합 위에서 정의).
   * `SCUT-FBP5500` 동결 1D prior(`scut_w ∈ ℝ^{768}`, `scut_b ∈ ℝ`)는 **동일 동결 `DINOv2-base` `patch_mean` 위 선형 헤드**로 학습해 단일 백본을 유지한다(`manifest.json`에 `scut_prior_sha256` 기록). 추론 시 개인 내 중심화는 스윕 평균 차감 `s_scut(x) - mean_{θ ∈ sweep} s_scut(x(θ))`로 계산하며, Shapley 평가 중에는 기준 스윕 평균 상수를 고정한다.
2. **`f_even(x)` 기반 비지도 조명 제거 부분공간 (`E1`)**:
   * `S_sym` 선형 헤드는 홀수 성분 `f_odd(x) = 0.5 * (f(x) - f(flip(x)))`를 대수적으로 소거하므로, 공분산은 대칭화된 특징 **`f_even(x) = 0.5 * (f(x) + f(flip(x)))`** 위에서 계산한다.
   * `kface_train`(199명, `subject_id`, `cam_id`, `light_id` 메타데이터만 사용)에서 `max wᵀΣ_yaw w / wᵀ(Σ_light + λI)w`를 풀어 상위 `k ≤ 8`차원 투영 행렬 `P ∈ ℝ^{768×k}`를 얻는다(`k ∈ {4, 6, 8}` 탐색, `k=12`는 진단 전용). `(k, λ)`는 `b3_train+b4_train` 내부 5-fold CV로 선택하며 `between_subj_sd`와 `Δ_side` 분산을 병행 점검한다.
   * `E1`에서 `f_even(x)` 및 `b3/b4_train` 임베딩을 1회 캐시해 `E7`/`E8-A`를 CPU 수 초 내 반복 실행한다.
   * `Option B` 비교 기준선인 `verdict_light`의 `ALPHAS_GRID`는 `khuda10th/ml/eval/kface_robustness_and_invariance.py:55`에 이미 `np.logspace(-3, 4, 29)`로 반영되어 있으므로 Aurora 재스윕만 수행한다.
3. **~20파라미터(최대 `20~22` + 절편) 헤드 및 BWS→Bradley-Terry 계약**:
   * 입력 벡터: `Pᵀ f_even` (`k ≤ 8`) + `s_scut_centered` (1) + 대칭 `angle_spline` 기저 `[|yaw|/30, (|yaw|/30)^2, (|yaw|/30)^3]` (3; K-Face `±41°` 샘플은 `30°`로 클램핑하고 제외 ablation 병행) + `extract_geom_features` (8). 총 `12 + k` (`k=8` 시 20파라미터 + 절편 1).
   * BWS 4각도 쌍 변환: `Best > Mid_1, Best > Mid_2, Best > Worst, Mid_1 > Worst, Mid_2 > Worst` (5쌍, 중간 2장 tie 제외). Stage 1 좌우 쌍과 가중치 `1:1`로 Bradley-Terry 쌍대 손실 최소화.
   * 5-fold 인물 CV 내부에서만 `StandardScaler`를 적합(누수 방지)하고 L2 페널티 `α ∈ np.logspace(-3, 4, 29)` 탐색.
4. **좌우반전 대칭 잠재함수와 Stage 1/2 통합**:
   * `S_sym(x) = 0.5 * (S(x) + S(flip(x)))`. `flip(x)` 호출 시 반전된 `224×224` 영상, `torch.flip(mask, dims=[-1])`, `-yaw_deg`, 부호 규칙이 반영된 `geom_features`를 함께 전달한다.
   * **물리적 한계 명시**: `S_sym`은 모델의 내재적 좌우 편향만 제거한다. 촬영 당시 좌우 조명 비대칭은 `P`/`verdict_light`와 정면 `ΔL_cheek` 게이트가 담당한다(`b3/b4_train`은 정면광 `L1`만 포함하므로 조명 강건성에 기여하지 않는다).
   * **Stage 1 (좌우 대칭 비교)**: 홀수 함수 `Δ_side(θ) = S_sym(x(+θ)) - S_sym(x(-θ))` (`+` = 오른얼 우세, `-` = 왼얼 우세). 대표 평가 각도는 `|θ*|`이며, 매칭 버킷 자세 편차 게이트 `||θ*| - |θ_mirror|| ≤ max_pair_pose_err_deg (4°)`를 만족해야 한다(초과 또는 `-θ*` 버킷 누락 시 `pose_mismatch` 보류).
   * **Stage 2 (연속 각도 곡선)**: Nadaraya-Watson 가우시안 평활(`gaussian_sigma_deg = 0.75 * bucket_step_deg`, 관측 `[min_yaw, max_yaw]` 외삽 클램핑 — `khuda10th/shared/scoring.py:32` `smooth_and_decide` 이관). 평가 버킷은 `capture_tool.py`와 정확히 정렬되는 `5°` 배수만 사용한다: 7구간 `{-30, -20, -10, 0, +10, +20, +30}` (`SUBSET_7`), 9구간 `{-30, -25, -20, -10, 0, +10, +20, +25, +30}` (`SUBSET_9`). 동점 시 최소 `|yaw|`를 우선한다.

### 4. 입력 개입 기반 XAI 연산자 및 `σ_*` 보류 상태 머신

1. **주력 방식 (`layer0_shapley_3region`)**:
   * **마스킹 방식 검증 (`E2`)**: DINOv2의 iBOT(image BERT pre-training with online tokenizer) 사전학습은 학습된 `[MASK]` 토큰 치환 기반이므로, `E2`에서 (a) 물리적 토큰 삭제(희소 시퀀스, `position_embeddings` 슬라이싱, `CLS` 인덱스 `0` 보존)와 (b) `[MASK]` 토큰 치환의 정확도/충실도/지연을 비교해 승자를 `manifest.json`에 고정한다. 학습 시 동일 3부위 토큰 드롭아웃(또는 마스킹)을 적용한다.
   * **비토큰 입력 동시 마스킹**: 제거되는 부위 `r`에 귀속된 `geom_features`는 학습 평균값(또는 `0`)으로 동시 치환해 비토큰 경로 누수를 막는다.
   * **정확 Shapley 공식**: 두 키프레임 대조(`side_xai`: `x(θ*)` vs `flip(x(-θ*))`, `angle_xai`: `x(θ*)` vs `x(0°)`; 연속 `θ*`는 최근접 캡처 버킷 사용)에서 `v_diff(S) = S_sym(x_a^(S)) - S_sym(x_b^(S))`로 두고, 효율성 항등식 **`v_diff(N) - v_diff(∅) = Σ_{r ∈ N} φ_r`**, `canvas_residual = v_diff(∅)`를 기록한다.
   * **실행 비용**: `S_sym` 2-pass 평가로 인해 키프레임 3장(`θ*`, `-θ*`, `0°`) × `2³ = 8` 부분집합 × `2(orig+flip)` = **최대 48회 ViT 순전파**를 캡처 완료 후 1회만 실행한다. Windows CPU 목표 지연 `≤ 5s`(초과 시 `algorithm: "loo_4slot"` 폴백). `14×14px` 패치 경계 양자화 한계는 UI 툴팁과 발표 리포트에 명시한다.
2. **4슬롯 통일 안전 대체 (`pixel_occlusion_4region`)**:
   * 주력 방식과 동일한 **4슬롯**(`eyes_brows`, `nose`, `jaw_lower`, `skin_global`)을 공유한다. 가림 픽셀 값은 얼굴 영역 평균 RGB(대조 옵션: 가우시안 블러 `σ=15`), 기본 알고리즘은 Leave-One-Out 4회다.
   * UI는 `manifest.json["regions"]["ids"]`를 동적 순회한다. `E2`에서 충실도만 미달 시 `xai.method` 교체, 정확도 하락 `> 2%p` 시 비드롭아웃 가중치 포함 **Option B 전체 번들** 롤백으로 단일화한다.
3. **`σ_*` 후행 산출 및 `*_k` 2단계 보정 (순환 의존 제거)**:
   * `E7`에서 최종 `S_sym` 가중치를 고정한 **뒤**, `kface_train` 중 균일 조명 필터(`|ΔL_cheek| ≤ lighting_warn_threshold`)를 통과한 인물·동일 각도 조명 쌍에서 연산자별 표준편차 **`σ_side`**, **`σ_angle`**, **`σ_phi[r]`**을 개별 산출한다(`kface_train \ (b3+b4)` 119명과 비교해 in-sample 과소추정 여부 점검).
   * 이어서 `E8-A`가 **`b3_train+b4_train` 5-fold CV**에서 `σ` 배수(`0.5~2.0`, 스텝 `0.1`) Risk-Coverage 곡선을 그려 `side_abstain_k`, `angle_band_k`, `xai_abstain_k`를 확정하고 `manifest.json`을 패치·재해시한다.
   * 아래 표는 **위→아래(top-down) 우선순위**로 평가한다(`side_xai`와 `angle_xai`는 독립 객체다).

| 우선순위 | 조건 | `better_side` | `stage1_abstained` | `optimal_yaw_deg` / `recommended_bands` | `side_xai` / `angle_xai` |
|---|---|---|---|---|---|
| 1 | `yaw_sign_mismatch` (`\|yaw\| ≥ 10°`) | `"abstained"` | `true` | `null` / `[]` | 둘 다 `abstained=true`, `"yaw_sign_mismatch"` |
| 2 | `landmark_missing` (fail-closed) | `"abstained"` | `true` | `null` / `[]` | 둘 다 `abstained=true`, `"landmark_missing"` |
| 3 | `\|ΔL_cheek\| > lighting_warn_threshold` (`\|yaw\| ≤ 5°`) | `"abstained"` | `true` | 곡선 참고치(경고 동반) | 둘 다 `abstained=true`, `"lighting_uneven"` |
| 4 | `pose_mismatch` (`\|\|θ*\| - \|θ_mirror\|\| > 4°` 또는 `-θ*` 누락) | `"abstained"` | `true` | 곡선 출력 | `side_xai`: `abstained=true`, `"pose_mismatch"` / `angle_xai`: 독립 평가 |
| 5 | 대조 쌍 키프레임 중 3부위 유효 패치 0개 (`weight < 0.5`) | 정상 판정 | `false` | 정상 출력 | 해당 대조만 `abstained=true`, `"mask_underflow"` |
| 6 | `\|Δ_side(θ*)\| < side_abstain_k * σ_side` 또는 양측 대칭 피크(`\|S_sym(-θ_p) - S_sym(+θ_p)\| < side_abstain_k * σ_side`, prominence ≥ `0.5 * σ_angle`, 피크 간격 ≥ `15°`) | `"symmetric_within_noise"` | `false` | 복수 구간 `[[low_L, high_L], [low_R, high_R]]` 반환(중앙값 `0°` 금지) | `side_xai`: `abstained=true`, `"side_symmetric"` / `angle_xai`: 독립 평가 |
| 7 | `\|θ*\| ≤ 5°` (정면 구간 최적) | 정상 판정 | `false` | `θ*` 및 정면 대역 | `angle_xai`: `abstained=true`, `"margin_below_noise"`(정면 구간 내로 `0°` 대비 유의한 차이 없음) |
| 8 | 전체 대조 마진 `\|ΔS\| < xai_abstain_k * σ_side/angle` (또는 부위별 `\|φ_r\| < xai_abstain_k * σ_phi[r]`) | 정상 판정 | `false` | 정상 출력 | 전체 마진 미달 시 해당 대조 `abstained=true`, `"margin_below_noise"` / 개별 부위 미달 시 `active=false` |

### 5. 자체 완결형 스키마 및 런타임 안전성

#### 5.1 버전 관리 번들 (`weights/v4/manifest.json` + `weights.npz`)

```json
{
  "schema_version": "selfie_bundle_v1",
  "artifact_id": "v4_option_a_20270104",
  "eval_eligible": true,
  "git_sha": "<commit>",
  "weights_sha256": "<sha256>",
  "dinov2_safetensors_sha256": "<sha256>",
  "scut_prior_sha256": "<sha256>",
  "backbone": {
    "backbone_id": "facebook/dinov2-base",
    "revision": "<pinned_hf_commit_sha>",
    "pooling": "patch_mean_unnorm_768",
    "image_size": 224,
    "patch_size": 14,
    "grid_hw": [16, 16],
    "num_register_tokens": 0
  },
  "preprocess": {
    "crop_mode": "blazeface_135",
    "crop_margin": 1.35,
    "yaw_sign_convention": "negative_left_face_exposed",
    "sprite_sign_mult": -1,
    "bucket_centers_deg": [-30, -25, -20, -10, 0, 10, 20, 25, 30],
    "min_symmetric_pairs": 2,
    "max_pair_pose_err_deg": 4.0
  },
  "regions": {
    "ids": ["eyes_brows", "nose", "jaw_lower"],
    "canvas_id": "skin_global",
    "min_patch_weight": 0.5
  },
  "xai": {
    "method": "layer0_shapley_3region",
    "token_mode": "drop_or_mask_from_e2",
    "occlusion_fill": "face_mean_rgb",
    "algorithm": "exact_shapley_3"
  },
  "calibration": {
    "sigma_side": 0.0,
    "sigma_angle": 0.0,
    "sigma_phi": { "eyes_brows": 0.0, "nose": 0.0, "jaw_lower": 0.0 },
    "side_abstain_k": 1.0,
    "angle_band_k": 1.0,
    "xai_abstain_k": 1.0,
    "lighting_warn_threshold": 0.25,
    "gaussian_sigma_deg": 5.625,
    "yaw_range_deg": [-30.0, 30.0],
    "front_yaw_deg": 5.0
  },
  "geom_feature_names": [
    "ear_mean", "ear_diff", "eye_width_ratio_diff", "brow_eye_height_asym",
    "nose_offset_norm", "nose_width_to_eye", "jaw_taper_ratio", "mouth_corner_asym"
  ]
}
```

*   **`weights.npz` 필수 키(`allow_pickle=False`, 전원 `float32`)**: `P (768, k)`, `scut_w (768,)`, `scut_b ()`, `head_w (D,)`, `head_b ()`, `scaler_mean (D,)`, `scaler_std (D,)`, `spline_knots (3,)` (`D = k + 1 + 3 + 8`).

#### 5.2 추론 응답 JSON (좌우/각도 독립 보류)

```json
{
  "session_id": "uuid",
  "artifact_id": "v4_option_a_20270104",
  "better_side": "left",
  "stage1_abstained": false,
  "side_margin_norm": 1.42,
  "optimal_yaw_deg": -17.5,
  "recommended_bands": [[-22.5, -12.5]],
  "yaw_curve": [{ "yaw_deg": -30.0, "score": 0.12 }],
  "lighting_imbalance": 0.14,
  "lighting_warning": false,
  "xai": {
    "method": "layer0_shapley_3region",
    "side_xai": {
      "abstained": false,
      "abstention_reason": null,
      "canvas_residual": 0.02,
      "reasons": [{ "region_id": "jaw_lower", "delta": 0.08, "active": true }]
    },
    "angle_xai": {
      "abstained": false,
      "abstention_reason": null,
      "canvas_residual": 0.04,
      "reasons": [{ "region_id": "nose", "delta": 0.07, "active": true }]
    }
  }
}
```

#### 5.3 스칼라 피드백 JSONL (`feedback_v4.jsonl`, opt-in)

```json
{
  "session_id": "uuid",
  "timestamp_utc": "2027-01-05T06:00:00Z",
  "artifact_id": "v4_option_a_20270104",
  "os_platform": "darwin-arm64",
  "device": "mps",
  "mediapipe_version": "0.10.21",
  "captured_buckets": 9,
  "lighting_imbalance": 0.14,
  "lighting_warning_fired": false,
  "better_side": "left",
  "stage1_abstained": false,
  "optimal_yaw_deg": -17.5,
  "side_xai_abstained": false,
  "angle_xai_abstained": false,
  "user_satisfaction_1to5": 4,
  "user_selected_yaw_deg": -20.0
}
```

*   저장 경로: 저장소 루트 `feedback_v4.jsonl` (gitignored, 모듈 전역 `threading.Lock`, 단일 파일 5 MB 초과 시 로테이션).
*   Windows `PermissionError` 시 대체 기록(spillover) 파일 `feedback_v4_spill_<YYYYMMDD_HHMMSS>.jsonl`에 UTF-8 개행 단위로 `flush`한다. 대체 파일에서도 `OSError`가 나면 경고를 출력하고 해당 기록만 드롭한다.

#### 5.4 런타임 보안 · 동시성 · 오프라인 검증

*   **웹 서버**: `127.0.0.1:0` 루프백, `Host`/`Origin`/`X-App` 검증, `Cache-Control: no-store`, CSP(`default-src 'self'; script-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'`). 인라인 `<script>` 없이 HTML `<meta name="app-token" content="__TOKEN__">`로 토큰을 전달한다. 업로드 상한 `4,000,000` bytes.
*   **메모리 수명**: 세션 종료·예외·타임아웃(600s) 시 메모리의 캡처 프레임 배열을 즉시 파기하며 디스크에 원시 이미지를 쓰지 않는다.
*   **락 획득 순서**: `session_lock` → `inference_lock` 단방향 고정. MediaPipe(`det`, `mesh`) 호출을 `guard`(상태 락) 밖 `inference_lock`으로 이동한다.
*   **macOS Apple Silicon `MPS` 검증**: `E5-C`에서 고정 더미/샘플 픽스처(희소 토큰 경로 포함)로 `float32`(autocast 비활성) MPS vs CPU 최대 절대 오차 `< 1e-4`를 1회 확인하며, 초과 시 `cpu`로 자동 폴백한다(매 기동 이중 추론 생략).
*   **오프라인 가중치**: `prepare_models.py`로 `data/dinov2-base`와 `data/face_landmarker.task`를 사전 캐시하고, 기동 시 `manifest.json`의 `dinov2_safetensors_sha256`·`weights_sha256`을 대조한다.

### 6. 2단 누수 차단 평가 프로토콜 (3축 + XAI)

*   **분할 불변식**: 정규화 `canonical_person_id` 기준 `assert train_ids.isdisjoint(test_ids)`. `b1_test+b2_test`(80명) 최종 평가는 실행 시 입력·번들 SHA-256을 로그 파일에 기록해 단 1회만 수행한다.
*   **Tier 1 (Zero-Shot)**: `Option A Zero-Shot`과 레거시 베이스라인(`A`, `A-Q`, `C`, `verdict_light`)을 `b1/b2_test`(80명)에서 비교(160명 참고치는 별도 표기).
*   **Tier 2 (저자유도 보정)**: `b3/b4_train`(80명) 5-fold 인물 CV → `b1/b2_test`(80명) 단 1회 비교.
*   **리포트 항목 (3축 평가 + XAI)**: `(a) kface_test80` 정확도·Wilson 95% CI·`Fleiss' κ`·반분 상한, `(b) london_15raters`(1,662표, `pilot_50` 포함) 정확도·McNemar 검정, `(c) kface_light201` 반대 옆빛 뒤집힘률(`L16↔L28`, `L19↔L25`, `mean_flip_vs_L1`)·`lighting_snr`, `(d) XAI` 충실도(`mean |Δs_top| > |Δs_bottom|`, `> |Δs_random|`) 및 보류율(Risk-Coverage).
*   **시연 전용 재적합 격리**: 평가 수치 동결 후 별도 브랜치/번들(`eval_eligible: false`)에서만 160명 동일 하이퍼파라미터 재적합을 허용한다.

--------------------------------------------------------------------------------

## Risks & Limits

| 리스크 | 영향 | 완화책 / 비상 계획 |
|---|---|---|
| **컨퍼런스 부스 측면광 보류** | 발표장 창가/측면등 환경에서 `\|ΔL_cheek\| > 0.25`가 연속 발생해 방문객 Stage 1이 대거 보류될 수 있음 | 발표장 휴대용 정면광/링라이트 지참, 부스 설치 직후 `ΔL_cheek` 사전 점검, 보류 상태에서도 Stage 2 곡선·원인 안내 UX 제공 |
| **6일 마감 및 투표 지연** | `2027-01-02 23:00 KST` 투표 마감 후 실작업 약 3일뿐. 투표 수 부족·저 `Fleiss' κ` 가능 | Day-1~2(`E1`/`E2`/`E4`/`E5`) 선행 완료. 투표 지연/품질 미달 시 Tier 1 Zero-Shot 결과로 단독 발표 |
| **소표본 검정력 (`n=80`) 및 팀원 편향** | `n=80` 95% CI 폭 약 `±11%p`로 `3~5%p` 차이 판별 불가. `b3/b4`와 `b1/b2` 모두 내부 팀원 투표 | Wilson 95% CI 및 McNemar p값 병기, `kface_test` 단독 우열 단정 금지 |
| **인구통계 편향 (30대 89.4%)** | K-Face 160명 중 30대 143명, 20대 13명, 40대 4명. 타 연령·인종 일반화 한계 | UI 및 발표 슬라이드에 적용 범위 고지, 외모 우열 단정 대신 "촬영 각도·조명 가이드" 문구 사용 |
| **투표팩(`384×384`) ↔ 벤치마크(`224×224`) 괴리** | JPEG q=88 압축 및 크롭 프레이밍 차이로 오프라인 수치와 투표팩 수치 불일치 가능 | `E7`/`E4`에서 `384×384 → 224×224` 다운스케일 조건 비교 실행 및 결과 병기 |
| **K-Face `41°` 각도 범위 외 입력** | Stage 2 후보 `{0°, ±13°, ±27°, ±41°}` 중 `41°`가 앱 범위(`±30°`)를 초과 | 스플라인 입력 시 `30°` 클램핑 + `41°` 제외 ablation 병행 |
| **`kface_test` `200명` vs `201명` 불일치** | `kface_experiment_summary.md` 표 헤더(`200`)와 본문(`201`) 차이 | `E4` 실행 전 누락 1명(검출 실패 등) 원인을 로그로 확인하고 수치를 단일화 |
| **`S_sym` + `L1`-only 인과 한계** | `b3/b4_train`은 정면광 `L1`만 포함하고 `S_sym`은 모델 편향만 제거함 | 조명 강건성 기여를 `P`/`verdict_light`와 `ΔL_cheek` 게이트로 명확히 귀속 |

--------------------------------------------------------------------------------

## Alternatives Considered

### Alternative A: Layer-12 MediaPipe 패치 풀링 Intrinsic XAI
*   **Pros**: 사전학습 `DINOv2-base` 순전파 1회만으로 패치 토큰을 얻을 수 있어 비용이 낮다.
*   **Cons**: register 토큰이 없는 `DINOv2-base`는 12개 전역 Self-Attention 층을 거치며 정보가 혼합되고 배경·경계 패치에 고노름 아티팩트 토큰이 생긴다. 기존 체크포인트(`F.normalize(cat([CLS, patch_mean]))`)는 비공간 `CLS`와 공통 L2 분모 때문에 가법 분해가 성립하지 않는다.
*   **Reason for Rejection**: 독립 설계 검토 7건 전원 기각. 모델 내부 인과 설명이 성립하지 않는다.

### Alternative B: 이중 백본(`DINOv2` + `OpenCLIP C`) + hard/soft gating 유지
*   **Pros**: `OpenCLIP C` 각도 점수를 재학습 없이 재사용한다.
*   **Cons**: 두 모델이 서로 다른 크롭·학습 목표·출력 척도를 써서 방향 모순과 `0°` 불연속이 생기며, 두 백본을 병행 로드·추론해 메모리 사용량과 추론 지연이 증가한다.
*   **Reason for Rejection**: 저자 기각(Option A 채택). 단, `OQ3`(`b3/b4_train` CV에서 `OpenCLIP C` 대비 `> 5%p` 열세) 발생 시 재검토한다.

### Alternative C: `2027-01-06` 이전 `MEBeauty` 데이터셋 신규 추가
*   **Pros**: 외부 미학 평점 표본 수를 늘릴 수 있다.
*   **Cons**: 저장소에 로더·접근 검증이 없고 정면 위주 인물 간 평점이라 각도 선호 학습 효율이 낮다.
*   **Reason for Rejection**: 저자 기각. 후속 연구로 이월한다.

### Alternative D: VLM 대리 라벨 및 MIL/CAM 약지도 부위 학습
*   **Pros**: 사람 라벨링 없이 쌍대/부위 신호를 만들 수 있다.
*   **Cons**: VLM 대리 라벨 기반 `v2` 모델은 London `pilot_50` 검증에서 `52.1%`에 머물렀다. 부위 정답 없는 MIL/CAM은 볼 밝기·배경 대비 지름길로 쏠린다.
*   **Reason for Rejection**: 저자 기각. K-Face 메타데이터 불변성과 BWS 순서 라벨만 사용한다.

### Alternative E: K-Face 160명 혼합 교차검증
*   **Pros**: 학습 인물 수가 80명에서 160명으로 늘어난다.
*   **Cons**: `P`가 `kface_train`(199명)에서 추출되므로 `b1_test+b2_test`(80명 ⊆ `kface_test`)를 섞으면 축 3 조명 평가 독립성이 깨진다.
*   **Reason for Rejection**: 평가 누수 방지 원칙 위반. 시연용 160명 재적합은 `eval_eligible: false` 별도 번들로 격리한다.

### Alternative G: 원시 얼굴 사진 포함 피드백 CSV 로깅
*   **Pros**: 추후 재학습 때 실제 웹캠 이미지를 바로 재사용할 수 있다.
*   **Cons**: 개인 얼굴 이미지 저장·동의 부담과 Windows Excel `PermissionError` 충돌이 생기며 발표 전 평가에도 쓸 수 없다.
*   **Reason for Rejection**: 사진 없는 스칼라 `feedback_v4.jsonl`(opt-in, 대체 기록 JSONL 포함)로 대체한다.

### Alternative H: `DINOv2-base-reg`(`with-registers`) 드롭인 교체
*   **Pros**: 배경 고노름 아티팩트 토큰이 줄어든다.
*   **Cons**: 기존 `SCUT` 체크포인트·`verdict_light` 가중치와 비호환이며 2027-01-06 전 전체 임베딩 재추출·재학습 비용이 발생한다.
*   **Reason for Rejection**: 일정상 후속 연구로 이월한다.

### Alternative I: 전처리 광도 정규화(Retinex / 저주파 조명 나눗셈 / 좌우 히스토그램 매칭)
*   **Pros**: 별도 학습 없이 강한 한쪽 빛 명도 차이를 완화할 수 있다.
*   **Cons**: 과보정 시 얼굴 음영·윤곽 기반 매력도 신호까지 훼손하며 기존 동결 `DINOv2` 입력 분포를 왜곡할 수 있다.
*   **Reason for Rejection**: 2027-01-06 전 신규 연구 범위 초과. `P`/`verdict_light` 및 정면 `ΔL_cheek` 게이트를 우선 적용한다.

### Alternative J: `[MASK]` 토큰 치환 vs 물리적 토큰 삭제 (미결 — `E2`에서 확정)
*   **Pros / Cons**: `[MASK]` 치환은 DINOv2 iBOT 사전학습과 정합되나 마스크 형상 정보 누수 가능성이 있다. 물리적 삭제는 누수 0이나 어텐션 길이·softmax 분포 변화(OOD)가 생긴다.
*   **Disposition**: 기각하지 않고 `E2`에서 두 방식을 동일 캐시로 비교해 승자를 `manifest.json["xai"]["token_mode"]`에 확정한다.

### Fallback / Contingency: Option B (`verdict_light` 재스윕 + 4슬롯 픽셀 occlusion)

*   `E2`에서 `Layer-0` 토큰 드롭아웃 학습의 정확도 하락이 `> 2%p`이면 드롭아웃 없는 `verdict_light` 재스윕 가중치 + `4슬롯` 픽셀 occlusion 전체 번들로 롤백한다.
*   충실도만 미달하고 정확도가 유지되면 `xai.method`만 `pixel_occlusion_4region`으로 교체한다.

--------------------------------------------------------------------------------

## Non-Functional Requirements

*   **Security & Privacy**: `127.0.0.1:0` 루프백, `Host`/`Origin`/`X-App`(`<meta name="app-token">`, 인라인 `<script>` 금지), `Cache-Control: no-store`, 업로드 `≤ 4 MB`. `local_captures/`, `*.zip`, `experiments/**/*.npz`, `feedback*.jsonl` 커밋 차단. `weights.npz` `allow_pickle=False` 및 `weights_sha256`·`dinov2_safetensors_sha256` 기동 검증. 세션 종료 시 메모리 프레임 즉시 파기.
*   **Performance & Latency**: 단일 `DINOv2-base` 백본 사용. 최대 48회 XAI 순전파는 캡처 완료 후 1회만 실행(Windows CPU 목표 `≤ 5s`, 초과 시 LOO 4회 폴백). 자유 회전 스윕은 12세션 예비 실측 기준 7·9구간 각각 평균 `8.7s`가 소요되며, macOS Apple Silicon MPS(`float32`)는 `E5-C`에서 `< 1e-4` 통과 시 활성화한다.
*   **Reliability & Rollback**: `session_lock` → `inference_lock` 단방향 직렬화, MediaPipe `model_asset_buffer` 로드 및 `.close()`. 장애 시 `weights/v4/` 번들을 이전 버전(또는 Option B 번들)으로 교체한 뒤 앱을 재기동해 복구한다.

## Additional Resources

*   설계 브리프: `docs/designs/selfie_preference_v4_rfc.md`
*   팀 공용 저장소: `https://github.com/khuda-data/10th-CV` (`docs/CONTRACTS.md`, `docs/EXPERIMENTS.md`, `experiments/README.md`)
*   현장 촬영 도구: `experiments/e5_capture_field/capture_tool.py` (`khuda-data/10th-CV`)

## Future Improvements

*   `MEBeauty` 등 외부 미학 데이터셋 통합 및 다연령·다인종 일반화 평가
*   `DINOv2-base-reg`(register 토큰 포함) 및 고해상도 입력 적용
*   `BlazeFace` + `FaceLandmarker` 이중 검출기를 `FaceLandmarker` 단일 검출기 기반 `1.35×` 크롭으로 통합
*   전처리 광도 정규화 비교 및 `feedback_v4.jsonl` 스칼라 만족도 기반 후속 캘리브레이션
*   `capture_tool.py`와 `src/capture.py` 코드 단일화

--------------------------------------------------------------------------------

## Detailed Implementation Plan

모든 경로는 `khuda-data/10th-CV` 저장소 루트 기준이며, 기존 연구 저장소 `khuda10th` 자산을 아래 표대로 이관·재사용한다.

### 기존 `khuda10th` 자산 재사용 · 이관 표

| 기존 경로 (`khuda10th` / `10th-CV`) | 대상 경로 (`10th-CV`) | 처리 방식 |
|---|---|---|
| `10th-CV/experiments/e5_capture_field/capture_tool.py` (`atan2`, `check_yaw_sign_anatomical`, `compute_cheek_lighting`) | `core/pose.py`, `core/crop.py` | 로직 이관·공통화 (`capture_tool.py`는 1/6 이후 병합) |
| `khuda10th/shared/features/face_crop.py` | `core/crop.py` | `crop_meta` 4-tuple 패딩 참고 이관 (암묵적 Haar 폴백 제외) |
| `khuda10th/shared/scoring.py:32` (`smooth_and_decide`) | `src/recommendation.py` | 관측 범위 클램핑·평탄 곡선 가드·최소 `\|yaw\|` 타이브레이크 이관 |
| `khuda10th/ml/eval/kface_robustness_and_invariance.py:55` (`ALPHAS_GRID`, `build_penalty_matrices`) | `experiments/e1_lighting_subspace/run_e1.py` | `np.logspace(-3,4,29)` 이미 반영됨 — Aurora 실행만 수행 |
| `khuda10th/scripts/eval_london_benchmark.py`, `evaluate_london_votes.py` | `experiments/e4_baseline_eval/`, `e6_kface_vote_qc/`, `e8_abstain_user_test/` | `wilson_ci`, `exact_mcnemar_p`, `fleiss_kappa`, London 로더 재사용 |
| `khuda10th/artifacts/kface_experiments/best_kface_inv` | `experiments/e4_baseline_eval/eval_baselines.py` | 외부 인자 경로(`--verdict-light-dir`)로 평가 |

### Phase 0: 계약 · 런처 · 의존성 · 추적 규칙

1. **`docs/CONTRACTS.md` (Modify)** — Section 1~4를 본 설계서 §5.1~5.3 스키마(`xai: {method, token_mode, occlusion_fill, algorithm}`, `side_xai`/`angle_xai` 분리, `sigma_side/angle/phi`, `sprite_sign_mult`, `eval_eligible`, `feedback_v4.jsonl`)와 일치시킨다.
2. **`SelfiePreference_v3.command`, `SelfiePreference_v3.cmd` (Modify) & `src/__init__.py` (Create)** — 기존 `src/v3_server.py` 직접 실행(`sys.path[0]=src/`)을 `python -B -X utf8 -m src.v3_server`로 전환해 `core.*` import 충돌을 제거한다.
3. **`.gitignore` (Modify)** — `/*` allowlist 정책에 맞춰 `!/src/__init__.py`, `!/tests/test_v4_contracts.py`, `!/weights/v4/`, `!/weights/v4/manifest.json`, `!/weights/v4/weights.npz`를 명시적으로 추가한다(`local_captures/`, `*.zip`, `experiments/**/*.npz`, `feedback*.jsonl` 차단 유지).
4. **`requirements.txt`, `requirements-macos.txt` (Modify)** — 실제 패키지명 `opencv-contrib-python` 기준으로 OS 간 버전 핀을 정렬한다(`mediapipe==0.10.21`, `numpy==1.26.4`, `opencv-contrib-python==4.10.0.84`, `torch==2.6.0` arm64 / `2.2.2` x86_64, `torchvision==0.21.0` arm64 / `0.17.2` x86_64, `transformers==4.49.0`, `huggingface-hub==0.29.3`, `pillow==11.2.1`, `open_clip_torch==2.32.0`, `timm==1.0.15`, `jax`/`jaxlib`는 macOS MediaPipe 의존 호환 유지). *(Windows Python 3.12 휠 설치 확인 후 핀 확정; `open_clip_torch`는 `OQ3` 통과 전까지 유지.)*
5. **`prepare_models.py` (Modify)** — `facebook/dinov2-base` HF 커밋 SHA(`revision`) 고정 및 `model.safetensors` SHA-256 출력/검증 추가. `face_landmarker.task` 기존 SHA-256 유지, `open_clip_model.safetensors` 다운로드는 `OQ3` 전까지 유지.

### Phase 1: `core/` 순수 모듈 구현 (단위 테스트 통과 체크포인트)

6. **`core/__init__.py` (Modify)** — 실제 8개 순수 모듈(`artifact`, `pose`, `crop`, `masks`, `geometry`, `model`, `xai`, `feedback`) docstring 및 export 목록과 일치시킨다.
7. **`core/artifact.py` (Create)** — `weights/v4/manifest.json`(`selfie_bundle_v1`) + `weights.npz`(`allow_pickle=False`, `float32`, §5.1 필수 키·shape) 및 `dinov2_safetensors_sha256` 검증 로더. 불일치·누락 시 즉시 예외 발생(fail-closed).
8. **`core/pose.py` (Create)** — `capture_tool.py`의 `atan2` 기반 `rotation_matrix_to_canonical_ypr(rot)`, `legacy_to_canonical_yaw`, `check_yaw_sign_anatomical`(인덱스 `1` vs `[33,133,263,362]`), `yaw_to_sprite_index(yaw_deg, sign_mult)`.
9. **`core/crop.py` (Create)** — `blazeface_135` `FaceCropper` (`(crop_rgb_224, crop_meta)` with 4-tuple `pad`, fail-closed `None`, `.close()`) 및 `compute_cheek_lighting(rgb, landmarks_px, threshold)` (`capture_tool.py` 동일 수식, 정면 `|yaw| ≤ 5°` 호출 계약).
10. **`core/masks.py` (Create, `E3-A`)** — §2.5 폴리곤 인덱스 기반 `224×224` → `(3, 16, 16)` + `skin_global` 마스크 계산, 크롭 후 `torch.flip` 반전(`mask(flip_x(landmarks))` 대비 `max_err < 1e-5`), `weight >= min_patch_weight(0.5)` 이산 귀속 및 0-패치 붕괴 검사.
11. **`core/geometry.py` (Create, `E3-B`)** — §2.6 8개 기하 비율, `frame_is_mirrored` 보정, `feature -> region` 귀속 매핑 반환.
12. **`core/model.py` (Create)** — 동결 `DINOv2-base` `patch_mean` `768D` 래퍼, Layer-0 물리적 토큰 삭제 / `[MASK]` 치환 경로(`CLS` 보존, `position_embeddings` 슬라이싱), `P`·`scut_w/b`·`angle_spline`·`head_w/b` 선형 헤드, `S_sym(x)`(비이미지 입력 반전 포함), 4슬롯 픽셀 occlusion(평균색/블러, LOO 4회) 경로.
13. **`core/xai.py` (Create)** — 정확 Shapley(`2³ = 8`, `v_diff(N)-v_diff(∅)=Σφ_r`, 최대 48회 및 LOO 폴백)와 §4.3 8행 우선순위 상태 머신(`side_xai`/`angle_xai` 독립 출력).
14. **`core/feedback.py` (Create)** — §5.3 스칼라 JSONL append-only 기록(모듈 전역 락, 5 MB 로테이션, Windows `PermissionError` 시 `feedback_v4_spill_<YYYYMMDD_HHMMSS>.jsonl` 기록, 이중 `OSError` 시 경고 후 드롭).

### Phase 2: Aurora GPU & CPU 실험 스크립트 (`experiments/README.md` 폴더 규약 일치)

*   Aurora Slurm 공통: `.sbatch`는 `--no-requeue`, 노드 로컬 디스크(`/local_datasets/pjw031003/work-$SLURM_JOB_ID`) 캐시, `EXIT` trap 내 `/ceph_data` I/O 금지, CPU 전용 작업은 `--ntasks=1 --cpus-per-task=1`.
15. **`experiments/e1_lighting_subspace/run_e1.py` (Create, Aurora GPU)** — `f_even(x)` 캐시 생성, 일반화 고유값 분해(`k ∈ {4,6,8}`, `k=12` 진단), `verdict_light` `ALPHAS_GRID` 재스윕.
16. **`experiments/e2_xai_gate/run_e2.py` (Create, Aurora GPU)** — 동일 캐시에서 물리적 토큰 삭제 vs `[MASK]` 치환 vs 4슬롯 픽셀 occlusion 비교(비드롭아웃 헤드 대비 정확도 하락 `≤ 2%p`, 충실도 `mean |Δs_top| > |Δs_bottom/random|`, 48회 추론 지연).
17. **`experiments/e4_baseline_eval/eval_baselines.py` (Create, Aurora GPU)** — **`float64` 레거시 전용 로더**로 `weights/{A,AQ,C}.npz`와 외부 `--verdict-light-dir`(`khuda10th/artifacts/kface_experiments/best_kface_inv`)를 `london_15raters`, `kface_test`(200 vs 201 확인 로그 출력), `b1/b2_test`에 평가. `384×384 → 224×224` 다운스케일 조건 비교 포함.
18. **`experiments/e5_capture_field/analyze_e5.py` (Create, 로컬 CPU)** — `local_captures/` `.zip` 집계(`7/9/15` 소요 시간, 정면 `|yaw| ≤ 5°` vs 측면광 `ΔL_cheek`, `front_1`↔`front_2` 재촬영 오차). `capture_tool.py`는 `OQ2` 확정 전 유지.
19. **`experiments/e6_kface_vote_qc/analyze_kface_votes.py` (Create, 로컬 CPU)** — `artifacts/kface_votes_export/` CSV/JSON에서 `Fleiss' κ`, 반분 일치율 상한(1,000회), 무성의/오클릭 `< 400ms` 클릭 수, 연령·성별 분포, `isdisjoint` 단언.
20. **`experiments/e7_two_tier_bench/train_and_eval.py` (Create, Aurora GPU/CPU)** — `E1` 캐시 위 Tier 1 vs Tier 2(5-fold CV, fold 내 `StandardScaler`, BWS 5쌍 + Stage 1 1:1 Bradley-Terry, `41°` 클램핑/제외 ablation) → `b1/b2_test` 단 1회 평가 해시 기록 → 후행 `σ_side/angle/phi` 산출 → `weights/v4/` 초기 번들 + `E8-A` 예측 CSV 출력. 시연 재적합은 별도 브랜치/플래그(`eval_eligible: false`).
21. **`experiments/e8_abstain_user_test/plot_risk_coverage.py` (Create, 로컬 CPU)** — `b3/b4_train` CV 예측 CSV에서 `σ` 배수(`0.5~2.0`, 스텝 `0.1`) Risk-Coverage 곡선, Wilson 95% CI, McNemar 쌍(Tier 1 vs Tier 2, Option A vs `verdict_light`) 산출 및 확정 `*_k`를 `manifest.json`에 패치·재해시.

### Phase 3: 데스크톱 앱 통합 (`khuda-data/10th-CV`)

22. **`src/capture.py` (Modify)** — `core/pose.py`·`core/crop.py` 사용(패키지 import 전환). `Burst` 순차 정지 방식 → `±30°` 7/9구간 자유 스윕(`0°` + 대칭 2쌍 이상) 교체. **품질 필터링 게이트**(각속도 상한 `45°/s`, Laplacian 선명도 하한 `12.0`, 눈 종횡비 `EAR` 하한 `0.13`) 통과 프레임 중 **`0°` 대비 표정 변화 최소 프레임**을 버킷별로 선별. 정면 `|yaw| ≤ 5°`에서 `compute_cheek_lighting` 실행(임계값 `manifest.json` 주입).
23. **`src/recommendation.py` (Modify)** — 하드코딩 임계값(`tolerance=.05`, `NEAR_GAP=0.05`) 제거, `khuda10th/shared/scoring.py` `smooth_and_decide` 불변식(관측 범위 클램핑, 양측 대칭 피크 검출, `recommended_bands` 복수 구간 배열) 이관.
24. **`src/v3_engine.py` (Modify)** — 이중 백본 및 `allowed(info['side'])` hard gating 제거, `core/{artifact,model,xai,masks,geometry}.py` 연결, §5.2 응답 JSON 생성, 세션 종료/예외 시 메모리 프레임 파기.
25. **`src/v3_server.py` (Modify)** — 기존 보안(`127.0.0.1:0`, `Host`/`Origin`/`X-App`, CSP) 유지 + 인라인 `<script>` 없는 `<meta name="app-token">` 주입 확인. `guard` 내 MediaPipe 호출을 `inference_lock`으로 분리(`session_lock` → `inference_lock` 순서). 엔드포인트 변경: `/start`, `/clear`, `/preview`, `/frame`, `/status` 유지, `/preferences` 제거, `/feedback`(신규 opt-in) 추가.
26. **`web_v3/index.html`, `web_v3/app.js`, `web_v3/style.css` (Modify)** — `index.html`(`17개 각도`·`±40°`·`오얼사 40°/왼얼사 40°` 텍스트 및 취향 슬라이더 제거, `<meta name="app-token">` 추가), `app.js`(`fmt` 부호 교정, `angles`를 `manifest.json` 동적 배열로 변경, `showAngle()`의 `indexOf`를 `clamp(round((sign_mult * yaw_deg + 40) / 5), 0, 16)`로 교체, `pointer` 부호 교정, `side_xai`/`angle_xai` 동적 렌더 및 `14px` 양자화 툴팁, 사용자 직접 선택 피드백 각도 입력), `style.css`(미리보기만 `scaleX(-1)` 유지).

### Phase 4: 테스트 및 검증 (`tests/` & 실기 체크포인트)

27. **`tests/test_recommendation.py` (Modify)** — 제거된 개인화 슬라이더 검증 테스트 7개를 v4 비개인화 계약(관측 범위 클램핑, 대칭 피크 `recommended_bands`, `Δ_side` 부호, 최소 `|yaw|` 타이브레이크) 테스트로 갱신.
28. **`tests/test_v4_contracts.py` (Create)** — 합성 텐서/mock 백본 기반 CPU CI 테스트: `core/pose.py`(부호·`angles.webp`), `core/crop.py`(4-tuple `pad` 투영·fail-closed·`ΔL_cheek`), `core/masks.py`(`mask(flip_x)` 대비 `max_err < 1e-5`·0-패치 붕괴), `core/geometry.py`(짝수/홀수 반전 규칙), `core/artifact.py`(`allow_pickle=False`·SHA-256 fail-closed), `core/model.py`(Layer-0 드롭된 패치 픽셀 변조 시 출력 불변 = 어텐션 누수 0, `S_sym(flip(x)) == S_sym(x)`), `core/xai.py`(Shapley 항등식 `v(N)-v(∅)==Σφ_r`, §4.3 8행 우선순위), `core/feedback.py`(Windows `PermissionError` spillover 모의), `src/v3_server.py`(보안 헤더·`X-App`·CSP·`4 MB` 상한·락 순서), `isdisjoint` 단언.

### Verification Plan

*   **Compilation / Syntax (macOS · Windows 호환)**:
    *   `python -c "import pathlib, py_compile; [py_compile.compile(str(p), doraise=True) for p in pathlib.Path('.').rglob('*.py') if '.venv' not in p.parts]"`
    *   `node --check web_v3/app.js` 및 HTML 인라인 `<script>`·`on*=` 핸들러 grep 0건
*   **Unit Tests**:
    *   `python -m unittest discover -s tests` (핵심 계약·불변식 전원 통과; 100% 분기 커버리지 강제 생략)
*   **Static Security & Ignore Checks**:
    *   `git check-ignore -v local_captures/a.zip experiments/e5_capture_field/a.npz feedback_v4.jsonl feedback_v4_spill_1.jsonl` (전원 차단) 및 `tests/test_v4_contracts.py`, `weights/v4/manifest.json` (미차단)
    *   시크릿·개인 경로 grep 스캔(`<home-prefix>`, `<win-users-prefix>`, `<cluster-user-path>`, API 키, 비밀번호) — `.git`·캐시 제외 0건
*   **E2E / Integration**:
    *   **Aurora GPU (`E1`, `E2`, `E4`, `E7`)**: Slurm `--no-requeue`, 로컬 디스크 캐시, `train_ids.isdisjoint(test_ids)` 및 `b1/b2_test` 단 1회 해시 로그 확인
    *   **실기 검증 (`E5-C`, `E8-B`)**: macOS Apple Silicon 전용 `MPS`↔CPU `float32` `< 1e-4` 1회 확인, macOS/Windows CUJ 1–4 수동 시연, 발표장 정면광/링라이트 `ΔL_cheek` 사전 리허설

--------------------------------------------------------------------------------

*Drafted with EGM*
