# SelfiePreference v4: 왼얼/오얼 판정 · 최적 각도 · 설명 가능 AI 아키텍처 개편

* **Author:** ashcircle03
* **Date:** 2026-12-31

## Overview

이 문서는 `jinhyuk1003/SelfiePreference` 로컬 데스크톱 웹캠 앱(macOS · Windows 전용)을 개편해 아래 3가지 목표를 하나의 일관된 모델·파이프라인으로 묶는 설계 브리프다. 모바일(iOS/Android)과 실시간 취향 보정 기능은 범위에서 제외했고, 마감은 2027-01-06(약 6일 뒤)이다.

1. **왼얼사/오얼사 판정** — 좌우 조명 변화에 흔들리지 않는 대칭 각도 비교
2. **최적 각도 추천** — 개별 프레임 노이즈에 튀지 않는 연속 각도 곡선과 추천 대역 추정
3. **설명 가능 AI (XAI)** — 왜 해당 방향·각도가 가장 잘 나왔는지 부위별로 설명하고, 근거가 부족할 때 정직하게 보류(abstain)

최종 검증은 3축으로 묶는다: (a) K-Face 160명 고화질 블라인드 투표(`b1_test+b2_test` 80명 최종 검증, `b3_train+b4_train` 80명 학습/보정), (b) London Set 15인 블라인드 투표(1,662표), (c) K-Face 201명 옆빛 강건성 평가.

7개 독립 Goldfish 렌즈(Design Critic, Codebase Details, Zoom Out, Comprehension, Implementation Readiness, Structural, Inventive Catalyst) 병렬 검토 결과, 초기 가설에는 그대로 구현하면 수학적 모순·과적합·데모 실패로 이어지는 5개 결함이 확인되었다.

---

## Analysis

### 1. 치명적 결함 1 — Layer-12 패치 풀링 Intrinsic XAI의 수학적·인과적 붕괴 (7/7 공통 지적)

초기 가설은 고정 `DINOv2-base`의 `16×16` 마지막 층(Layer 12) 패치 토큰을 MediaPipe 468 랜드마크 마스크로 풀링해 가법 분해(`Σ 부위 점수 = 총점`)하는 구조였다. 7개 렌즈 모두가 이 방식이 성립하지 않는다고 판정했다.

* **전역 Attention 토큰 혼합 및 아티팩트 토큰**: `DINOv2-base`(register 토큰 없음)는 12개 전역 Self-Attention 층을 거치며 모든 패치 토큰에 얼굴 전체 기하·조명·자세 정보를 섞고, 배경/경계 패치에 고노름(high-norm) 전역 요약 아티팩트 토큰을 모은다(Darcet et al., ICLR 2024). Layer 12 "코" 위치 토큰을 합산해도 코만 본 인과적 설명이 아니다.
* **기존 체크포인트와의 대수적 비가법성**: `khuda10th: shared/model/siamese_ranker.py`의 `DINOv2Backbone`은 `F.normalize(cat([CLS, patch_mean]), dim=-1)`(1,536차원)을 반환한다. 절반(768차원 `CLS`)은 공간 좌표가 없고, `F.normalize`는 모든 부위에 공통 비선형 분모를 걸어 정확한 합 분해를 깬다.
* **해상도·가려짐·반전 동변성 문제**: `khuda10th: shared/features/face_crop.py`의 `blazeface_135`(`224×224`, 14px 패치)에서는 약 45%의 토큰이 배경/검정 패딩이고 눈은 1.5~2.0 × 0.7~1.0 패치에 불과하다. `±35°` 회전 시 반대쪽 얼굴 랜드마크는 MediaPipe가 가려진 좌표를 추정(hallucination)하며, 원본과 `flip(I)`에 Landmarker를 각각 호출하면 미세 지터로 정확 좌우 반전 동변성(`flip_equiv_diff_deg = 0.0`)이 깨진다. 또한 `FaceCropper.crop()`은 크롭 변환 행렬(`x1, y1, side, pad`)을 버려 원본 랜드마크를 크롭 좌표계로 옮길 수 없다.
* **정확도·데모 위험**: London `pilot_50` 개선폭(`68.8% → 70.8%`)은 1명 차이(`McNemar p=1.0`)다. 공간 제약을 억지로 걸어 정확도가 2~5%p 떨어지면 기존 `v3` 대비 퇴보가 된다. 반대로 근거 부족 보류율이 70%를 넘으면 시연 부스에서 기능이 죽어 보이고, 임계값을 내리면 근거 없는 부위 설명을 출력하게 된다.

### 2. 치명적 결함 2 — 이중 헤드 + 휴리스틱 Soft Gating의 척도 불일치·조명 과신·80명 과적합 (6/7 공통 지적)

* **척도 불일치 및 판정-각도 모순**: Stage 1(SCUT+K-Face 조명 불변 헤드)과 Stage 2(SCUT+MEBeauty+80명 BWS 헤드)는 서로 다른 학습 목표를 써 출력 척도가 다르다. 덧셈형 Soft Gating은 `0°`에서 불연속 계단을 만들고, 곱셈형은 음수 점수에서 순서를 뒤집는다. 완화하면 "왼얼사인데 추천은 오른쪽 20°" 같은 모순이 나오고, 강하게 막으면 결국 Hard Cut이 된다.
* **조명 잡음이 실제 신호보다 큼**: `khuda10th: artifacts/kface_experiments/kface_experiment_report.json` 실측상 `verdict_light_g0.3`도 `pm27`에서 `between_subj_sd = 0.0732` vs `within_subj_light_sd = 0.1230` (`lighting_snr = 0.5954`)이다. 반대 옆빛 뒤집힘률은 여전히 `L19↔L25 62.2%`, `L16↔L28 54.2%`로 동전 던지기보다 나쁘고, 전체 9개 조명 평균 뒤집힘률(`mean_flip_vs_L1`)은 `0.4008 → 0.4074`로 소폭 악화되었다. 강한 한쪽 빛에서는 오히려 `|Δs|`가 커져 **거짓 고신뢰**가 발생한다.
* **80명 과적합 및 MEBeauty 일정 위험**: `b3_train + b4_train`은 80명 × 4장(320장, 한쪽 측면만, 정면광 `L1`만)이다. 이 규모로 1,536차원(또는 768차원) Stage 2 헤드를 맞추면 과적합된다. `MEBeauty`는 현재 저장소에 로더·접근 검증이 없고 대부분 정면 위주의 인물 간 평점이라 6일 일정에 도입할 대비 효과가 낮다.
* **미완료 보정 점검**: `khuda10th: artifacts/kface_experiments/kface_experiment_summary.md` 기준 기존 33개 Ridge 실험이 모두 `ALPHAS_GRID` 하한(`0.1`)에 걸려 잘렸다(로컬 코드는 `1e-3..1e4`로 수정했으나 Aurora 재스윕 미실행).

### 3. 치명적 결함 3 — XAI 대조 기준(Contrast) 및 `비슷함(Tie)` 상태 머신 미정의

* **대조 기준 불명확**: "왜 가장 잘 나왔는가"가 (i) `s_1(best_side) - s_1(other_side)`(왜 왼얼이 오른얼보다 나은가), (ii) `s_2(θ*) - s_2(0°)`(왜 20°가 정면보다 나은가), (iii) 절대 단일 프레임 점수 `s_2(θ*)` 중 무엇인지 정의되지 않았다.
* **`비슷함(Tie)` 및 다봉 분포 처리 누락**: `side == 비슷함`이면 좌우 대조 마진이 0에 가까워 좌우 XAI는 반드시 보류해야 하며, Stage 2가 양쪽 대칭 피크(`-20°`와 `+20°`)를 낼 때 단일 `θ*`와 추천 대역을 어떻게 출력할지, `θ* ≈ 0°`일 때 무엇을 설명할지 상태표가 없다.
* **기하적 함정**: `flip(x(+θ))`는 같은 쪽 뺨의 거울상일 뿐 반대쪽 뺨이 아니다. 정확한 동일 시선 해부학적 좌우 대조는 `x(+θ)` vs `flip(x(-θ))`이다.

### 4. 치명적 결함 4 — 6일 일정 대비 데스크톱·촬영·운영 리스크

* **Yaw 부호 및 각도 범위 충돌**:
  * `khuda10th`는 `yaw < 0 = 왼얼`, `SelfiePreference`는 `yaw > 0 = 왼얼`이다. 웹캠 프리뷰 CSS 좌우반전까지 겹치면 이중 반전 버그가 조용히 발생한다.
  * `SelfiePreference`의 `angles.webp`는 `[-40°, +40°]` 17장(5° 간격), `khuda10th: configs/canonical_v1.json`은 `[-30°, +30°]`(허용 `±32.5°`, 13버킷), 초기 가설은 `±35°`(9~11버킷)로 세 좌표계가 충돌한다.
* **촬영·조명 UX 위험**:
  * 자유 스윕에서 임의 버킷 건너뛰기를 허용하면 대칭 쌍이 비어 Stage 1이 동작하지 않는다. 모션 블러·미세 미소도 그대로 유입된다.
  * 옆빛 뒤집힘이 54~62%인 상태에서 조명 하드 차단을 단순 경고 배지로만 풀면 발표장 창가/측면 조명에서 오판이 잦아진다.
* **크로스플랫폼·동시성·아티팩트 드리프트**:
  * Windows `mediapipe==1.5.0` 표기 vs macOS `0.10.21` 불일치(공식 PyPI 버전 통일 및 `mp.tasks.vision` 고정 필요).
  * Windows 한글 경로에서 `model_asset_path` C++ 로더 크래시 위험 → `model_asset_buffer=Path(...).read_bytes()` 필수.
  * `MediaPipeTasksFaceDetector`에 `.close()` 누락, `FaceCropper`의 무언 Haar 폴백 위험(반드시 fail-closed).
  * MediaPipe C++ 그래프와 Apple Silicon `torch.mps`는 다중 스레드 동시 호출에 취약하므로 `session_lock`(상태)과 `inference_lock`(단일 추론 큐)을 분리하고 MPS `float32` 수치 일치(`max_diff < 1e-4`)를 검증해야 한다.
  * Windows에서 Excel로 CSV를 열어둔 상태의 `PermissionError`와 원시 얼굴 이미지 저장에 따른 개인정보·동의 부담.
  * 현재 `SelfiePreference` 저장소 코드는 이 워크스페이스에 없으며, `artifacts/kface_votes_export/`도 아직 비어 있다. 학습/평가/서빙 간 드리프트를 막으려면 단일 버전드 번들(`manifest.json` + `weights.npz` `allow_pickle=False` + SHA-256)이 필요하다.

### 5. 치명적 결함 5 — 3축 평가 누수 방지 · 인구통계 한계 · XAI 충실도 검증 부재

* **분할 무결성**: K-Face `b1_test+b2_test`(80명)는 `kface_test`(201명)의 부분집합이고 `b3_train+b4_train`(80명)은 `kface_train`(199명)의 부분집합이다. 모든 학습·보정 스크립트에 `train_ids.isdisjoint(test_ids)` 단언이 필수이며, `kface_test`나 London으로 임계값을 튜닝하면 평가가 오염된다.
* **동일 팀원 평가자 편향 및 표본 크기**: `b3/b4` 학습과 `b1/b2` 검증을 같은 내부 팀원 투표로 수행하면 팀원 취향 과적합 위험이 있다. K-Face 160명 중 30대가 89.4%(143명, 20대 13명, 40대 4명)이고, `n=80`의 이항 정확도 95% 신뢰구간 폭은 약 ±11%p다. 또한 투표팩은 `384×384` JPEG(q=88)인 반면 기존 오프라인 벤치마크는 중화질 기반 `224×224`라 전처리 일치 점검이 필요하다.
* **XAI 검증 공백**: 보류율(abstention rate)만 측정하면 엉터리 부위 설명을 걸러내지 못한다. 상위 기여 부위 마스킹 시 실제 점수 변화량이 하위/무작위 부위보다 큰지 확인하는 **충실도(faithfulness) 지표**와 평가자 간 일치도(Fleiss' κ / 반분 상한), Wilson 95% CI를 병기해야 한다.

### 6. 모순 해소 및 Ideal Final Result (Inventive Catalyst)

7개 렌즈가 찾아낸 핵심 모순을 더 단순하고 검증 가능한 수학 구조로 해소하는 통합안(Option A)은 다음과 같다.

| 핵심 모순 | 기존 가설의 타협(결함) | 해소 변환 (Inventive Transform) |
|---|---|---|
| **A. ViT 토큰 누수 vs 전체 맥락·연산량** | Layer-12 패치 풀링(전역 혼합 누수, CLS/L2 비가법) | **Layer-0 패치 토큰 드롭핑 + 정확 3부위 대조 Shapley (`2³ = 8`)**: DINOv2는 iBOT 패치 마스킹 사전학습 특성상 2D 위치 임베딩을 유지한 채 희소 토큰을 직접 처리할 수 있다. 피부/윤곽 캔버스 `C`는 유지하고 `{눈·눈썹, 코, 하관·턱선}` 토큰만 Layer 0 입력 전에 물리적으로 제거해 실제 판정 헤드 `S`로 8개 부분집합을 평가하면 **어텐션 누수 0비트 + 전체 비율 유지 + 정확 가법 분해**(`ΔS = v(∅) + Σ φ_r`)가 성립한다. *(단, 헤드 학습 시 동일 부위 토큰 드롭아웃 적용 필수, 14px 패치 경계 양자화 한계 명시, 키프레임 2~3장 × 8 = 24회 짧은 시퀀스 추론을 캡처 후 1회 실행.)* |
| **B. 이중 헤드 + Soft Gating 모순** | 서로 다른 척도의 Stage 1/2를 휴리스틱으로 연결 | **단일 좌우반전 대칭 잠재함수 `S_sym(x) = 0.5*(S(x)+S(flip(x)))`**: 스윕 점수에서 홀수 성분 `Δ_side(|θ|) = S_sym(x(+θ)) - S_sym(x(-θ))`이 Stage 1(대칭 얼굴은 대수적으로 정확히 0 → Soft Gating 불필요), `θ* = argmax S_sym(x(θ))`이 Stage 2가 되어 두 단계가 충돌할 수 없다. 같은 Shapley 연산자를 (i) `x(θ*)` vs `flip(x(-θ*))`(좌우 이유), (ii) `x(θ*)` vs `x(0°)`(각도 이유)에 동일 적용한다. |
| **C. 80명 과적합 vs SCUT/MEBeauty 교란** | 1,536차원 헤드에 SCUT+MEBeauty+80명 BWS 혼합 | **비지도 K-Face 조명 제거 각도 부분공간(`k ≤ 8`) + ~20파라미터 캘리브레이션**: `kface_train` 전체 비라벨 데이터로 일반화 고유값 분해(`max wᵀΣ_yaw w / wᵀ(Σ_light + λI)w`)를 계산해 768D → `k ≤ 8`D 부분공간을 뽑고, 동결 SCUT 1D 개인 내 중심화 prior(1파라미터) + 각도 스플라인(3) + MediaPipe 기하 특징(8~10)을 합쳐 **총 ~20파라미터**만 80명 BWS+좌우 쌍에 Bradley-Terry 손실로 맞춘다. |
| **D. 자유 스윕 잡음 & 임의 보류 임계값** | 수동 경고 배지 + 근거 없는 노이즈 컷오프 | **품질 게이트 버킷 선택 + `kface_train` 조명 섭동 표준편차 `σ_light` 통합 보류**: 각속도·선명도·`0°` 대비 표정 변화 최소 프레임을 버킷별로 선택하고, 뺨 밝기 비대칭 `ΔL_cheek` 초과 시 Stage 1을 능동 보류한다. `kface_train`에서 잰 `σ_light`(test셋 미사용) 하나로 Stage 1 보류, Stage 2 추천 대역(`θ*` 주변 평탄 구간), XAI 부위 보류를 동시에 교정한다. |

*(단, 6일 마감 안전장치로 `Option A`의 Layer-0 토큰 드롭아웃 학습과 `Option B`의 실용 최소 변경안 간 Day-1/Day-2 게이트가 필요하다.)*

---

## Goals vs. Non-Goals

* **In-Scope Goals:**
  * **Option A 통합 단일 백본 아키텍처**: 고정 `DINOv2-base` 1종 + 좌우반전 대칭 잠재함수 `S_sym(x) = 0.5*(S(x)+S(flip(x)))` (이중 백본 `OpenCLIP` 및 휴리스틱 Soft Gating 제거)
  * **비지도 조명 제거 + 저자유도 캘리브레이션**: `kface_train`(199명) 비라벨 메타데이터(`subject_id`, `cam_id`, `light_id`)로 조명 제거 각도 부분공간(`k ≤ 8`) 추출 + 동결 SCUT 1D 개인 내 중심화 prior(1파라미터) + 3파라미터 각도 스플라인 + MediaPipe 기하 특징(8~10개)으로 총 ~20파라미터 통합 헤드 구성
  * **어텐션 누수 없는 인과적 XAI**: Layer-0 패치 토큰 드롭핑 + 정확 3부위 대조 Shapley(`2³ = 8`, `{눈·눈썹, 코, 하관·턱선}`, 피부/윤곽 캔버스 `C` 유지)로 (i) `x(θ*)` vs `flip(x(-θ*))`(좌우 이유) 및 (ii) `x(θ*)` vs `x(0°)`(각도 이유)를 동일 연산자로 분해. `kface_train` 조명 섭동 표준편차 `σ_light`로 Stage 1 보류 · Stage 2 추천 대역 · XAI 부위 보류를 통합 교정하고, Day-2 충실도·정확도 패리티 게이트 미달 시 재학습 없는 4부위 픽셀 occlusion으로 대체
  * **자유 스윕 촬영 & 조명 조정 정책**: `±30°` 7~9버킷(최소 `0°` + 대칭 2쌍 이상 필수, 각속도·선명도·`0°` 대비 표정 변화 최소 프레임 선택, 실측 후 구간 세분화 여부 재판단). `ΔL_cheek` 초과 시 **조명 조정 요청** 안내를 표시하고, 불균형이 유지되면 Stage 1 좌우 판정을 능동 보류해 오판을 방지
  * **K-Face 160명 2단 누수 차단 프로토콜**: Tier 1(Zero-Shot 베이스라인: K-Face 선호 라벨 0장, `b1/b2_test` 80명 평가 + 160명 참고치) vs Tier 2(저자유도 보정: `b3/b4_train` 80명 내부 5-fold 인물 교차검증 → `b1/b2_test` 80명 단 1회 최종 비교). 발표용 보고 수치를 고정한 뒤에 한해, 시연 앱 전용으로만 160명 동일 하이퍼파라미터 재적합을 허용(평가표에는 미기재)
  * **엔지니어링 안정성**: macOS · Windows 데스크톱 로컬 웹캠, 단일 버전드 아티팩트 번들(`manifest.json` + `weights.npz` `allow_pickle=False` + SHA-256), `negative_left_face_exposed` 부호 통일 및 런타임 코/눈 좌표 검증, `angles.webp`(17장 5° 간격) 어댑터 격리, `session_lock` + `inference_lock` 분리, `train/test` 비중복 단언 · 평가자 일치도(Fleiss' κ / 반분 상한) · Wilson 95% CI 포함 3축 평가 리포트
* **Out-of-Scope Non-Goals:**
  * 모바일(iOS/Android) 앱 및 브라우저 온디바이스 WASM/WebGPU 추론
  * 실시간 사용자 취향 보정 슬라이더(모델 자체 성능 평가 우선)
  * `MEBeauty` 데이터셋 신규 수집·정제·통합(후속 연구로 이월)
  * VLM 대리 라벨 약지도 학습 및 부위 정답 없는 MIL/CAM 약지도 부위 학습
  * VLM/LLM 기반 사후 텍스트 설명 생성
  * 피드백 수집 시 원시 얼굴 JPEG 저장(후속 연구 대비가 필요할 경우 사진 없는 스칼라 JSONL만 허용, Windows 파일 락 안전)

---

## Alternatives Weighed

* **Layer-12 MediaPipe 패치 풀링 Intrinsic XAI** — *Rejected by 7/7 Goldfish lenses*: `DINOv2-base` 12층 전역 어텐션 혼합 및 비-레지스터 아티팩트 토큰으로 인해 인과적 부위 설명이 아니며, `CLS` 토큰(768D)과 `F.normalize` 때문에 기존 체크포인트에서 정확한 가법 분해가 불가능하고, `±35°` 랜드마크 추정·반전 동변성 붕괴가 발생한다.
* **이중 백본(`DINOv2` + `OpenCLIP C`) + 휴리스틱 Soft Gating 유지** — *Rejected by author (Option A 채택)*: 서로 다른 크롭·척도로 인해 Stage 1/2 모순, 2배 용량/지연, `0°` 불연속이 생긴다. (단, K-Face `b3/b4` 교차검증에서 `DINOv2` 각도 점수가 `OpenCLIP C`에 크게 뒤처질 경우 재검토.)
* **6일 내 `MEBeauty` 데이터셋 신규 추가** — *Rejected by author*: 후속 연구로 이월. 현재 저장소에 로더·접근 검증이 없고 정면 위주 인물 간 평점이라 6일 일정 대비 각도 선호 학습 효율이 낮다.
* **VLM 대리 라벨 약지도 학습 및 MIL/CAM 약지도 부위 학습** — *Rejected by author*: VLM 대리 라벨은 `v2` London 검증에서 `52.1%`로 실패했고, 부위 라벨 없는 MIL/CAM은 볼 밝기·배경 대비 지름길로 쏠린다. K-Face 메타데이터 불변성 제약과 BWS 순서 라벨(구조적 약지도)만 유지한다.
* **K-Face 160명 혼합 교차검증** — *Rejected*: 비지도 조명 부분공간 `P`가 `kface_train`(199명)에서 추출되므로 `b1/b2_test`(80명 ⊆ `kface_test`)를 학습에 섞으면 축 3 조명 평가 독립성이 깨진다.
* **Option B (기존 `verdict_light` 재스윕 고정 + 4부위 픽셀 occlusion)** — *Retained as Day-2 safety fallback*: Option A의 Layer-0 토큰 드롭아웃 학습이 정확도 패리티나 충실도 게이트를 통과하지 못할 때 즉시 전환할 안전망으로 유지한다.
* **원시 얼굴 사진 포함 피드백 CSV 로깅** — *Rejected*: 개인정보/동의 부담 및 Windows Excel 파일 락 충돌, 1월 6일 전 평가 활용 불가. 후속 파인튜닝 대비는 사진 없는 스칼라 JSONL 로그로 제한한다.

---

## Key Decisions & Staging for Next Steps

`/egm-draft`로 넘길 확정 결정 사항은 아래와 같다.

1. **아키텍처 트랙 (확정: Option A)**: 단일 `DINOv2-base` + `S_sym` 통합 함수 + K-Face 비지도 조명 제거 각도 부분공간(`k ≤ 8`) + ~20파라미터 저자유도 캘리브레이션 + Layer-0 3부위 토큰 드롭핑 Shapley XAI. *(Day-2 충실도·정확도 패리티 게이트 실패 시 4부위 픽셀 occlusion 또는 Option B로 전환.)*
2. **촬영 범위 및 조명 정책 (확정)**: 각도 버킷을 줄여(`±30°` 7~9버킷, 최소 `0°` + 대칭 2쌍 이상) 실측 후 세분화 여부를 판단한다. `ΔL_cheek` 초과 시 **조명 조정 요청**을 표시하고, 미해결 시 Stage 1 좌우 판정을 능동 보류한다.
3. **K-Face 160명 데이터 프로토콜 (확정: 2단 누수 차단)**:
   * **Tier 1 (Zero-Shot)**: SCUT + 비지도 K-Face 조명 제거 모델(선호 라벨 0장)을 `b1/b2_test`(80명)에 평가(160명 참고 병기).
   * **Tier 2 (저자유도 보정)**: `b3/b4_train`(80명) 내부 5-fold 인물 CV로 ~20파라미터를 맞추고, `b1/b2_test`(80명)에서 Tier 1과 단 1회 비교.
   * **시연 전용 재적합**: 보고서 수치 확정 후 라이브 데모에서만 동일 하이퍼파라미터로 160명 재적합 허용(평가표 미기재).
4. **약지도 및 범위 컷라인 (확정)**: VLM 대리 라벨·MIL/CAM 배제(K-Face 메타데이터 불변성 + BWS 순서만 사용), `MEBeauty` 후속 연구 이월, 피드백 로깅은 사진 없는 스칼라 JSONL(세션 진단 필드 포함)로 제한.
5. **설계 문서에서 구체화할 계약 (`/egm-draft` 대상)**: `manifest.json` + `weights.npz` 단일 아티팩트 번들 스키마, MediaPipe 버전 통일(`mp.tasks.vision` + `model_asset_buffer`), `yaw_sign_convention` 어댑터 및 `angles.webp` 투영, `session_lock`/`inference_lock` 분리, Layer-0 토큰 드롭아웃 학습과 `σ_light` 통합 보류 임계값 산식, Day-2 게이트 합격 기준.
