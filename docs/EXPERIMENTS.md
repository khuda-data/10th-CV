# E1–E8 실험 분담표 및 마일스톤

마감: **2027-01-06 (컨퍼런스 발표)** · 설계 근거: [RFC_v4.md](RFC_v4.md) · 공통 계약: [CONTRACTS.md](CONTRACTS.md)

## 브랜치 전략 & 컴퓨팅 분담

실제 장비 환경(본인만 Aurora RTX 3090 GPU 보유, 팀원 1·2는 CPU 노트북)에 맞춰 배치 GPU 추론이 필요한 `E4`를 본인으로 이관하고, 팀원은 CPU/웹캠만으로 완결 가능한 실험을 맡는다.

- `main`: 동작이 검증된 통합본만 유지 (직접 실험 커밋 지양, PR 병합)
- `exp/e1-e2-e4-ml` — **본인 (`ashcircle03`, Aurora RTX 3090 GPU)**: `E1`, `E2`, `E4`, `E7`
- `exp/e3-e6-stats` — **팀원 1 (로컬 CPU)**: `E3`(`E3-A`, `E3-B`), `E6`, `E8-A` (통계·그래프)
- `feat/capture-ui` — **팀원 2 (`jinhyuk1003`, 로컬 CPU/웹캠)**: `E5`(`E5-A`, `E5-B`, `E5-C`), `E8-B` (실기 앱 테스트)

---

## 1단계: K-Face 투표 완료 전 병렬 실험 (1/1 ~ 1/2)

| 실험 | 담당 | 검증할 질문 (실험 내용) | 데이터 · 환경 | Go/No-Go 판단 기준 |
|---|---|---|---|---|
| **E1. 조명 제거 부분공간 & `ALPHAS_GRID` 재스윕** | **본인**<br>*(Aurora GPU)* | ① 기존 `α=0.1` 클리핑 해제(`1e-3..1e4`) 재스윕<br>② `kface_train`(199명) 비라벨 데이터로 일반화 고유값 분해 조명 제거 각도 부분공간(`k ∈ {4,6,8,12}`) 추출 비교 | SCUT + K-Face 400명 + London | `verdict_light` 대비 `L16↔28`·`L19↔25` 뒤집힘률 감소, `lighting_snr` 상승, London `pilot_50` 유지(≥68%) |
| **E2. XAI 게이트: Layer-0 3부위 토큰 드롭핑 Shapley vs 4부위 픽셀 Occlusion** | **본인**<br>*(Aurora GPU)* | ① 부위 토큰 드롭아웃 학습 시 SCUT/London/K-Face 정확도 저하 측정<br>② **충실도(Faithfulness)**: 상위 기여 부위 마스킹 시 `\|Δs\|` 변화량 vs 하위/무작위 부위 비교<br>③ 24회 추론 시간 & 보류율 실측 | SCUT + K-Face `kface_test` + London | **1/2 오후 게이트**: 정확도 하락 ≤2%p & 상위>하위 충실도 통과 *(미달 시 즉시 4부위 픽셀 Occlusion 확정)* |
| **E3-A. 3부위 패치 마스크 커버리지 & 반전 동변성** | **팀원 1**<br>*(로컬 CPU)* | `eyes_brows` / `nose` / `jaw_lower` 랜드마크 폴리곤의 `16×16` 패치 면적 커버리지(`±30°` 가려짐률) 및 결정론적 좌우 반전 동변성 검증 | London + 팀원 `landmarks.npz` | `±30°`에서 0-패치 붕괴 0%, 좌우 반전 오차 `<1e-5` → **마스크 함수 본인에게 전달** |
| **E3-B. 기하 특징(`φ_geom`) 8~10개 단독/결합 검증** | **팀원 1**<br>*(로컬 CPU)* | `core/geometry.py` 계약에 맞춘 MediaPipe 기하 특징 8~10개의 단독 예측력 및 반전 동변성 검증 | London + 팀원 `landmarks.npz` | `max_err < 1e-5` → **`extract_geom_features` 본인에게 전달** |
| **E4. 기존 베이스라인(`A`, `A-Q`, `C`) 통일 기준 평가** | **본인**<br>*(Aurora GPU)* | `weights/{A,AQ,C}.npz`를 **London 15인 투표(1,662표)** + **K-Face `kface_test`(201명) 조명 일관성**에 일괄 배치 평가 *(팀원 GPU 부재로 이관)* | London 정답지 + K-Face 201 + `weights/*.npz` | 발표용 기존 베이스라인 비교표 확정 + `A-Q`(Qwen 801쌍)가 `A`보다 실제로 나은지 판별 |
| **E5-A. 각도 버킷 축소(15→9→7) & 재현성 실측** | **팀원 2**<br>*(로컬 CPU · 웹캠)* | [`capture_tool.py`](../experiments/e5_capture_field/capture_tool.py)로 1회 자유 회전(`±35°`, 15구간) 촬영 후 오프라인으로 `15` vs `9 (±30°)` vs `7 (±30°)`의 **소요 시간·재측정 각도 재현성** 비교 | 팀원 촬영 `.zip` (`front_1`/`front_2`) | 촬영 시간 단축, 재측정 각도 오차 `≤5°` |
| **E5-B. 현장 조명(`ΔL_cheek`) 임계값 실측** | **팀원 2**<br>*(로컬 CPU · 웹캠)* | 정면광(`front_1/2`) vs 측면광(`side_L/R`)에서 `ΔL_cheek` 분포 및 경고 임계값(`0.25`) 적절성 실측 | 팀원 촬영 `.zip` (카톡 취합) | 정면광 오경보 최소화 + 측면광 감지율 확인 |
| **E5-C. macOS MPS(`float32`) / Windows CPU 속도·오차** | **팀원 2**<br>*(로컬 웹캠 기기)* | 추론 런타임별(`float32`) latency와 MPS↔CPU 수치 오차 측정 | macOS / Windows 노트북 | MPS-CPU 최대 오차 `<1e-4`, 실사용 가능한 응답 시간 확인 |

> **팀원 얼굴 촬영 & 수집 워크플로 (`E5`)**: [experiments/e5_capture_field/README.md](../experiments/e5_capture_field/README.md) 안내에 따라 각자 로컬에서 촬영·셀프 라벨링 후 생성된 `.zip` 파일 1개만 카톡 팀방으로 공유합니다. (`local_captures/`, `.zip`, `*.npz`는 `.gitignore`로 GitHub 커밋 차단됨)

---

## 2단계: K-Face 160명 투표 1차 마감 직후 (1/3 ~ 1/5)

| 실험 | 담당 | 검증할 질문 (실험 내용) | 데이터 · 환경 | 산출물 |
|---|---|---|---|---|
| **E6. K-Face 160명 투표 QC & 인간 합의 상한선** | **팀원 1**<br>*(로컬 CPU)* | Stage 1(±27°) · Stage 2(0/13/27/41 BWS)의 **Fleiss' κ, 반분 일치율 상한, `<400ms` 클릭, 연령·성별 분포** 산출 | 집계 Export CSV/JSON | 인간 합의 천장 수치 + `train/test` 비중복 단언 |
| **E7. 2단 누수 차단 핵심 벤치마크 (Tier 1 vs Tier 2)** | **본인**<br>*(Aurora GPU)* | ① **Tier 1 (Zero-Shot)**: `A`, `A-Q`, `C`, `verdict_light`, `Option A Zero-Shot`을 `b1/b2_test`(80명)에 평가<br>② **Tier 2 (~20파라미터 보정)**: `b3/b4_train`(80명) 내부 5-fold 인물 CV 학습 → `b1/b2_test`(80명) 단 1회 최종 비교 | K-Face 고화질 투표팩 + 투표 결과 + `kface_test`(201명) | 3축 최종 성능 비교표 + 최종 아티팩트 번들(`manifest.json` + `weights.npz`) + 예측 CSV |
| **E8-A. 보류 임계값(`σ_light`) 곡선 & 발표 통계** | **팀원 1**<br>*(로컬 CPU)* | `E7` 예측 CSV 기반 `σ_light` 배수(`0.5~2.0`)별 **정확도 vs 보류율(Risk-Coverage) 곡선**, Wilson 95% CI, McNemar 검정 그래프 작성 | `E7` 예측 CSV | 보류 임계값 확정 + 발표용 통계·시각화 |
| **E8-B. 최종 앱 실사용자 검증** | **팀원 2**<br>*(로컬 웹캠)* | 최종 앱으로 10~15명 실측 테스트(재측정 일관성 · XAI 보류율 · 스칼라 JSONL 피드백) | 최종 앱 | 실사용 결과 요약 표 |

---

## 주요 핸드오프 & 마감 일정

1. **1/1(목) 저녁** — 팀원 1 → 본인: `E3-A/B`의 3부위 랜드마크 인덱스 + `extract_geom_features` 함수 전달
2. **1/1(목) 저녁~1/2(금)** — 팀원 전체 → 카톡 팀방: `capture_tool.py` 촬영 `.zip` (`front_1`, `front_2`, `side_L`/`side_R`) 공유
3. **1/2(금) 오후** — 본인 → 팀원 2: `E2` XAI 게이트 결론(Layer-0 Shapley vs 4부위 픽셀 Occlusion) 및 `E5` 버킷 수(7 vs 9) 확정
4. **1/2(금) 23:00** — K-Face 160명 투표 1차 마감 → `E6` / `E7` 착수
5. **1/3(토) 오후** — 본인 → 팀원 1: `E7` 최종 예측 점수 CSV 전달 → `E8-A` 통계 검정·그래프 작성
6. **1/5(월)** — 오프라인 모델 프리캐시 검증 + 발표장 조명 조건 시연 리허설 + 발표 자료 최종 합본
