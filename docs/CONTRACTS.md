# Shared Interface Contracts (`v4`)

모든 실험(`E1`~`E8`), 학습·평가 파이프라인, 데스크톱 웹캠 앱(`src/`, `web_v3/`)이 공유하는 4가지 인터페이스 계약이다. Day-2 XAI 게이트 결과가 Layer-0 Shapley에서 4부위 픽셀 Occlusion으로 바뀌더라도, 이 계약을 지키면 UI·서버 코드를 수정하지 않고 모델 번들만 교체할 수 있다.

---

## 1. Canonical Yaw Sign & `angles.webp` Projection Adapter

* **내부 표준 부호 (`yaw_sign_convention`)**: `"negative_left_face_exposed"`
  * `yaw_deg < 0`: 본인 기준 **왼쪽 뺨(왼얼)** 노출 (`K-Face`: `C6 -12.7°`, `C5 -27.2°`, `C4 -41.6°`)
  * `yaw_deg > 0`: 본인 기준 **오른쪽 뺨(오얼)** 노출 (`K-Face`: `C8 +12.5°`, `C9 +26.7°`, `C10 +40.9°`)
* **기존 `SelfiePreference` 주의**: 레거시 `src/recommendation.py`는 `yaw > 0 = 왼얼`로 반대 부호를 사용한다. 어댑터 경계 한 곳에서만 변환(`yaw_canonical = -yaw_legacy`)한다.
* **런타임 부호 자동 검증**: `|yaw_deg| >= 10°`인 모든 캡처 프레임에서 `sign(yaw_canonical)`이 `sign(nose_tip_x - eye_midpoint_x)`(웹캠 미러링 여부 반영)와 일치하는지 검사한다. 불일치 시 즉시 경고를 기록하고 판정을 중단한다.
* **`web_v3/angles.webp` 표시 어댑터 (UI 계층 전용)**:
  * 기존 스프라이트 시트(17프레임, `-40°..+40°`, `5°` 간격)는 UI 표시 계층에만 격리한다.
  * 연속 각도 변환 식: `sprite_idx = clamp(round((sign_mult * yaw_deg + 40) / 5), 0, 16)` (렌더링 방향 실측 후 `sign_mult` 확정 및 고정).

---

## 2. 3-Region Anatomical Mask & `phi_geom` Contract

* **정규 부위 ID (고정 순서)**: `["eyes_brows", "nose", "jaw_lower"]`
* **배경/유지 캔버스**: `skin_global` (3개 부위를 제외한 피부·헤어·윤곽 패치, Layer-0 토큰 드롭핑 시 항상 유지)
* **패치 마스크 생성 규칙**:
  * 입력 크기 `224×224`, 패치 크기 `14×14` → `16×16` 그리드.
  * 원본 `I`의 랜드마크 폴리곤에서 **연속 면적 중첩 비율(fractional area overlap)**로 `(3, 16, 16)` soft mask를 단 1회 계산한다.
  * `flip(I)`용 마스크는 Landmarker를 다시 호출하지 않고 `torch.flip(mask, dims=[-1])`으로 결정론적 반전한다(정확 좌우 반전 동변성 `max_err < 1e-5` 보장).
* **기하 특징 함수 시그니처 (`core/geometry.py` 구현 대상)**:

```python
def extract_geom_features(
    landmarks_px: np.ndarray,  # shape (468+, 2 or 3) in crop or image pixels
    yaw_deg: float,            # canonical yaw (negative = left_cheek exposed)
    frame_is_mirrored: bool = False,
) -> dict[str, float]:
    """Return 8-10 yaw-relevant MediaPipe geometric ratios (flip-consistent)."""
```

---

## 3. Versioned Artifact Bundle (`manifest.json` + `weights.npz`)

학습·오프라인 3축 평가·실시간 추론이 **동일한 번들 1개**만 읽도록 강제한다.

* `weights.npz`: `np.load(..., allow_pickle=False)` 필수, 모든 배열 `float32`, `manifest.json`의 `weights_sha256`와 검증.
* `manifest.json` 필수 필드:

```json
{
  "schema_version": "selfie_bundle_v1",
  "artifact_id": "v4_option_a_20270103",
  "created_at_utc": "2027-01-03T00:00:00Z",
  "git_sha": "<commit>",
  "weights_sha256": "<sha256>",
  "backbone": {
    "backbone_id": "facebook/dinov2-base",
    "revision": "<pinned_hf_commit>",
    "image_size": 224,
    "patch_size": 14,
    "grid_hw": [16, 16],
    "num_register_tokens": 0
  },
  "preprocess": {
    "crop_mode": "blazeface_135",
    "crop_margin": 1.35,
    "yaw_sign_convention": "negative_left_face_exposed",
    "flip_equivariance_mode": "sym_avg"
  },
  "regions": {
    "ids": ["eyes_brows", "nose", "jaw_lower"],
    "canvas_id": "skin_global",
    "landmark_schema_id": "mp468_v1",
    "min_patch_weight": 0.5
  },
  "calibration": {
    "sigma_light": 0.0,
    "side_abstain_k": 1.0,
    "angle_band_k": 1.0,
    "xai_abstain_k": 1.0,
    "lighting_warn_threshold": 0.25,
    "gaussian_sigma_deg": 5.0,
    "yaw_range_deg": [-30.0, 30.0]
  },
  "provenance": {
    "kface_test80": {},
    "london_15raters": {},
    "kface_light201": {}
  }
}
```

* 코드(`src/`, `core/`, `web_v3/`)에 임계값이나 `crop_margin`을 중복 하드코딩하지 않는다.
* MediaPipe 자산은 Windows 한글 경로 오류 방지를 위해 `model_asset_buffer=Path(...).read_bytes()`로 로드한다.

---

## 4. Inference / XAI Response JSON & Scalar-Only Feedback JSONL

### 추론 응답 스키마 (UI 계약)

```json
{
  "session_id": "uuid",
  "artifact_id": "v4_option_a_20270103",
  "better_side": "left",
  "stage1_abstained": false,
  "side_margin_norm": 1.42,
  "optimal_yaw_deg": -17.5,
  "recommended_band": [-22.5, -12.5],
  "yaw_curve": [
    { "yaw_deg": -30.0, "score": 0.12 },
    { "yaw_deg": -20.0, "score": 0.31 }
  ],
  "lighting_imbalance": 0.14,
  "lighting_warning": false,
  "xai": {
    "method": "layer0_shapley_3region",
    "abstained": false,
    "abstention_reason": null,
    "side_reasons": [
      { "region_id": "jaw_lower", "delta": 0.08, "active": true },
      { "region_id": "eyes_brows", "delta": 0.03, "active": false },
      { "region_id": "nose", "delta": 0.01, "active": false }
    ],
    "angle_reasons": [
      { "region_id": "jaw_lower", "delta": 0.11, "active": true },
      { "region_id": "nose", "delta": 0.07, "active": true },
      { "region_id": "eyes_brows", "delta": -0.02, "active": false }
    ],
    "canvas_residual_side": 0.02,
    "canvas_residual_angle": 0.04
  }
}
```

* `better_side`: `"left" | "right" | "symmetric" | "abstained"`
* `xai.method`: `"layer0_shapley_3region" | "pixel_occlusion_4region" | "disabled"`
* `xai.abstention_reason`: `null | "margin_below_noise" | "lighting_uneven" | "mask_underflow" | "landmark_missing" | "side_symmetric"`

### 후속 파인튜닝용 피드백 JSONL (원시 이미지 저장 금지)

파일 경로: 로컬 전용 `feedback_v4.jsonl` (`.gitignore` 차단, append-only 락 보호, Windows `PermissionError` 시 타임스탬프 스필오버 파일 기록).

```json
{
  "session_id": "uuid",
  "timestamp_utc": "2027-01-05T06:00:00Z",
  "artifact_id": "v4_option_a_20270103",
  "os_platform": "darwin-arm64",
  "device": "mps",
  "mediapipe_version": "0.10.21",
  "captured_buckets": 9,
  "lighting_imbalance": 0.14,
  "lighting_warning_fired": false,
  "better_side": "left",
  "stage1_abstained": false,
  "optimal_yaw_deg": -17.5,
  "xai_abstained": false,
  "user_satisfaction_1to5": 4,
  "user_selected_yaw_deg": -20.0
}
```
