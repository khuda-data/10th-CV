# Shared Interface Contracts (`v4`)

모든 실험(`E1`–`E8`), 학습·평가 파이프라인, 데스크톱 웹캠 앱(`core/`, `src/`, `web_v3/`)이 공유하는 4가지 계약이다. 전체 설계 배경과 수식은 [DESIGN_v4.md](DESIGN_v4.md)를 기준으로 한다.

---

## 1. Canonical Yaw Sign & `angles.webp` Projection Adapter

* **내부 표준 부호 (`yaw_sign_convention`)**: `"negative_left_face_exposed"`
  * `yaw_deg < 0`: 본인 기준 **왼쪽 뺨(왼얼)** 노출 (`K-Face`: `C6 -12.7°`, `C5 -27.2°`, `C4 -41.6°`)
  * `yaw_deg > 0`: 본인 기준 **오른쪽 뺨(오얼)** 노출 (`K-Face`: `C8 +12.5°`, `C9 +26.7°`, `C10 +40.9°`)
* **레거시 어댑터 (`core/pose.py`)**: 기존 `src/recommendation.py`의 반대 부호는 경계 한 곳에서만 `legacy_to_canonical_yaw(yaw_legacy) = -yaw_legacy`로 변환한다.
* **런타임 부호 자동 검증**: 미반전 전면 카메라 영상에서 `|yaw_deg| >= 10°`일 때 `(yaw_deg < 0) == ((nose_x - eye_mid_x) < 0)`을 검사한다(코끝 idx `1`, 눈 중앙 `[33, 133]` · `[263, 362]` 평균 중점). 불일치 시 `yaw_sign_mismatch`로 판정을 중단한다.
* **`web_v3/angles.webp` 표시 어댑터 (UI 계층 전용)**:
  * 기존 스프라이트 시트(17프레임, `-40°..+40°`, `5°` 간격)는 브라우저 UI에서만 계산한다.
  * 연속 각도 변환 식: `sprite_idx = clamp(round((sign_mult * yaw_deg + 40) / 5), 0, 16)` (`sign_mult ∈ {-1, +1}`은 `manifest.json["preprocess"]["sprite_sign_mult"]`에 저장).

---

## 2. 3-Region Anatomical Mask, `ΔL_cheek`, & `phi_geom` Contract

* **정규 부위 ID (고정 순서)**: `["eyes_brows", "nose", "jaw_lower"]`
* **유지 캔버스**: `skin_global` (3개 부위를 제외한 얼굴 내부·헤어·윤곽, 주력안과 대체안 공통 `4슬롯` 계약)
* **패치 마스크 생성 규칙 (`core/masks.py`)**:
  * 이미 크롭된 `224×224` 영상 좌표계, 패치 `14×14px` → `16×16` 패치 그리드.
  * 원본 `I`의 랜드마크 폴리곤 래스터화 후 `14×14` 평균 풀링으로 `(3, 16, 16)` soft mask를 단 1회 계산한다.
  * `flip(I)`용 마스크는 Landmarker를 재호출하지 않고 `flip_region_masks(soft)`(`soft[..., ::-1]`, PyTorch `torch.flip(..., dims=[-1])` 동일)로 반전한다(반전 랜드마크 재계산 마스크 대비 `max_err < 1e-5`).
  * Layer-0 이산 토큰 제거는 `weight >= min_patch_weight (0.5)`인 패치에 적용하며, 경계 중복 패치는 최대 가중치 부위 1곳에만 귀속한다.
* **뺨 밝기 비대칭 (`core/crop.py`, `compute_cheek_lighting`)**:
  * 그레이스케일 `Y` (`cv2.cvtColor(rgb, RGB2GRAY)` `float32`), 본인 오른쪽 뺨 `[50, 101, 118, 119, 123, 205]` vs 본인 왼쪽 뺨 `[280, 330, 347, 348, 352, 425]`, 중심 반경 `max(6, int(0.06 * face_w))` 평균.
  * `delta_l_cheek = (L_left - L_right) / max(1.0, 0.5 * (L_left + L_right))` (정면 `|yaw_deg| <= 5°` 프레임 기준 판정).
* **기하 특징 함수 (`core/geometry.py`)**:

```python
def extract_geom_features(
    landmarks_px: np.ndarray,  # shape (468+, 2 or 3)
    yaw_deg: float,            # canonical yaw (negative = left_cheek exposed)
    frame_is_mirrored: bool = False,
) -> dict[str, float]:
    """Return 8 flip-consistent MediaPipe geometric ratios mapped to REGION_IDS."""
```

특징 8개(고정 순서): `ear_mean`(+), `ear_diff`(-), `eye_width_ratio_diff`(-), `brow_eye_height_asym`(-), `nose_offset_norm`(-), `nose_width_to_eye`(+), `jaw_taper_ratio`(+), `mouth_corner_asym`(-).

---

## 3. Versioned Artifact Bundle (`weights/v4/manifest.json` + `weights.npz`)

* `weights.npz`: `np.load(..., allow_pickle=False)` 필수, 전원 `float32`, 필수 키: `P (768, k)`, `scut_w (768,)`, `scut_b ()`, `head_w (D,)`, `head_b ()`, `scaler_mean (D,)`, `scaler_std (D,)`, `spline_knots (3,)` (`D = k + 1 + 3 + 8`).
* `manifest.json` 필수 스키마 (`core/artifact.py`):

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

* 코드(`core/`, `src/`, `web_v3/`)에 임계값이나 `crop_margin`을 중복 하드코딩하지 않는다.
* `xai.method` 허용값: `"layer0_shapley_3region" | "pixel_occlusion_4region"`.

---

## 4. Inference / XAI Response JSON & Scalar-Only Feedback JSONL

### 추론 응답 스키마 (`side_xai` / `angle_xai` 독립 분리)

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

* `better_side`: `"left" | "right" | "symmetric_within_noise" | "abstained"`
* `abstention_reason`: `null | "yaw_sign_mismatch" | "landmark_missing" | "lighting_uneven" | "pose_mismatch" | "mask_underflow" | "side_symmetric" | "margin_below_noise"`

### 후속 파인튜닝용 피드백 JSONL (`core/feedback.py`, opt-in)

* 파일 경로: 저장소 루트 `feedback_v4.jsonl` (`.gitignore` 차단, 전역 락, 5 MB 로테이션).
* Windows `PermissionError` 시 대체 파일: `feedback_v4_spill_<YYYYMMDD_HHMMSS>.jsonl` (UTF-8 개행 flush). 이중 `OSError` 시 경고 후 드롭.
* 이미지/픽셀/base64 필드는 금지한다.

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
