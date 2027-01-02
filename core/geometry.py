"""8 flip-consistent MediaPipe geometric ratios mapped to canonical REGION_IDS.

Under (horizontal_flip, yaw_deg -> -yaw_deg):
  - 3 intrinsically symmetric ratios (ear_mean, nose_width_to_eye, jaw_taper_ratio) are even.
  - 5 asymmetric L/R ratios (ear_diff, eye_width_ratio_diff, brow_eye_height_asym,
    nose_offset_norm, mouth_corner_asym) are multiplied by pose_sign = -tanh(yaw_deg / 5.0),
    making them EVEN under (horizontal_flip, yaw -> -yaw) while STILL flipping sign between
    -theta and +theta so they survive linear flip-symmetrization S_sym without cancellation.
"""
from __future__ import annotations

import math

import numpy as np

GEOM_FEATURE_NAMES: tuple[str, ...] = (
    "ear_mean",
    "ear_diff",
    "eye_width_ratio_diff",
    "brow_eye_height_asym",
    "nose_offset_norm",
    "nose_width_to_eye",
    "jaw_taper_ratio",
    "mouth_corner_asym",
)

# All 8 emitted features are even (+1) under joint (horizontal_flip, yaw -> -yaw)
# because the 5 L/R ratios are pose-oriented by -tanh(yaw_deg / 5.0).
GEOM_FEATURE_PARITY: dict[str, int] = {k: 1 for k in GEOM_FEATURE_NAMES}

POSE_ORIENTED_FEATURES: frozenset[str] = frozenset(
    {
        "ear_diff",
        "eye_width_ratio_diff",
        "brow_eye_height_asym",
        "nose_offset_norm",
        "mouth_corner_asym",
    }
)

# Region attribution for simultaneous masking during Layer-0 Shapley evaluation.
GEOM_FEATURE_REGIONS: dict[str, str] = {
    "ear_mean": "eyes_brows",
    "ear_diff": "eyes_brows",
    "eye_width_ratio_diff": "eyes_brows",
    "brow_eye_height_asym": "eyes_brows",
    "nose_offset_norm": "nose",
    "nose_width_to_eye": "nose",
    "jaw_taper_ratio": "jaw_lower",
    "mouth_corner_asym": "jaw_lower",
}


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def extract_geom_features(
    landmarks_px: np.ndarray,
    yaw_deg: float,
    frame_is_mirrored: bool = False,
) -> dict[str, float]:
    """Extract 8 pose-oriented, flip-even geometric ratios from MediaPipe 468+ pixel landmarks.

    When frame_is_mirrored=True, raw odd L/R diffs are negated before applying pose_sign
    so the result matches the unmirrored canonical frame.
    """
    p = np.asarray(landmarks_px, dtype=np.float64)[:, :2]
    # Negative canonical yaw exposes user's left cheek => pose_sign > 0.
    pose_sign = -math.tanh(float(yaw_deg) / 5.0)
    mirror_mult = -1.0 if frame_is_mirrored else 1.0

    # Right side in unmirrored image = viewer left; Left side = viewer right.
    w_eye_r = _dist(p[33], p[133])
    w_eye_l = _dist(p[263], p[362])
    ear_r = _dist(p[159], p[145]) / max(1.0, w_eye_r)
    ear_l = _dist(p[386], p[374]) / max(1.0, w_eye_l)

    eye_r_center = 0.5 * (p[33] + p[133])
    eye_l_center = 0.5 * (p[263] + p[362])
    eye_mid_x = 0.5 * (eye_r_center[0] + eye_l_center[0])
    inter_ocular = _dist(eye_r_center, eye_l_center)

    face_h = max(1.0, _dist(p[10], p[152]))
    zygoma_w = max(1.0, _dist(p[234], p[454]))

    h_brow_r = abs(float(eye_r_center[1] - p[105, 1]))
    h_brow_l = abs(float(eye_l_center[1] - p[334, 1]))

    raw_odd = {
        "ear_diff": ear_l - ear_r,
        "eye_width_ratio_diff": (w_eye_l - w_eye_r) / max(1.0, w_eye_l + w_eye_r),
        "brow_eye_height_asym": (h_brow_l - h_brow_r) / face_h,
        "nose_offset_norm": (float(p[1, 0]) - float(eye_mid_x)) / zygoma_w,
        "mouth_corner_asym": (float(p[291, 1]) - float(p[61, 1])) / face_h,
    }
    feats = {
        "ear_mean": 0.5 * (ear_l + ear_r),
        "nose_width_to_eye": _dist(p[102], p[331]) / max(1.0, inter_ocular),
        "jaw_taper_ratio": _dist(p[172], p[397]) / zygoma_w,
    }
    for k, v in raw_odd.items():
        feats[k] = float(mirror_mult * v * pose_sign)
    return {k: float(feats[k]) for k in GEOM_FEATURE_NAMES}


def flip_geom_features(feats: dict[str, float]) -> dict[str, float]:
    """Apply exact joint (horizontal_flip, yaw -> -yaw) parity transform to geometric features."""
    return {k: float(GEOM_FEATURE_PARITY[k] * float(feats[k])) for k in GEOM_FEATURE_NAMES}


def mask_geom_features(
    feats: dict[str, float],
    dropped_regions: tuple[str, ...] | set[str],
    baseline: dict[str, float] | None = None,
) -> dict[str, float]:
    """Replace features belonging to dropped_regions with baseline values (default 0.0)."""
    dropped = set(dropped_regions)
    out = dict(feats)
    for k in GEOM_FEATURE_NAMES:
        if GEOM_FEATURE_REGIONS[k] in dropped:
            out[k] = float(baseline[k]) if baseline is not None and k in baseline else 0.0
    return out


def geom_dict_to_vector(feats: dict[str, float]) -> np.ndarray:
    return np.array([float(feats[k]) for k in GEOM_FEATURE_NAMES], dtype=np.float32)


def extract_geom_sym_from_crop(
    landmarker: object,
    crop_rgb: np.ndarray,
    fallback_lm_px: np.ndarray,
    fallback_yaw_deg: float,
) -> dict[str, float]:
    """Extract strictly flip-symmetrized geometric ratios by averaging orig and flipped MediaPipe runs.

    Falls back to extract_geom_features(fallback_lm_px, fallback_yaw_deg) if either pass fails to
    detect face landmarks or transformation matrixes.
    """
    if landmarker is None:
        return extract_geom_features(fallback_lm_px, fallback_yaw_deg)
    import mediapipe as mp

    try:
        from core.pose import rotation_matrix_to_canonical_ypr
    except ImportError:  # pragma: no cover
        from pose import rotation_matrix_to_canonical_ypr

    crop_c = np.ascontiguousarray(crop_rgb)
    crop_f = np.ascontiguousarray(crop_c[:, ::-1, :])
    h, w = crop_c.shape[:2]

    def _run_one(rgb: np.ndarray) -> dict[str, float] | None:
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = landmarker.detect(mp_img)  # type: ignore[attr-defined]
        if not res.face_landmarks or not res.facial_transformation_matrixes:
            return None
        pts = np.array([(v.x * w, v.y * h) for v in res.face_landmarks[0]], dtype=np.float64)
        rot = np.asarray(res.facial_transformation_matrixes[0], dtype=np.float64)[:3, :3]
        yaw, _, _ = rotation_matrix_to_canonical_ypr(rot)
        return extract_geom_features(pts, yaw, frame_is_mirrored=False)

    g1 = _run_one(crop_c)
    g2 = _run_one(crop_f)
    if g1 is None or g2 is None:
        return extract_geom_features(fallback_lm_px, fallback_yaw_deg)
    return {k: 0.5 * (float(g1[k]) + float(g2[k])) for k in GEOM_FEATURE_NAMES}

