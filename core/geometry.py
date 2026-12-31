"""8 flip-consistent MediaPipe geometric ratios mapped to canonical REGION_IDS."""
from __future__ import annotations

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

# +1: even (invariant under horizontal flip + L/R swap), -1: odd (sign-inverted).
GEOM_FEATURE_PARITY: dict[str, int] = {
    "ear_mean": 1,
    "ear_diff": -1,
    "eye_width_ratio_diff": -1,
    "brow_eye_height_asym": -1,
    "nose_offset_norm": -1,
    "nose_width_to_eye": 1,
    "jaw_taper_ratio": 1,
    "mouth_corner_asym": -1,
}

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
    """Extract 8 flip-consistent geometric ratios from MediaPipe 468+ pixel landmarks.

    When frame_is_mirrored=True, odd features are negated to match the unmirrored canonical frame.
    """
    del yaw_deg  # Signature retained per CONTRACTS.md Section 2.
    p = np.asarray(landmarks_px, dtype=np.float64)[:, :2]

    # Right side in unmirrored image = viewer left; Left side = viewer right.
    w_eye_r = _dist(p[33], p[133])
    w_eye_l = _dist(p[263], p[362])
    ear_r = _dist(p[159], p[145]) / max(1e-6, w_eye_r)
    ear_l = _dist(p[386], p[374]) / max(1e-6, w_eye_l)

    eye_r_center = 0.5 * (p[33] + p[133])
    eye_l_center = 0.5 * (p[263] + p[362])
    eye_mid_x = 0.5 * (eye_r_center[0] + eye_l_center[0])
    inter_ocular = _dist(eye_r_center, eye_l_center)

    face_h = max(1e-6, _dist(p[10], p[152]))
    zygoma_w = max(1e-6, _dist(p[234], p[454]))

    h_brow_r = abs(float(eye_r_center[1] - p[105, 1]))
    h_brow_l = abs(float(eye_l_center[1] - p[334, 1]))

    feats = {
        "ear_mean": 0.5 * (ear_l + ear_r),
        "ear_diff": ear_l - ear_r,
        "eye_width_ratio_diff": (w_eye_l - w_eye_r) / max(1e-6, w_eye_l + w_eye_r),
        "brow_eye_height_asym": (h_brow_l - h_brow_r) / face_h,
        "nose_offset_norm": (float(p[1, 0]) - float(eye_mid_x)) / zygoma_w,
        "nose_width_to_eye": _dist(p[102], p[331]) / max(1e-6, inter_ocular),
        "jaw_taper_ratio": _dist(p[172], p[397]) / zygoma_w,
        "mouth_corner_asym": (float(p[291, 1]) - float(p[61, 1])) / face_h,
    }
    if frame_is_mirrored:
        feats = flip_geom_features(feats)
    return {k: float(feats[k]) for k in GEOM_FEATURE_NAMES}


def flip_geom_features(feats: dict[str, float]) -> dict[str, float]:
    """Apply exact horizontal-flip parity transform to geometric features."""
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
