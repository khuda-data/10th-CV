"""Canonical yaw sign conversion, anatomical sign check, and UI sprite adapter."""
from __future__ import annotations

import math

import numpy as np

YAW_SIGN_CONVENTION = "negative_left_face_exposed"

# MediaPipe 468 indices for runtime anatomical sign verification (unmirrored frame).
NOSE_TIP_IDX = 1
RIGHT_EYE_CORNERS = (33, 133)   # user's right eye (viewer left in unmirrored frame)
LEFT_EYE_CORNERS = (263, 362)   # user's left eye (viewer right in unmirrored frame)


def rotation_matrix_to_canonical_ypr(rot: np.ndarray) -> tuple[float, float, float]:
    """Convert MediaPipe 3x3 (or 4x4 top-left) rotation matrix to canonical (yaw, pitch, roll) degrees.

    Convention (negative_left_face_exposed):
      - yaw_deg < 0  => user's LEFT cheek exposed ("왼얼")
      - yaw_deg > 0  => user's RIGHT cheek exposed ("오얼")
    """
    r = np.asarray(rot, dtype=np.float64)[:3, :3]
    if r.shape != (3, 3):
        raise ValueError(f"Expected 3x3 or 4x4 rotation matrix, got shape {np.asarray(rot).shape}")
    sy = math.sqrt(float(r[0, 0] ** 2 + r[1, 0] ** 2))
    if sy > 1e-6:
        pitch = math.atan2(float(-r[2, 1]), float(r[2, 2]))
        yaw = math.atan2(float(r[2, 0]), sy)
        roll = math.atan2(float(-r[1, 0]), float(r[0, 0]))
    else:
        pitch = math.atan2(float(r[1, 2]), float(r[1, 1]))
        yaw = math.atan2(float(r[2, 0]), sy)
        roll = 0.0
    return (-math.degrees(yaw), math.degrees(pitch), math.degrees(roll))


def legacy_to_canonical_yaw(yaw_legacy: float) -> float:
    """Convert legacy SelfiePreference yaw (positive=left) to canonical yaw (negative=left)."""
    return -float(yaw_legacy)


def check_yaw_sign_anatomical(yaw_deg: float, landmarks_px: np.ndarray) -> bool:
    """Verify canonical yaw sign matches nose displacement projected onto inter-ocular axis.

    Projects (nose_tip - eye_mid) onto the unit vector from user's right eye (viewer left)
    to user's left eye (viewer right), compensating for in-plane head roll.
    Returns True when |yaw_deg| < 10 deg or projected offset is near zero.
    """
    if abs(float(yaw_deg)) < 10.0:
        return True
    pts = np.asarray(landmarks_px, dtype=np.float64)[:, :2]
    eye_r = pts[list(RIGHT_EYE_CORNERS)].mean(axis=0)
    eye_l = pts[list(LEFT_EYE_CORNERS)].mean(axis=0)
    eye_vec = eye_l - eye_r
    inter_ocular = float(np.linalg.norm(eye_vec))
    if inter_ocular < 1e-3:
        return True
    u = eye_vec / inter_ocular
    eye_mid = 0.5 * (eye_r + eye_l)
    dx_proj = float(np.dot(pts[NOSE_TIP_IDX] - eye_mid, u))
    if abs(dx_proj) < 0.02 * inter_ocular:
        return True
    return bool((yaw_deg < 0.0) == (dx_proj < 0.0))


def yaw_to_sprite_index(yaw_deg: float, sign_mult: int = -1) -> int:
    """Map continuous canonical yaw_deg to web_v3/angles.webp index [0..16] (-40..+40, step 5)."""
    if sign_mult not in (-1, 1):
        raise ValueError(f"sign_mult must be -1 or 1, got {sign_mult}")
    # Half-up rounding matching JS Math.round().
    raw = int(math.floor((float(sign_mult) * float(yaw_deg) + 40.0) / 5.0 + 0.5))
    return int(max(0, min(16, raw)))
