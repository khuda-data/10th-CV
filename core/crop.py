"""blazeface_135 fail-closed face cropping (with 4-tuple pad metadata) and cheek lighting."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from zipfile import ZipFile

import cv2
import numpy as np

# Unmirrored frame cheek ROI landmark indices (matches capture_tool.py).
RIGHT_CHEEK_IDX = (50, 101, 118, 119, 123, 205)  # user's right cheek (viewer left)
LEFT_CHEEK_IDX = (280, 330, 347, 348, 352, 425)  # user's left cheek (viewer right)

CropMeta = tuple[int, int, int, tuple[int, int, int, int]]


def crop_square_with_padding(
    rgb: np.ndarray,
    bbox_xywh: tuple[float, float, float, float],
    *,
    margin: float = 1.35,
    out_size: int = 224,
) -> tuple[np.ndarray, CropMeta]:
    """Square-crop around bbox with black zero padding and return (crop_rgb, crop_meta).

    crop_meta = (x1, y1, side, (pad_left, pad_top, pad_right, pad_bottom)) where (x1, y1) is
    the clipped source top-left corner and pad_* are border offsets inside the square tile.
    """
    h, w = rgb.shape[:2]
    bx, by, bw, bh = bbox_xywh
    side = max(1, int(round(float(margin) * max(float(bw), float(bh)))))
    rx = int(round(float(bx) + (float(bw) - side) / 2.0))
    ry = int(round(float(by) + (float(bh) - side) / 2.0))

    x1 = max(0, rx)
    y1 = max(0, ry)
    x2 = min(w, rx + side)
    y2 = min(h, ry + side)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Crop box does not overlap image bounds.")

    pad_left = x1 - rx
    pad_top = y1 - ry
    pad_right = (rx + side) - x2
    pad_bottom = (ry + side) - y2

    tile = np.zeros((side, side, 3), dtype=rgb.dtype)
    tile[pad_top : side - pad_bottom, pad_left : side - pad_right] = rgb[y1:y2, x1:x2]
    interp = cv2.INTER_AREA if side > out_size else cv2.INTER_LINEAR
    crop = cv2.resize(tile, (out_size, out_size), interpolation=interp)
    return crop, (x1, y1, side, (pad_left, pad_top, pad_right, pad_bottom))


def project_landmarks_to_crop(
    landmarks_px: np.ndarray, crop_meta: CropMeta, *, out_size: int = 224
) -> np.ndarray:
    """Project original-image pixel landmarks (N, 2+) into crop pixel coordinates."""
    x1, y1, side, (pad_left, pad_top, _pad_r, _pad_b) = crop_meta
    scale = float(out_size) / float(max(1, side))
    pts = np.asarray(landmarks_px, dtype=np.float32).copy()
    pts[:, 0] = (pts[:, 0] - float(x1) + float(pad_left)) * scale
    pts[:, 1] = (pts[:, 1] - float(y1) + float(pad_top)) * scale
    return pts


def _sample_patch_mean(gray: np.ndarray, pts_xy: np.ndarray, half: int) -> float:
    h, w = gray.shape[:2]
    cx = int(round(float(pts_xy[:, 0].mean())))
    cy = int(round(float(pts_xy[:, 1].mean())))
    x0 = max(0, cx - half)
    x1 = min(w, cx + half + 1)
    y0 = max(0, cy - half)
    y1 = min(h, cy + half + 1)
    if x1 <= x0 or y1 <= y0:
        xs = np.clip(np.round(pts_xy[:, 0]).astype(int), 0, w - 1)
        ys = np.clip(np.round(pts_xy[:, 1]).astype(int), 0, h - 1)
        return float(gray[ys, xs].mean())
    return float(gray[y0:y1, x0:x1].mean())


def compute_cheek_lighting(
    rgb: np.ndarray, landmarks_px: np.ndarray, *, threshold: float = 0.25
) -> dict[str, float | bool]:
    """Compute cheek luminance imbalance ΔL_cheek on grayscale Y (unmirrored frame).

    Positive delta_l_cheek means user's left cheek (viewer right) is brighter.
    Callers should evaluate lighting warnings on frontal frames (|yaw_deg| <= 5 deg).
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape[:2]
    pts = np.asarray(landmarks_px, dtype=np.float32)[:, :2]
    lo = np.clip(np.floor(pts.min(axis=0)).astype(int), [0, 0], [w - 1, h - 1])
    hi = np.clip(np.ceil(pts.max(axis=0)).astype(int), [1, 1], [w, h])
    hi = np.minimum(np.maximum(hi, lo + 1), [w, h])
    lo = np.minimum(lo, hi - 1)
    face_w = max(1, int(hi[0] - lo[0]))
    half = max(6, int(0.06 * face_w))

    l_right = _sample_patch_mean(gray, pts[list(RIGHT_CHEEK_IDX)], half)
    l_left = _sample_patch_mean(gray, pts[list(LEFT_CHEEK_IDX)], half)
    mean_luma = float(gray[lo[1] : hi[1], lo[0] : hi[0]].mean())
    denom = max(1.0, 0.5 * (l_left + l_right))
    delta = (l_left - l_right) / denom
    return {
        "l_left_cheek": round(l_left, 2),
        "l_right_cheek": round(l_right, 2),
        "mean_luma": round(mean_luma, 2),
        "delta_l_cheek": round(float(delta), 4),
        "lighting_warning": bool(abs(delta) > float(threshold)),
    }


class FaceCropper:
    """Fail-closed MediaPipe Tasks BlazeFace cropper (zero Haar fallback)."""

    def __init__(
        self,
        task_path: str | Path,
        *,
        margin: float = 1.35,
        out_size: int = 224,
        min_detection_confidence: float = 0.5,
    ) -> None:
        import mediapipe as mp

        self._mp = mp
        self.margin = float(margin)
        self.out_size = int(out_size)
        path = Path(task_path)
        with ZipFile(path) as bundle:
            weights = bundle.read("face_detector.tflite")
        vision = mp.tasks.vision
        self._detector = vision.FaceDetector.create_from_options(
            vision.FaceDetectorOptions(
                base_options=mp.tasks.BaseOptions(model_asset_buffer=weights),
                min_detection_confidence=float(min_detection_confidence),
            )
        )

    def crop(self, rgb: np.ndarray) -> tuple[np.ndarray, CropMeta] | None:
        mp_img = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb),
        )
        detections = self._detector.detect(mp_img).detections
        if not detections:
            return None
        boxes = [d.bounding_box for d in detections]
        b = max(boxes, key=lambda r: r.width * r.height)
        try:
            return crop_square_with_padding(
                rgb,
                (b.origin_x, b.origin_y, b.width, b.height),
                margin=self.margin,
                out_size=self.out_size,
            )
        except ValueError:
            return None

    def close(self) -> None:
        if getattr(self, "_detector", None) is not None:
            self._detector.close()
            self._detector = None

    def __enter__(self) -> "FaceCropper":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
