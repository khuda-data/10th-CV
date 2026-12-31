"""3-region (+ skin_global canvas) 16x16 patch soft/discrete masks with exact flip."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

REGION_IDS: tuple[str, ...] = ("eyes_brows", "nose", "jaw_lower")
CANVAS_ID = "skin_global"

# Symmetric left/right MediaPipe 468 landmark polygon groups.
EYES_BROWS_RIGHT = (33, 133, 159, 145, 70, 63, 105, 66, 107, 156, 124)
EYES_BROWS_LEFT = (263, 362, 386, 374, 300, 293, 334, 296, 336, 383, 353)
NOSE_IDX = (168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 327, 48, 278, 102, 331)
JAW_LOWER_IDX = (
    234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152,
    377, 400, 378, 379, 365, 397, 288, 361, 323, 454, 61, 291, 0, 17,
)
FACE_OVAL_IDX = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
)


def _fill_hull(canvas: np.ndarray, pts_xy: np.ndarray, indices: tuple[int, ...]) -> None:
    """Fill convex hull with symmetric scanline tie-breaking (exact horizontal-flip equivariance)."""
    sub = pts_xy[list(indices), :2].astype(np.float32)
    w = float(canvas.shape[1])
    sub_flip = sub.copy()
    sub_flip[:, 0] = (w - 1.0) - sub_flip[:, 0]

    def _draw(arr: np.ndarray) -> np.ndarray:
        buf = np.zeros_like(canvas, dtype=np.float32)
        hull = cv2.convexHull(arr)
        hull_i = np.round(hull.reshape(-1, 2) * 16.0).astype(np.int32)
        if len(hull_i) >= 3:
            cv2.fillConvexPoly(buf, hull_i, 1.0, shift=4)
        return buf

    sym = 0.5 * (_draw(sub) + _draw(sub_flip)[:, ::-1])
    np.maximum(canvas, sym, out=canvas)


def rasterize_region_pixel_masks(
    landmarks_crop_px: np.ndarray, *, image_size: int = 224
) -> np.ndarray:
    """Rasterize the 3 anatomical regions onto a (3, H, W) float32 pixel mask."""
    pts = np.asarray(landmarks_crop_px, dtype=np.float32)[:, :2]
    masks = np.zeros((len(REGION_IDS), image_size, image_size), dtype=np.float32)

    # Region 0: eyes_brows (union of right and left eye+brow convex hulls)
    _fill_hull(masks[0], pts, EYES_BROWS_RIGHT)
    _fill_hull(masks[0], pts, EYES_BROWS_LEFT)
    # Region 1: nose
    _fill_hull(masks[1], pts, NOSE_IDX)
    # Region 2: jaw_lower
    _fill_hull(masks[2], pts, JAW_LOWER_IDX)
    return masks


def compute_region_patch_masks(
    landmarks_crop_px: np.ndarray,
    *,
    image_size: int = 224,
    patch_size: int = 14,
    min_patch_weight: float = 0.5,
) -> dict[str, Any]:
    """Compute (3, G, G) soft masks via area-overlap pooling and mutually exclusive discrete masks."""
    if image_size % patch_size != 0:
        raise ValueError(f"image_size ({image_size}) must be divisible by patch_size ({patch_size}).")
    grid = image_size // patch_size
    pixel_masks = rasterize_region_pixel_masks(landmarks_crop_px, image_size=image_size)
    soft = pixel_masks.reshape(len(REGION_IDS), grid, patch_size, grid, patch_size).mean(axis=(2, 4))
    soft = soft.astype(np.float32)

    discrete = np.zeros((len(REGION_IDS), grid, grid), dtype=bool)
    max_val = soft.max(axis=0)
    argmax_idx = soft.argmax(axis=0)
    valid = max_val >= float(min_patch_weight)
    for r in range(len(REGION_IDS)):
        discrete[r] = valid & (argmax_idx == r)

    canvas_mask = ~discrete.any(axis=0)
    underflow = [REGION_IDS[r] for r in range(len(REGION_IDS)) if not discrete[r].any()]
    return {
        "region_ids": REGION_IDS,
        "canvas_id": CANVAS_ID,
        "soft_masks": soft,
        "discrete_masks": discrete,
        "canvas_mask": canvas_mask,
        "underflow_regions": underflow,
        "patch_counts": {REGION_IDS[r]: int(discrete[r].sum()) for r in range(len(REGION_IDS))},
    }


def flip_region_masks(masks: np.ndarray) -> np.ndarray:
    """Deterministically mirror (..., G, G) masks along width (identical to torch.flip dims=[-1])."""
    return np.ascontiguousarray(masks[..., ::-1])


def kept_patch_mask(discrete_masks: np.ndarray, dropped_regions: tuple[str, ...] | set[str]) -> np.ndarray:
    """Return boolean (G, G) mask of patches KEPT after dropping the specified regions."""
    dropped = set(dropped_regions)
    keep = np.ones(discrete_masks.shape[1:], dtype=bool)
    for r, rid in enumerate(REGION_IDS):
        if rid in dropped:
            keep &= ~discrete_masks[r]
    return keep
