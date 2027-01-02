"""Unified flip-symmetrized scorer S_sym, Layer-0 token drop/mask DINOv2, and 4-slot occlusion."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

try:
    from core.geometry import (
        GEOM_FEATURE_NAMES,
        flip_geom_features,
        geom_dict_to_vector,
        mask_geom_features,
    )
    from core.masks import (
        CANVAS_ID,
        FACE_OVAL_IDX,
        REGION_IDS,
        flip_region_masks,
        kept_patch_mask,
        rasterize_region_pixel_masks,
    )
except ImportError:  # pragma: no cover
    from geometry import (
        GEOM_FEATURE_NAMES,
        flip_geom_features,
        geom_dict_to_vector,
        mask_geom_features,
    )
    from masks import (
        CANVAS_ID,
        FACE_OVAL_IDX,
        REGION_IDS,
        flip_region_masks,
        kept_patch_mask,
        rasterize_region_pixel_masks,
    )

BackboneFn = Callable[[np.ndarray, np.ndarray | None], np.ndarray]


def angle_spline_basis(yaw_deg: float, max_yaw: float = 30.0) -> np.ndarray:
    """Symmetric 3-parameter yaw magnitude spline basis [u, u^2, u^3], clamped to max_yaw."""
    u = min(abs(float(yaw_deg)), float(max_yaw)) / max(1e-6, float(max_yaw))
    return np.array([u, u * u, u * u * u], dtype=np.float32)


def _face_oval_mask(landmarks_crop_px: np.ndarray, h: int, w: int) -> np.ndarray:
    pts = np.asarray(landmarks_crop_px, dtype=np.float32)[list(FACE_OVAL_IDX), :2]
    hull = cv2.convexHull(pts).reshape(-1, 2)
    canvas = np.zeros((h, w), dtype=np.float32)
    cv2.fillConvexPoly(canvas, np.round(hull).astype(np.int32), 1.0)
    return canvas > 0.5


def occlude_pixels(
    crop_rgb: np.ndarray,
    landmarks_crop_px: np.ndarray,
    region_id: str,
    *,
    fill_mode: str = "face_mean_rgb",
) -> np.ndarray:
    """Occlude one of the 4 mutually exclusive canonical slots (eyes_brows, nose, jaw_lower, skin_global)."""
    h, w = crop_rgb.shape[:2]
    reg_px = rasterize_region_pixel_masks(landmarks_crop_px, image_size=h)
    eyes_m = reg_px[0] > 0.5
    nose_m = (reg_px[1] > 0.5) & ~eyes_m
    jaw_m = (reg_px[2] > 0.5) & ~eyes_m & ~nose_m
    face_m = _face_oval_mask(landmarks_crop_px, h, w)

    slot_map = {
        "eyes_brows": eyes_m,
        "nose": nose_m,
        "jaw_lower": jaw_m,
        CANVAS_ID: face_m & ~(eyes_m | nose_m | jaw_m),
    }
    if region_id not in slot_map:
        raise ValueError(f"Unknown occlusion slot: {region_id}")
    target = slot_map[region_id]

    out = crop_rgb.copy()
    if not target.any():
        return out
    if fill_mode == "face_mean_rgb":
        sample_px = crop_rgb[face_m] if face_m.any() else crop_rgb.reshape(-1, 3)
        fill_color = np.round(sample_px.mean(axis=0)).astype(crop_rgb.dtype)
        out[target] = fill_color
    elif fill_mode == "gaussian_blur":
        blurred = cv2.GaussianBlur(crop_rgb, (0, 0), sigmaX=15.0, sigmaY=15.0)
        out[target] = blurred[target]
    else:
        raise ValueError(f"Unsupported occlusion fill_mode: {fill_mode}")
    return out


class UnifiedScorer:
    """Single-backbone unified scorer supporting S_sym and exact Layer-0 region masking."""

    def __init__(
        self,
        manifest: dict[str, Any],
        weights: dict[str, np.ndarray],
        backbone_fn: BackboneFn,
    ) -> None:
        if tuple(manifest.get("geom_feature_names", ())) != GEOM_FEATURE_NAMES:
            raise ValueError(
                f"manifest geom_feature_names mismatch: expected {GEOM_FEATURE_NAMES}, "
                f"got {tuple(manifest.get('geom_feature_names', ()))}"
            )
        self.manifest = manifest
        self.weights = weights
        self.backbone_fn = backbone_fn
        yaw_range = manifest["calibration"]["yaw_range_deg"]
        self.max_yaw = float(max(abs(yaw_range[0]), abs(yaw_range[1])))

    def _extract_feat(self, crop_rgb: np.ndarray, keep_mask: np.ndarray | None) -> np.ndarray:
        feat = np.asarray(self.backbone_fn(crop_rgb, keep_mask), dtype=np.float32)
        if feat.shape != (768,):
            raise ValueError(f"Backbone must return (768,) float32 patch_mean, got {feat.shape}")
        return feat

    def scut_score(self, crop_rgb: np.ndarray, keep_mask: np.ndarray | None = None) -> float:
        feat = self._extract_feat(crop_rgb, keep_mask)
        return float(feat @ self.weights["scut_w"] + self.weights["scut_b"])

    def score_single(
        self,
        crop_rgb: np.ndarray,
        discrete_masks: np.ndarray,
        yaw_deg: float,
        geom_feats: dict[str, float],
        *,
        sweep_scut_mean: float = 0.0,
        dropped_regions: tuple[str, ...] | set[str] = (),
        geom_baseline: dict[str, float] | None = None,
    ) -> float:
        keep_mask = kept_patch_mask(discrete_masks, dropped_regions) if dropped_regions else None
        feat = self._extract_feat(crop_rgb, keep_mask)
        proj = feat @ self.weights["P"]  # (k,)
        scut_centered = float(feat @ self.weights["scut_w"] + self.weights["scut_b"]) - float(sweep_scut_mean)
        spline = angle_spline_basis(yaw_deg, max_yaw=self.max_yaw)
        masked_geom = mask_geom_features(geom_feats, dropped_regions, baseline=geom_baseline)
        geom_vec = geom_dict_to_vector(masked_geom)

        x = np.concatenate(
            [proj, np.array([scut_centered], dtype=np.float32), spline, geom_vec],
            axis=0,
        )
        std = np.maximum(self.weights["scaler_std"], 1e-6)
        z = (x - self.weights["scaler_mean"]) / std
        return float(z @ self.weights["head_w"] + self.weights["head_b"])

    def score_sym(
        self,
        crop_rgb: np.ndarray,
        discrete_masks: np.ndarray,
        yaw_deg: float,
        geom_feats: dict[str, float],
        *,
        sweep_scut_mean: float = 0.0,
        dropped_regions: tuple[str, ...] | set[str] = (),
        geom_baseline: dict[str, float] | None = None,
    ) -> float:
        s_orig = self.score_single(
            crop_rgb,
            discrete_masks,
            yaw_deg,
            geom_feats,
            sweep_scut_mean=sweep_scut_mean,
            dropped_regions=dropped_regions,
            geom_baseline=geom_baseline,
        )
        crop_flip = np.ascontiguousarray(crop_rgb[:, ::-1, :])
        mask_flip = flip_region_masks(discrete_masks)
        geom_flip = flip_geom_features(geom_feats)
        baseline_flip = flip_geom_features(geom_baseline) if geom_baseline is not None else None
        s_flip = self.score_single(
            crop_flip,
            mask_flip,
            -float(yaw_deg),
            geom_flip,
            sweep_scut_mean=sweep_scut_mean,
            dropped_regions=dropped_regions,
            geom_baseline=baseline_flip,
        )
        return 0.5 * (s_orig + s_flip)


class FrozenDinov2PatchBackbone:
    """Lazy-import frozen DINOv2-base wrapper supporting Layer-0 token drop or [MASK] replacement."""

    def __init__(self, model_dir: str | Path, *, device: str = "cpu", token_mode: str = "drop") -> None:
        if token_mode not in ("drop", "mask"):
            raise ValueError(f"Unsupported token_mode: {token_mode}")
        import torch
        from transformers import Dinov2Model

        self.torch = torch
        self.device = device
        self.token_mode = token_mode
        self.model = Dinov2Model.from_pretrained(str(model_dir), local_files_only=True).to(device).eval()
        self._mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=device).view(1, 3, 1, 1)

    def __call__(self, crop_rgb: np.ndarray, keep_patch_mask: np.ndarray | None = None) -> np.ndarray:
        torch = self.torch
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(crop_rgb)).to(self.device, dtype=torch.float32) / 255.0
            x = x.permute(2, 0, 1).unsqueeze(0)
            x = (x - self._mean) / self._std

            if keep_patch_mask is None or bool(np.all(keep_patch_mask)):
                hs = self.model(pixel_values=x).last_hidden_state
                return hs[0, 1:, :].mean(dim=0).detach().cpu().numpy().astype(np.float32)

            keep_flat = torch.from_numpy(np.asarray(keep_patch_mask, dtype=bool).reshape(-1)).to(self.device)
            emb = self.model.embeddings
            if self.token_mode == "drop":
                if not bool(keep_flat.any()):
                    raise ValueError("At least one patch must remain kept in token_mode='drop'.")
                hidden_full = emb(x)
                hidden = torch.cat((hidden_full[:, :1, :], hidden_full[:, 1:, :][:, keep_flat, :]), dim=1)
            else:
                _, _, height, width = x.shape
                patch_tokens = emb.patch_embeddings(x)
                mask_tok = getattr(emb, "mask_token", None)
                if mask_tok is not None:
                    repl = mask_tok.to(patch_tokens.dtype).view(1, 1, -1).expand_as(patch_tokens)
                else:
                    repl = torch.zeros_like(patch_tokens)
                patch_tokens = torch.where((~keep_flat).view(1, -1, 1), repl, patch_tokens)
                cls_tokens = emb.cls_token.to(patch_tokens.dtype).expand(1, -1, -1)
                seq = torch.cat((cls_tokens, patch_tokens), dim=1)
                hidden = seq + emb.interpolate_pos_encoding(seq, height, width).to(seq.dtype)
            enc = self.model.encoder(hidden).last_hidden_state
            enc = self.model.layernorm(enc)
            return enc[0, 1:, :].mean(dim=0).detach().cpu().numpy().astype(np.float32)
