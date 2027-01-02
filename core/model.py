"""Unified flip-symmetrized scorer S_sym, DINOv2 (768D patch_mean / 1536D), and 4-slot pixel occlusion."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

try:
    from core.artifact import VALID_POOLINGS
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
    from artifact import VALID_POOLINGS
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


def compute_4slot_pixel_masks(
    landmarks_crop_px: np.ndarray, h: int, w: int
) -> dict[str, np.ndarray]:
    """Return 4 mutually exclusive pixel boolean masks plus 'face_oval'."""
    reg_px = rasterize_region_pixel_masks(landmarks_crop_px, image_size=h)
    eyes_m = reg_px[0] > 0.5
    nose_m = (reg_px[1] > 0.5) & ~eyes_m
    jaw_m = (reg_px[2] > 0.5) & ~eyes_m & ~nose_m
    face_m = _face_oval_mask(landmarks_crop_px, h, w)
    return {
        "eyes_brows": eyes_m,
        "nose": nose_m,
        "jaw_lower": jaw_m,
        CANVAS_ID: face_m & ~(eyes_m | nose_m | jaw_m),
        "face_oval": face_m,
    }


def occlude_pixels(
    crop_rgb: np.ndarray,
    landmarks_crop_px: np.ndarray,
    region_id: str,
    *,
    fill_mode: str = "face_mean_rgb",
) -> np.ndarray:
    """Occlude one of the 4 mutually exclusive canonical slots (eyes_brows, nose, jaw_lower, skin_global)."""
    h, w = crop_rgb.shape[:2]
    slot_masks = compute_4slot_pixel_masks(landmarks_crop_px, h, w)
    face_m = slot_masks.pop("face_oval")
    if region_id not in slot_masks:
        raise ValueError(f"Unknown occlusion slot: {region_id}")
    target = slot_masks[region_id]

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
    """Single-backbone unified scorer supporting S_sym (768D or 1536D) and optional masking."""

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
        pooling = manifest["backbone"]["pooling"]
        if pooling not in VALID_POOLINGS:
            raise ValueError(f"Unsupported pooling: {pooling}")
        self.pooling = pooling
        self.feat_dim = VALID_POOLINGS[pooling]
        self.manifest = manifest
        self.weights = weights
        self.backbone_fn = backbone_fn
        yaw_range = manifest["calibration"]["yaw_range_deg"]
        self.max_yaw = float(max(abs(yaw_range[0]), abs(yaw_range[1])))

    def _extract_feat(self, crop_rgb: np.ndarray, keep_mask: np.ndarray | None) -> np.ndarray:
        feat = np.asarray(self.backbone_fn(crop_rgb, keep_mask), dtype=np.float32)
        if feat.shape != (self.feat_dim,):
            raise ValueError(
                f"Backbone must return ({self.feat_dim},) float32 for pooling='{self.pooling}', got {feat.shape}"
            )
        return feat

    def score_from_feat(
        self,
        feat: np.ndarray,
        yaw_deg: float,
        geom_feats: dict[str, float],
        *,
        sweep_scut_mean: float = 0.0,
        dropped_regions: tuple[str, ...] | set[str] = (),
        geom_baseline: dict[str, float] | None = None,
    ) -> float:
        f = np.asarray(feat, dtype=np.float32)
        proj = f @ self.weights["P"]  # (k,)
        scut_centered = float(f @ self.weights["scut_w"] + self.weights["scut_b"]) - float(sweep_scut_mean)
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
        return self.score_from_feat(
            feat,
            yaw_deg,
            geom_feats,
            sweep_scut_mean=sweep_scut_mean,
            dropped_regions=dropped_regions,
            geom_baseline=geom_baseline,
        )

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


def _select_device_with_parity(torch_mod: Any, model_cls: Any, model_dir: str | Path) -> tuple[str, Any]:
    """Load DINOv2 once; use Apple Silicon MPS float32 only if CPU parity max abs err < 1e-4."""
    model = model_cls.from_pretrained(str(model_dir), local_files_only=True).to("cpu").eval()
    if hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available():
        try:
            probe = torch_mod.zeros((1, 3, 224, 224), dtype=torch_mod.float32)
            with torch_mod.inference_mode():
                o_cpu = model(pixel_values=probe).last_hidden_state.numpy()
            model = model.to("mps").eval()
            with torch_mod.inference_mode():
                o_mps = model(pixel_values=probe.to("mps")).last_hidden_state.cpu().numpy()
            err = float(np.max(np.abs(o_cpu - o_mps)))
            if err < 1e-4:
                return "mps", model
            model = model.to("cpu").eval()
        except Exception:
            model = model.to("cpu").eval()
    torch_mod.set_num_threads(4)
    return "cpu", model


class FrozenDinov2PatchBackbone:
    """Lazy-import frozen DINOv2-base wrapper (768D patch_mean / L2 patch_mean or 1536D L2([CLS, patch_mean]))."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: str = "auto",
        token_mode: str = "drop",
        pooling: str = "patch_mean_unnorm_768",
    ) -> None:
        if token_mode not in ("drop", "mask", "none"):
            raise ValueError(f"Unsupported token_mode: {token_mode}")
        if pooling not in VALID_POOLINGS:
            raise ValueError(f"Unsupported pooling: {pooling}")
        import torch
        from transformers import Dinov2Model

        self.torch = torch
        self.token_mode = token_mode
        self.pooling = pooling
        if device == "auto":
            self.device, self.model = _select_device_with_parity(torch, Dinov2Model, model_dir)
        else:
            self.device = device
            if self.device == "cpu":
                torch.set_num_threads(4)
            self.model = Dinov2Model.from_pretrained(str(model_dir), local_files_only=True).to(self.device).eval()
        self._mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)

    def _pool_tokens(self, hs: Any) -> Any:
        pm = hs[:, 1:, :].mean(dim=1)
        if self.pooling == "patch_mean_l2_768":
            return self.torch.nn.functional.normalize(pm, p=2, dim=-1)
        if self.pooling == "cls_patch_mean_l2_1536":
            cat = self.torch.cat([hs[:, 0, :], pm], dim=-1)
            return self.torch.nn.functional.normalize(cat, p=2, dim=-1)
        return pm

    def encode_batch(self, crops_rgb: list[np.ndarray]) -> np.ndarray:
        """Encode a batch of full RGB 224x224 crops in float32 (no masking)."""
        torch = self.torch
        arr = np.stack([np.ascontiguousarray(c) for c in crops_rgb], axis=0).astype(np.float32) / 255.0
        with torch.inference_mode():
            x = torch.from_numpy(arr).to(self.device, dtype=torch.float32).permute(0, 3, 1, 2).contiguous()
            x = (x - self._mean) / self._std
            hs = self.model(pixel_values=x).last_hidden_state.float()
            out = self._pool_tokens(hs)
        return out.detach().cpu().numpy().astype(np.float32)

    def __call__(self, crop_rgb: np.ndarray, keep_patch_mask: np.ndarray | None = None) -> np.ndarray:
        if keep_patch_mask is None or bool(np.all(keep_patch_mask)):
            return self.encode_batch([crop_rgb])[0]
        if self.token_mode == "none":
            raise ValueError("Token masking requested when token_mode='none'.")

        torch = self.torch
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(crop_rgb)).to(self.device, dtype=torch.float32) / 255.0
            x = x.permute(2, 0, 1).unsqueeze(0)
            x = (x - self._mean) / self._std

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
            enc = self.model.layernorm(enc).float()
            return self._pool_tokens(enc)[0].detach().cpu().numpy().astype(np.float32)
