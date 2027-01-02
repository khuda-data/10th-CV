"""Versioned artifact bundle (weights/v4/manifest.json + weights.npz) loader and saver."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

try:
    from core.geometry import GEOM_FEATURE_NAMES
    from core.masks import CANVAS_ID, REGION_IDS
    from core.pose import YAW_SIGN_CONVENTION
except ImportError:  # pragma: no cover
    from geometry import GEOM_FEATURE_NAMES
    from masks import CANVAS_ID, REGION_IDS
    from pose import YAW_SIGN_CONVENTION

SCHEMA_VERSION = "selfie_bundle_v1"
MAX_SUBSPACE_K = 8
VALID_POOLINGS: dict[str, int] = {
    "patch_mean_unnorm_768": 768,
    "patch_mean_l2_768": 768,
    "cls_patch_mean_l2_1536": 1536,
}
REQUIRED_MANIFEST_KEYS: tuple[str, ...] = (
    "schema_version",
    "artifact_id",
    "eval_eligible",
    "git_sha",
    "weights_sha256",
    "dinov2_safetensors_sha256",
    "scut_prior_sha256",
    "backbone",
    "preprocess",
    "regions",
    "xai",
    "calibration",
    "geom_feature_names",
)
REQUIRED_WEIGHT_KEYS: tuple[str, ...] = (
    "P",
    "scut_w",
    "scut_b",
    "head_w",
    "head_b",
    "scaler_mean",
    "scaler_std",
    "spline_knots",
)
VALID_XAI_METHODS = frozenset({"layer0_shapley_3region", "pixel_occlusion_4region"})
REQUIRED_CALIBRATION_KEYS: tuple[str, ...] = (
    "gaussian_sigma_deg",
    "lighting_warn_threshold",
    "sigma_side",
    "sigma_angle",
    "sigma_phi",
    "side_abstain_k",
    "angle_band_k",
    "xai_abstain_k",
    "yaw_range_deg",
)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_manifest(manifest: dict[str, Any]) -> int:
    missing = [k for k in REQUIRED_MANIFEST_KEYS if k not in manifest]
    if missing:
        raise ValueError(f"manifest missing required keys: {missing}")
    if manifest["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema_version: {manifest['schema_version']}")

    bb = manifest["backbone"]
    if not isinstance(bb, dict) or "backbone_id" not in bb or "pooling" not in bb:
        raise ValueError("manifest.backbone must contain 'backbone_id' and 'pooling'.")
    pooling = bb["pooling"]
    if pooling not in VALID_POOLINGS:
        raise ValueError(f"Unsupported backbone.pooling: {pooling} (valid: {sorted(VALID_POOLINGS)})")
    feat_dim = VALID_POOLINGS[pooling]

    pp = manifest["preprocess"]
    if not isinstance(pp, dict):
        raise ValueError("manifest.preprocess must be a dict.")
    if pp.get("yaw_sign_convention") != YAW_SIGN_CONVENTION:
        raise ValueError(
            f"manifest.preprocess.yaw_sign_convention must be '{YAW_SIGN_CONVENTION}', "
            f"got {pp.get('yaw_sign_convention')}"
        )
    if pp.get("sprite_sign_mult") not in (-1, 1):
        raise ValueError(f"manifest.preprocess.sprite_sign_mult must be -1 or 1, got {pp.get('sprite_sign_mult')}")

    regs = manifest["regions"]
    if not isinstance(regs, dict) or list(regs.get("ids", [])) != list(REGION_IDS):
        raise ValueError(f"manifest.regions.ids must equal {list(REGION_IDS)}.")

    xai = manifest["xai"]
    if not isinstance(xai, dict) or xai.get("method") not in VALID_XAI_METHODS:
        raise ValueError(f"Invalid xai.method: {xai.get('method') if isinstance(xai, dict) else xai}")

    cal = manifest["calibration"]
    if not isinstance(cal, dict):
        raise ValueError("manifest.calibration must be a dict.")
    cal_missing = [k for k in REQUIRED_CALIBRATION_KEYS if k not in cal]
    if cal_missing:
        raise ValueError(f"manifest.calibration missing required keys: {cal_missing}")
    s_phi = cal["sigma_phi"]
    required_phi_keys = (
        REGION_IDS + (CANVAS_ID,)
        if xai.get("method") == "pixel_occlusion_4region"
        else REGION_IDS
    )
    if not isinstance(s_phi, dict) or any(r not in s_phi for r in required_phi_keys):
        raise ValueError(f"manifest.calibration.sigma_phi must contain all {list(required_phi_keys)}.")
    for r in required_phi_keys:
        val = s_phi[r]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not np.isfinite(float(val)) or float(val) < 0.0:
            raise ValueError(f"manifest.calibration.sigma_phi['{r}'] must be a finite number >= 0.0, got {val!r}.")
    if "ear_diff_yaw_baseline" in cal:
        bl = cal["ear_diff_yaw_baseline"]
        if (
            not isinstance(bl, (list, tuple))
            or len(bl) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(float(v)) for v in bl)
        ):
            raise ValueError(
                f"manifest.calibration.ear_diff_yaw_baseline must be a 2-element list of finite numbers, got {bl!r}."
            )
    if tuple(manifest["geom_feature_names"]) != GEOM_FEATURE_NAMES:
        raise ValueError(
            f"manifest.geom_feature_names must equal {GEOM_FEATURE_NAMES}, "
            f"got {tuple(manifest['geom_feature_names'])}"
        )
    return feat_dim


def _validate_arrays(weights: dict[str, np.ndarray], num_geom: int, feat_dim: int = 768) -> None:
    missing = [k for k in REQUIRED_WEIGHT_KEYS if k not in weights]
    if missing:
        raise ValueError(f"weights.npz missing required keys: {missing}")
    for k in REQUIRED_WEIGHT_KEYS:
        arr = weights[k]
        if arr.dtype != np.float32:
            raise ValueError(f"weights['{k}'] must be float32, got {arr.dtype}")
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"weights['{k}'] contains non-finite values.")

    p = weights["P"]
    if p.ndim != 2 or p.shape[0] != feat_dim or not (1 <= int(p.shape[1]) <= MAX_SUBSPACE_K):
        raise ValueError(
            f"weights['P'] must have shape ({feat_dim}, k) with 1 <= k <= {MAX_SUBSPACE_K}, got {p.shape}"
        )
    k_dim = int(p.shape[1])
    if weights["scut_w"].shape != (feat_dim,):
        raise ValueError(f"weights['scut_w'] must have shape ({feat_dim},), got {weights['scut_w'].shape}")
    if weights["scut_b"].shape != ():
        raise ValueError(f"weights['scut_b'] must be scalar (), got {weights['scut_b'].shape}")
    if weights["spline_knots"].shape != (3,):
        raise ValueError(f"weights['spline_knots'] must have shape (3,), got {weights['spline_knots'].shape}")

    expected_d = k_dim + 1 + 3 + num_geom
    for name in ("head_w", "scaler_mean", "scaler_std"):
        if weights[name].shape != (expected_d,):
            raise ValueError(
                f"weights['{name}'] expected shape ({expected_d},), got {weights[name].shape}"
            )
    if not bool(np.all(weights["scaler_std"] > 0.0)):
        raise ValueError("weights['scaler_std'] must be strictly positive.")
    if weights["head_b"].shape != ():
        raise ValueError(f"weights['head_b'] must be scalar (), got {weights['head_b'].shape}")


def save_bundle(
    bundle_dir: str | Path,
    manifest: dict[str, Any],
    arrays: dict[str, np.ndarray],
) -> tuple[Path, Path]:
    """Validate manifest + arrays, then save float32 weights.npz and SHA-256-sealed manifest.json."""
    out = Path(bundle_dir)
    sealed = dict(manifest)
    sealed["schema_version"] = SCHEMA_VERSION
    sealed.setdefault("weights_sha256", "0" * 64)
    feat_dim = _validate_manifest(sealed)

    w_dict = {k: np.asarray(arrays[k], dtype=np.float32) for k in REQUIRED_WEIGHT_KEYS}
    _validate_arrays(w_dict, len(sealed["geom_feature_names"]), feat_dim=feat_dim)

    out.mkdir(parents=True, exist_ok=True)
    weights_path = out / "weights.npz"
    np.savez(str(weights_path), **w_dict)
    sealed["weights_sha256"] = sha256_file(weights_path)

    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(sealed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest_path, weights_path


def load_bundle(
    bundle_dir: str | Path,
    *,
    dinov2_safetensors_path: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Load and strictly verify manifest.json + weights.npz (fail-closed)."""
    root = Path(bundle_dir)
    manifest_path = root / "manifest.json"
    weights_path = root / "weights.npz"
    if not manifest_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"Bundle incomplete in {root}: need manifest.json and weights.npz")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    feat_dim = _validate_manifest(manifest)

    actual_sha = sha256_file(weights_path)
    if actual_sha != manifest["weights_sha256"]:
        raise ValueError(
            f"weights.npz SHA-256 mismatch: expected {manifest['weights_sha256']}, got {actual_sha}"
        )

    if dinov2_safetensors_path is not None:
        d_sha = sha256_file(dinov2_safetensors_path)
        if d_sha != manifest["dinov2_safetensors_sha256"]:
            raise ValueError(
                f"dinov2 model.safetensors SHA-256 mismatch: expected "
                f"{manifest['dinov2_safetensors_sha256']}, got {d_sha}"
            )

    with np.load(str(weights_path), allow_pickle=False) as data:
        weights = {k: data[k] for k in data.files}
    _validate_arrays(weights, len(manifest["geom_feature_names"]), feat_dim=feat_dim)
    return manifest, weights
