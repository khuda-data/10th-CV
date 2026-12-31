"""Versioned artifact bundle (weights/v4/manifest.json + weights.npz) loader and saver."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = "selfie_bundle_v1"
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


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_arrays(weights: dict[str, np.ndarray], num_geom: int) -> None:
    missing = [k for k in REQUIRED_WEIGHT_KEYS if k not in weights]
    if missing:
        raise ValueError(f"weights.npz missing required keys: {missing}")
    for k in REQUIRED_WEIGHT_KEYS:
        arr = weights[k]
        if arr.dtype != np.float32:
            raise ValueError(f"weights['{k}'] must be float32, got {arr.dtype}")

    p = weights["P"]
    if p.ndim != 2 or p.shape[0] != 768 or p.shape[1] < 1:
        raise ValueError(f"weights['P'] must have shape (768, k), got {p.shape}")
    k_dim = int(p.shape[1])
    if weights["scut_w"].shape != (768,):
        raise ValueError(f"weights['scut_w'] must have shape (768,), got {weights['scut_w'].shape}")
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
    if weights["head_b"].shape != ():
        raise ValueError(f"weights['head_b'] must be scalar (), got {weights['head_b'].shape}")


def save_bundle(
    bundle_dir: str | Path,
    manifest: dict[str, Any],
    arrays: dict[str, np.ndarray],
) -> tuple[Path, Path]:
    """Save float32 weights.npz and SHA-256-sealed manifest.json into bundle_dir."""
    out = Path(bundle_dir)
    out.mkdir(parents=True, exist_ok=True)
    w_dict = {k: np.asarray(arrays[k], dtype=np.float32) for k in REQUIRED_WEIGHT_KEYS}
    num_geom = len(manifest["geom_feature_names"])
    _validate_arrays(w_dict, num_geom)

    weights_path = out / "weights.npz"
    np.savez(str(weights_path), **w_dict)

    sealed = dict(manifest)
    sealed["schema_version"] = SCHEMA_VERSION
    sealed["weights_sha256"] = sha256_file(weights_path)
    missing = [k for k in REQUIRED_MANIFEST_KEYS if k not in sealed]
    if missing:
        raise ValueError(f"manifest missing required keys: {missing}")
    if sealed["xai"]["method"] not in VALID_XAI_METHODS:
        raise ValueError(f"Invalid xai.method: {sealed['xai']['method']}")

    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(sealed, ensure_ascii=False, indent=2), encoding="utf-8")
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
    missing = [k for k in REQUIRED_MANIFEST_KEYS if k not in manifest]
    if missing:
        raise ValueError(f"manifest.json missing required keys: {missing}")
    if manifest["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema_version: {manifest['schema_version']}")
    if manifest["xai"]["method"] not in VALID_XAI_METHODS:
        raise ValueError(f"Unsupported xai.method: {manifest['xai']['method']}")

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
    _validate_arrays(weights, len(manifest["geom_feature_names"]))
    return manifest, weights
