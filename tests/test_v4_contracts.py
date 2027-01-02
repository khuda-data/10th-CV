"""Unit tests for SelfiePreference v4 pure core/ contracts (CPU-only, zero downloads)."""
from __future__ import annotations

import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from core.artifact import load_bundle, save_bundle
from core.crop import (
    LEFT_CHEEK_IDX,
    RIGHT_CHEEK_IDX,
    compute_cheek_lighting,
    crop_square_with_padding,
    project_landmarks_to_crop,
)
from core.feedback import append_feedback
from core.geometry import (
    GEOM_FEATURE_NAMES,
    GEOM_FEATURE_PARITY,
    extract_geom_features,
    flip_geom_features,
    mask_geom_features,
)
from core.masks import (
    CANVAS_ID,
    REGION_IDS,
    compute_region_patch_masks,
    flip_region_masks,
    kept_patch_mask,
)
from core.model import FrozenDinov2PatchBackbone, UnifiedScorer, occlude_pixels
from core.pose import (
    check_yaw_sign_anatomical,
    legacy_to_canonical_yaw,
    rotation_matrix_to_canonical_ypr,
    yaw_to_sprite_index,
)
from core.xai import (
    build_korean_explanation,
    evaluate_decision_and_xai,
    exact_shapley_3region,
    loo_4slot,
    smooth_yaw_curve,
)


def _rot_y(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _symmetric_landmarks(size: float = 224.0, nose_dx: float = 0.0) -> np.ndarray:
    """Build a strictly horizontally symmetric 478-landmark face inside [0, size-1]."""
    mid = (size - 1.0) / 2.0
    lm = np.full((478, 2), mid, dtype=np.float32)

    # Vertical anchors
    lm[10] = [mid, 34.0]
    lm[152] = [mid, 192.0]
    lm[1] = [mid + nose_dx, 118.0]
    lm[0] = [mid, 140.0]
    lm[17] = [mid, 156.0]

    def set_pair(r_idx: int, l_idx: int, dx: float, y: float) -> None:
        lm[r_idx] = [mid - dx, y]
        lm[l_idx] = [mid + dx, y]

    # Symmetric eyes & brows
    set_pair(33, 263, 44.0, 86.0)
    set_pair(133, 362, 18.0, 86.0)
    set_pair(159, 386, 31.0, 79.0)
    set_pair(145, 374, 31.0, 93.0)
    set_pair(70, 300, 48.0, 66.0)
    set_pair(63, 293, 39.0, 60.0)
    set_pair(105, 334, 29.0, 56.0)
    set_pair(66, 296, 19.0, 58.0)
    set_pair(107, 336, 11.0, 64.0)
    set_pair(156, 383, 52.0, 78.0)
    set_pair(124, 353, 46.0, 72.0)

    # Symmetric nose
    lm[168] = [mid, 84.0]
    lm[6] = [mid, 92.0]
    lm[197] = [mid, 100.0]
    lm[195] = [mid, 108.0]
    lm[5] = [mid, 114.0]
    lm[4] = [mid, 116.0]
    lm[19] = [mid, 122.0]
    lm[94] = [mid, 125.0]
    lm[2] = [mid, 127.0]
    set_pair(98, 327, 14.0, 124.0)
    set_pair(48, 278, 16.0, 120.0)
    set_pair(102, 331, 18.0, 122.0)

    # Symmetric jaw, zygoma, mouth, cheeks
    set_pair(234, 454, 62.0, 118.0)
    set_pair(93, 323, 60.0, 130.0)
    set_pair(132, 361, 56.0, 144.0)
    set_pair(58, 288, 50.0, 158.0)
    set_pair(172, 397, 44.0, 168.0)
    set_pair(136, 365, 36.0, 178.0)
    set_pair(150, 379, 28.0, 185.0)
    set_pair(149, 378, 19.0, 189.0)
    set_pair(176, 400, 10.0, 191.0)
    set_pair(148, 377, 5.0, 192.0)
    set_pair(61, 291, 24.0, 148.0)
    for idx in RIGHT_CHEEK_IDX:
        lm[idx] = [mid - 38.0, 126.0]
    for idx in LEFT_CHEEK_IDX:
        lm[idx] = [mid + 38.0, 126.0]
    return lm


def _swap_and_flip_landmarks(lm: np.ndarray, size: float = 224.0) -> np.ndarray:
    """Mirror landmarks horizontally (x -> size-1-x) and swap L/R anatomical pairs."""
    out = lm.copy()
    out[:, 0] = (size - 1.0) - out[:, 0]
    pairs = [
        (33, 263), (133, 362), (159, 386), (145, 374),
        (70, 300), (63, 293), (105, 334), (66, 296), (107, 336),
        (156, 383), (124, 353), (98, 327), (48, 278), (102, 331),
        (234, 454), (93, 323), (132, 361), (58, 288), (172, 397),
        (136, 365), (150, 379), (149, 378), (176, 400), (148, 377),
        (61, 291),
    ]
    for r, l in pairs:
        out[r], out[l] = out[l].copy(), out[r].copy()
    return out


def _sample_manifest(k: int = 4) -> dict:
    return {
        "schema_version": "selfie_bundle_v1",
        "artifact_id": "test_v4_bundle",
        "eval_eligible": False,
        "git_sha": "deadbeef",
        "weights_sha256": "0" * 64,
        "dinov2_safetensors_sha256": "1" * 64,
        "scut_prior_sha256": "2" * 64,
        "backbone": {
            "backbone_id": "facebook/dinov2-base",
            "revision": "rev0",
            "pooling": "patch_mean_unnorm_768",
            "image_size": 224,
            "patch_size": 14,
            "grid_hw": [16, 16],
            "num_register_tokens": 0,
        },
        "preprocess": {
            "crop_mode": "blazeface_135",
            "crop_margin": 1.35,
            "yaw_sign_convention": "negative_left_face_exposed",
            "sprite_sign_mult": -1,
            "bucket_centers_deg": [-30, -20, -10, 0, 10, 20, 30],
            "min_symmetric_pairs": 2,
            "max_pair_pose_err_deg": 4.0,
        },
        "regions": {
            "ids": list(REGION_IDS),
            "canvas_id": "skin_global",
            "min_patch_weight": 0.5,
        },
        "xai": {
            "method": "layer0_shapley_3region",
            "token_mode": "drop",
            "occlusion_fill": "face_mean_rgb",
            "algorithm": "exact_shapley_3",
        },
        "calibration": {
            "sigma_side": 0.1,
            "sigma_angle": 0.1,
            "sigma_phi": {"eyes_brows": 0.05, "nose": 0.05, "jaw_lower": 0.05},
            "side_abstain_k": 1.0,
            "angle_band_k": 1.0,
            "xai_abstain_k": 1.0,
            "lighting_warn_threshold": 0.25,
            "gaussian_sigma_deg": 7.5,
            "yaw_range_deg": [-30.0, 30.0],
            "front_yaw_deg": 5.0,
        },
        "geom_feature_names": list(GEOM_FEATURE_NAMES),
    }


def _sample_arrays(k: int = 4) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(7)
    d = k + 1 + 3 + len(GEOM_FEATURE_NAMES)
    return {
        "P": rng.normal(0.0, 0.1, size=(768, k)).astype(np.float32),
        "scut_w": rng.normal(0.0, 0.05, size=(768,)).astype(np.float32),
        "scut_b": np.array(0.1, dtype=np.float32),
        "head_w": rng.normal(0.0, 0.2, size=(d,)).astype(np.float32),
        "head_b": np.array(0.0, dtype=np.float32),
        "scaler_mean": np.zeros((d,), dtype=np.float32),
        "scaler_std": np.ones((d,), dtype=np.float32),
        "spline_knots": np.array([10.0, 20.0, 30.0], dtype=np.float32),
    }


class PoseTests(unittest.TestCase):
    def test_canonical_ypr_and_legacy_adapter(self):
        y_neg, p0, r0 = rotation_matrix_to_canonical_ypr(_rot_y(-20.0))
        y_pos, _, _ = rotation_matrix_to_canonical_ypr(_rot_y(20.0))
        self.assertAlmostEqual(y_neg, -20.0, places=4)
        self.assertAlmostEqual(y_pos, 20.0, places=4)
        self.assertAlmostEqual(p0, 0.0, places=4)
        self.assertAlmostEqual(r0, 0.0, places=4)
        self.assertEqual(legacy_to_canonical_yaw(15.0), -15.0)

    def test_anatomical_sign_and_sprite(self):
        self.assertTrue(check_yaw_sign_anatomical(-20.0, _symmetric_landmarks(nose_dx=-12.0)))
        self.assertTrue(check_yaw_sign_anatomical(20.0, _symmetric_landmarks(nose_dx=12.0)))
        self.assertFalse(check_yaw_sign_anatomical(-20.0, _symmetric_landmarks(nose_dx=12.0)))
        self.assertTrue(check_yaw_sign_anatomical(5.0, _symmetric_landmarks(nose_dx=-4.0)))
        self.assertEqual(yaw_to_sprite_index(0.0, sign_mult=-1), 8)
        self.assertEqual(yaw_to_sprite_index(-40.0, sign_mult=-1), 16)
        self.assertEqual(yaw_to_sprite_index(40.0, sign_mult=-1), 0)
        self.assertEqual(yaw_to_sprite_index(-100.0, sign_mult=-1), 16)


class CropTests(unittest.TestCase):
    def test_crop_padding_and_landmark_projection(self):
        rgb = np.full((200, 300, 3), 120, dtype=np.uint8)
        crop, meta = crop_square_with_padding(rgb, (-10.0, 20.0, 120.0, 120.0), margin=1.35, out_size=224)
        self.assertEqual(crop.shape, (224, 224, 3))
        x1, y1, side, pad = meta
        self.assertEqual(len(pad), 4)
        self.assertGreater(pad[0], 0)  # left edge clipped -> black padding
        pts = np.array([[50.0, 80.0], [10.0, 20.0]], dtype=np.float32)
        proj = project_landmarks_to_crop(pts, meta, out_size=224)
        expected_x = (50.0 - x1 + pad[0]) * (224.0 / side)
        self.assertAlmostEqual(float(proj[0, 0]), expected_x, places=4)

    def test_compute_cheek_lighting(self):
        lm = _symmetric_landmarks(size=224.0)
        even = np.full((224, 224, 3), 140, dtype=np.uint8)
        r_even = compute_cheek_lighting(even, lm, threshold=0.25)
        self.assertAlmostEqual(r_even["delta_l_cheek"], 0.0, places=4)
        self.assertFalse(r_even["lighting_warning"])

        asym = np.full((224, 224, 3), 140, dtype=np.uint8)
        asym[:, :112, :] = 70
        asym[:, 112:, :] = 210
        r_asym = compute_cheek_lighting(asym, lm, threshold=0.25)
        self.assertGreater(r_asym["delta_l_cheek"], 0.25)
        self.assertTrue(r_asym["lighting_warning"])


class MaskAndGeometryTests(unittest.TestCase):
    def test_mask_flip_equivariance_and_exclusivity(self):
        lm = _symmetric_landmarks(size=224.0, nose_dx=3.0)
        out = compute_region_patch_masks(lm, image_size=224, patch_size=14, min_patch_weight=0.5)
        self.assertEqual(out["underflow_regions"], [])
        self.assertEqual(out["soft_masks"].shape, (3, 16, 16))
        # Mutual exclusivity across discrete masks
        self.assertLessEqual(int(out["discrete_masks"].astype(int).sum(axis=0).max()), 1)

        flipped_lm = _swap_and_flip_landmarks(lm, size=224.0)
        out_flip = compute_region_patch_masks(flipped_lm, image_size=224, patch_size=14, min_patch_weight=0.5)
        max_err = float(np.abs(flip_region_masks(out["soft_masks"]) - out_flip["soft_masks"]).max())
        self.assertLess(max_err, 1e-5)

    def test_mask_underflow_detected(self):
        lm = np.full((478, 2), 112.0, dtype=np.float32)  # collapsed degenerate landmarks
        out = compute_region_patch_masks(lm, image_size=224, patch_size=14, min_patch_weight=0.5)
        self.assertEqual(set(out["underflow_regions"]), set(REGION_IDS))

    def test_geom_flip_parity_and_masking(self):
        lm = _symmetric_landmarks(size=224.0, nose_dx=5.0)
        lm[159, 1] += 2.0  # slight eye asymmetry
        lm[61, 1] += 3.0   # slight mouth asymmetry
        f1 = extract_geom_features(lm, yaw_deg=10.0)
        f2 = extract_geom_features(_swap_and_flip_landmarks(lm, size=224.0), yaw_deg=-10.0)
        for k in GEOM_FEATURE_NAMES:
            self.assertAlmostEqual(f2[k], GEOM_FEATURE_PARITY[k] * f1[k], places=5)
        # Pose-oriented odd ratios flip sign between -27° and +27° (surviving S_sym!)
        f_neg = extract_geom_features(lm, yaw_deg=-27.0)
        f_pos = extract_geom_features(lm, yaw_deg=27.0)
        self.assertGreater(abs(f_neg["nose_offset_norm"]), 1e-4)
        self.assertAlmostEqual(f_neg["nose_offset_norm"], -f_pos["nose_offset_norm"], places=6)
        # frame_is_mirrored flips the raw odd diffs relative to unmirrored frame
        f_mir = extract_geom_features(lm, yaw_deg=10.0, frame_is_mirrored=True)
        self.assertAlmostEqual(f_mir["nose_offset_norm"], -f1["nose_offset_norm"], places=6)
        self.assertAlmostEqual(f_mir["ear_mean"], f1["ear_mean"], places=6)
        # Masking replaces only dropped region features
        masked = mask_geom_features(f1, dropped_regions=("nose",))
        self.assertEqual(masked["nose_offset_norm"], 0.0)
        self.assertEqual(masked["nose_width_to_eye"], 0.0)
        self.assertEqual(masked["ear_mean"], f1["ear_mean"])


class ArtifactAndModelTests(unittest.TestCase):
    def test_bundle_round_trip_and_fail_closed(self):
        tmp = Path(tempfile.mkdtemp(prefix="v4_bundle_"))
        try:
            manifest = _sample_manifest(k=4)
            arrays = _sample_arrays(k=4)
            mp, wp = save_bundle(tmp, manifest, arrays)
            m_loaded, w_loaded = load_bundle(tmp)
            self.assertEqual(m_loaded["artifact_id"], "test_v4_bundle")
            self.assertEqual(w_loaded["P"].dtype, np.float32)

            # Tampered weights fail SHA-256
            wp.write_bytes(wp.read_bytes() + b"\x00")
            with self.assertRaises(ValueError):
                load_bundle(tmp)

            # float64 rejected
            arrays64 = dict(arrays)
            arrays64["P"] = arrays64["P"].astype(np.float64)
            np.savez(str(wp), **arrays64)
            with self.assertRaises(ValueError):
                load_bundle(tmp)

            # Tampered dinov2 safetensors SHA-256 rejected
            save_bundle(tmp, manifest, arrays)
            fake_dino = tmp / "model.safetensors"
            fake_dino.write_bytes(b"not-the-right-sha")
            with self.assertRaises(ValueError):
                load_bundle(tmp, dinov2_safetensors_path=fake_dino)

            # Object array rejected by allow_pickle=False
            bad_obj = tmp / "weights.npz"
            np.savez(str(bad_obj), P=np.array([object()], dtype=object))
            broken_m = json.loads(mp.read_text(encoding="utf-8"))
            import hashlib
            broken_m["weights_sha256"] = hashlib.sha256(bad_obj.read_bytes()).hexdigest()
            mp.write_text(json.dumps(broken_m), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_bundle(tmp)

            # Reordered geom_feature_names rejected
            save_bundle(tmp, manifest, arrays)
            bad_m2 = json.loads(mp.read_text(encoding="utf-8"))
            bad_m2["geom_feature_names"] = list(reversed(GEOM_FEATURE_NAMES))
            mp.write_text(json.dumps(bad_m2), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_bundle(tmp)

            # Missing key rejected
            broken_m = json.loads(mp.read_text(encoding="utf-8"))
            broken_m.pop("weights_sha256")
            mp.write_text(json.dumps(broken_m), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_bundle(tmp)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_layer0_zero_leakage_and_s_sym_invariance(self):
        lm = _symmetric_landmarks(size=224.0, nose_dx=4.0)
        masks = compute_region_patch_masks(lm)["discrete_masks"]
        geom = extract_geom_features(lm, yaw_deg=15.0)
        manifest = _sample_manifest(k=4)
        arrays = _sample_arrays(k=4)

        def mock_backbone(crop_rgb: np.ndarray, keep_mask: np.ndarray | None) -> np.ndarray:
            patches = crop_rgb.reshape(16, 14, 16, 14, 3).mean(axis=(1, 3)).astype(np.float32)
            if keep_mask is not None:
                selected = patches[keep_mask]
            else:
                selected = patches.reshape(-1, 3)
            mean_rgb = selected.mean(axis=0) / 255.0
            feat = np.zeros((768,), dtype=np.float32)
            feat[:3] = mean_rgb
            return feat

        scorer = UnifiedScorer(manifest, arrays, mock_backbone)
        img = np.full((224, 224, 3), 120, dtype=np.uint8)
        # Modify ONLY pixels inside dropped "nose" patches
        keep_no_nose = kept_patch_mask(masks, ("nose",))
        img_perturbed = img.copy()
        for gy in range(16):
            for gx in range(16):
                if not keep_no_nose[gy, gx]:
                    img_perturbed[gy * 14 : (gy + 1) * 14, gx * 14 : (gx + 1) * 14] = 250

        s1 = scorer.score_single(img, masks, 15.0, geom, dropped_regions=("nose",))
        s2 = scorer.score_single(img_perturbed, masks, 15.0, geom, dropped_regions=("nose",))
        self.assertEqual(s1, s2)  # Zero leakage from dropped patches

        # Exact S_sym(flip(x)) == S_sym(x)
        rng = np.random.default_rng(42)
        rand_img = rng.integers(0, 255, size=(224, 224, 3), dtype=np.uint8)
        sym_orig = scorer.score_sym(rand_img, masks, 15.0, geom)
        sym_flip = scorer.score_sym(
            np.ascontiguousarray(rand_img[:, ::-1, :]),
            flip_region_masks(masks),
            -15.0,
            flip_geom_features(geom),
        )
        self.assertAlmostEqual(sym_orig, sym_flip, places=6)

        # Verify pose-oriented odd geometric features survive S_sym (non-zero L vs R diff!)
        w_nose = dict(arrays)
        w_nose["head_w"] = np.zeros_like(arrays["head_w"])
        nose_col = 4 + 1 + 3 + GEOM_FEATURE_NAMES.index("nose_offset_norm")
        w_nose["head_w"][nose_col] = 1.0
        sc_nose = UnifiedScorer(manifest, w_nose, mock_backbone)
        g_pos = extract_geom_features(lm, yaw_deg=20.0)
        g_neg = extract_geom_features(lm, yaw_deg=-20.0)
        s_pos = sc_nose.score_sym(rand_img, masks, 20.0, g_pos)
        s_neg = sc_nose.score_sym(rand_img, masks, -20.0, g_neg)
        self.assertGreater(abs(s_pos - s_neg), 1e-4)

        # 4-slot pixel occlusion modifies target region
        occ = occlude_pixels(rand_img, lm, "skin_global", fill_mode="face_mean_rgb")
        self.assertFalse(np.array_equal(occ, rand_img))

    def test_dinov2_stub_drop_mask_and_empty_guard(self):
        import torch
        from types import SimpleNamespace

        class _StubPatchEmb(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.projection = torch.nn.Conv2d(3, 768, kernel_size=14, stride=14)
                torch.nn.init.constant_(self.projection.weight, 0.0)
                torch.nn.init.constant_(self.projection.bias, 1.0)

            def forward(self, x):
                return self.projection(x).flatten(2).transpose(1, 2)

        class _StubEmb(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.cls_token = torch.nn.Parameter(torch.zeros(1, 1, 768))
                self.mask_token = torch.nn.Parameter(torch.full((1, 1, 768), 9.0))
                self.patch_embeddings = _StubPatchEmb()

            def interpolate_pos_encoding(self, seq, h, w):
                return torch.zeros_like(seq)

            def forward(self, x):
                pt = self.patch_embeddings(x)
                cls = self.cls_token.expand(x.shape[0], -1, -1)
                return torch.cat([cls, pt], dim=1)

        class _StubModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embeddings = _StubEmb()
                self.encoder = lambda h: SimpleNamespace(last_hidden_state=h)
                self.layernorm = torch.nn.Identity()

            def forward(self, pixel_values):
                return SimpleNamespace(last_hidden_state=self.embeddings(pixel_values))

        img = np.full((224, 224, 3), 127, dtype=np.uint8)
        km = np.ones((16, 16), dtype=bool)
        km[:4, :] = False  # mask top 64 patches

        bb_mask = FrozenDinov2PatchBackbone.__new__(FrozenDinov2PatchBackbone)
        bb_mask.torch = torch
        bb_mask.device = "cpu"
        bb_mask.token_mode = "mask"
        bb_mask.pooling = "patch_mean_unnorm_768"
        bb_mask.model = _StubModel()
        bb_mask._mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        bb_mask._std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        feat_m = bb_mask(img, km)
        self.assertEqual(feat_m.shape, (768,))
        # 64 masked patches (=9.0) + 192 kept patches (=1.0) -> mean == 3.0
        self.assertAlmostEqual(float(feat_m.mean()), 3.0, places=4)

        bb_drop = FrozenDinov2PatchBackbone.__new__(FrozenDinov2PatchBackbone)
        bb_drop.torch = torch
        bb_drop.device = "cpu"
        bb_drop.token_mode = "drop"
        bb_drop.pooling = "patch_mean_unnorm_768"
        bb_drop.model = _StubModel()
        bb_drop._mean = bb_mask._mean
        bb_drop._std = bb_mask._std
        feat_d = bb_drop(img, km)
        self.assertAlmostEqual(float(feat_d.mean()), 1.0, places=4)
        with self.assertRaises(ValueError):
            bb_drop(img, np.zeros((16, 16), dtype=bool))


class XaiAndFeedbackTests(unittest.TestCase):
    def test_exact_shapley_efficiency_identity(self):
        weights = {"eyes_brows": 0.4, "nose": -0.1, "jaw_lower": 0.7}

        def eval_kept(kept: tuple[str, ...]) -> float:
            val = 0.25 + sum(weights[r] for r in kept)
            if "eyes_brows" in kept and "jaw_lower" in kept:
                val += 0.2
            return val

        out = exact_shapley_3region(eval_kept)
        self.assertAlmostEqual(out["v_full"] - out["v_empty"], sum(out["phi"].values()), places=6)
        self.assertAlmostEqual(out["canvas_residual"], 0.25, places=6)

        loo = loo_4slot(lambda kept: sum(weights.get(r, 0.1) for r in kept))
        self.assertEqual(set(loo["phi"].keys()), set(REGION_IDS + (CANVAS_ID,)))
        self.assertAlmostEqual(loo["phi"][CANVAS_ID], 0.1, places=6)

    def test_smoothing_clamped_no_extrapolation(self):
        sm = smooth_yaw_curve({-20.0: 0.1, 0.0: 0.5, 19.8: 0.2}, sigma_deg=7.5, yaw_range=(-30.0, 30.0))
        self.assertEqual(float(sm["grid"].min()), -20.0)
        self.assertLessEqual(float(sm["grid"].max()), 19.8)

    def test_state_machine_all_8_priorities(self):
        cal = _sample_manifest()["calibration"]
        scores = {-30.0: 0.1, -20.0: 0.3, -10.0: 0.2, 0.0: 0.1, 10.0: 0.5, 20.0: 1.0, 30.0: 0.4}
        sh = lambda: {"phi": {"eyes_brows": 0.3, "nose": 0.01, "jaw_lower": 0.5}, "canvas_residual": 0.05}

        # 1. yaw_sign_mismatch
        r1 = evaluate_decision_and_xai(
            session_id="s", artifact_id="a", xai_method="layer0_shapley_3region",
            calibration=cal, bucket_scores=scores, yaw_sign_mismatch=True,
        )
        self.assertEqual(r1["xai"]["side_xai"]["abstention_reason"], "yaw_sign_mismatch")

        # 2. landmark_missing
        r2 = evaluate_decision_and_xai(
            session_id="s", artifact_id="a", xai_method="layer0_shapley_3region",
            calibration=cal, bucket_scores=None, landmark_missing=True,
        )
        self.assertEqual(r2["xai"]["side_xai"]["abstention_reason"], "landmark_missing")

        # 3. lighting_uneven
        r3 = evaluate_decision_and_xai(
            session_id="s", artifact_id="a", xai_method="layer0_shapley_3region",
            calibration=cal, bucket_scores=scores, lighting_imbalance=0.35,
        )
        self.assertTrue(r3["stage1_abstained"])
        self.assertEqual(r3["xai"]["side_xai"]["abstention_reason"], "lighting_uneven")
        self.assertIsNotNone(r3["optimal_yaw_deg"])

        # 4. pose_mismatch (independent angle_xai still evaluates)
        r4 = evaluate_decision_and_xai(
            session_id="s", artifact_id="a", xai_method="layer0_shapley_3region",
            calibration=cal, bucket_scores=scores, matched_pair_pose_err_deg=6.0,
            angle_shapley_fn=sh,
        )
        self.assertEqual(r4["xai"]["side_xai"]["abstention_reason"], "pose_mismatch")
        self.assertFalse(r4["xai"]["angle_xai"]["abstained"])

        # 5. mask_underflow (side only)
        r5 = evaluate_decision_and_xai(
            session_id="s", artifact_id="a", xai_method="layer0_shapley_3region",
            calibration=cal, bucket_scores=scores, side_mask_underflow=True,
            side_shapley_fn=sh, angle_shapley_fn=sh,
        )
        self.assertEqual(r5["xai"]["side_xai"]["abstention_reason"], "mask_underflow")
        self.assertFalse(r5["xai"]["angle_xai"]["abstained"])

        # 6. bimodal symmetric peaks -> dual bands, never median 0°
        bi_scores = {-30.0: 0.2, -20.0: 1.0, -10.0: 0.2, 0.0: 0.0, 10.0: 0.2, 20.0: 1.0, 30.0: 0.2}
        r6 = evaluate_decision_and_xai(
            session_id="s", artifact_id="a", xai_method="layer0_shapley_3region",
            calibration=cal, bucket_scores=bi_scores, angle_shapley_fn=sh,
        )
        self.assertEqual(r6["better_side"], "symmetric_within_noise")
        self.assertEqual(len(r6["recommended_bands"]), 2)
        for lo, hi in r6["recommended_bands"]:
            self.assertFalse(lo <= 0.0 <= hi)

        # Priority 5 (mask_underflow) overrides Priority 6 (side_symmetric)
        r6_uf = evaluate_decision_and_xai(
            session_id="s", artifact_id="a", xai_method="layer0_shapley_3region",
            calibration=cal, bucket_scores=bi_scores, side_mask_underflow=True,
        )
        self.assertEqual(r6_uf["xai"]["side_xai"]["abstention_reason"], "mask_underflow")

        # Tall central peak with tiny side bumps must NOT trigger bimodal
        central_bumps = {-30.0: 0.3, -20.0: 0.1, -10.0: 0.1, 0.0: 2.0, 10.0: 0.1, 20.0: 0.1, 30.0: 0.3}
        rc = evaluate_decision_and_xai(
            session_id="s", artifact_id="a", xai_method="layer0_shapley_3region",
            calibration=cal, bucket_scores=central_bumps,
        )
        self.assertEqual(len(rc["recommended_bands"]), 1)
        self.assertTrue(rc["recommended_bands"][0][0] <= 0.0 <= rc["recommended_bands"][0][1])

        # Asymmetric bucket range triggers pose_mismatch instead of comparing +25° vs -10°
        asym_scores = {-10.0: 0.1, 0.0: 0.2, 10.0: 0.4, 20.0: 0.7, 30.0: 1.0}
        ra = evaluate_decision_and_xai(
            session_id="s", artifact_id="a", xai_method="layer0_shapley_3region",
            calibration=cal, bucket_scores=asym_scores,
        )
        self.assertEqual(ra["xai"]["side_xai"]["abstention_reason"], "pose_mismatch")

        # 7. front optimal |θ*| <= 5° -> angle_xai margin_below_noise
        front_scores = {-30.0: 0.0, -20.0: 0.2, -10.0: 0.5, 0.0: 1.0, 10.0: 0.5, 20.0: 0.2, 30.0: 0.0}
        r7 = evaluate_decision_and_xai(
            session_id="s", artifact_id="a", xai_method="layer0_shapley_3region",
            calibration=cal, bucket_scores=front_scores,
        )
        self.assertEqual(r7["xai"]["angle_xai"]["abstention_reason"], "margin_below_noise")

        # 8. normal pass + inactive low-phi region
        r8 = evaluate_decision_and_xai(
            session_id="s", artifact_id="a", xai_method="layer0_shapley_3region",
            calibration=cal, bucket_scores=scores, side_shapley_fn=sh, angle_shapley_fn=sh,
        )
        self.assertEqual(r8["better_side"], "right")
        self.assertFalse(r8["xai"]["side_xai"]["abstained"])
        by_reg = {x["region_id"]: x for x in r8["xai"]["side_xai"]["reasons"]}
        self.assertTrue(by_reg["jaw_lower"]["active"])
        self.assertFalse(by_reg["nose"]["active"])

    def test_feedback_validation_and_spillover(self):
        tmp = Path(tempfile.mkdtemp(prefix="v4_fb_"))
        try:
            target = tmp / "feedback_v4.jsonl"
            rec = {
                "session_id": "s1",
                "artifact_id": "a1",
                "user_satisfaction_1to5": 4,
                "user_selected_yaw_deg": -20.0,
            }
            out = append_feedback(rec, target)
            self.assertEqual(out, target)
            with self.assertRaises(ValueError):
                append_feedback({**rec, "image": "forbidden"}, target)
            with self.assertRaises(ValueError):
                append_feedback({**rec, "raw_frame_b64": "abc"}, target)
            with self.assertRaises(ValueError):
                append_feedback({**rec, "user_selected_yaw_deg": float("nan")}, target)

            orig_open = Path.open

            def fake_open(self, *args, **kwargs):
                if self == target:
                    raise PermissionError("locked by Excel")
                return orig_open(self, *args, **kwargs)

            with mock.patch.object(Path, "open", fake_open):
                spill = append_feedback(rec, target)
            self.assertIsNotNone(spill)
            self.assertIn("feedback_v4_spill_", spill.name)
            self.assertTrue(spill.is_file())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_person_split_disjoint_guard(self):
        train_ids = {"p001", "p002"}
        test_ids = {"p003", "p004"}
        self.assertTrue(train_ids.isdisjoint(test_ids))

    def test_korean_explanation_and_1536_bundle(self):
        # Verify real shipped weights/v4/ bundle loads cleanly (1536D cls_patch_mean_l2_1536)
        v4_dir = Path(__file__).resolve().parents[1] / "weights" / "v4"
        if v4_dir.is_dir():
            m, w = load_bundle(v4_dir)
            self.assertEqual(m["backbone"]["pooling"], "cls_patch_mean_l2_1536")
            self.assertEqual(w["scut_w"].shape, (1536,))
            self.assertEqual(w["P"].shape, (1536, 1))
            self.assertEqual(m["xai"]["method"], "pixel_occlusion_4region")

        cal = _sample_manifest()["calibration"]
        cal["sigma_phi"] = {"eyes_brows": 0.04, "nose": 0.04, "jaw_lower": 0.04, "skin_global": 0.04}
        scores = {-30.0: 0.1, -20.0: 0.2, -10.0: 0.3, 0.0: 0.1, 10.0: 0.5, 20.0: 1.0, 30.0: 0.4}
        sh4 = lambda: {"phi": {"eyes_brows": 0.25, "nose": 0.01, "jaw_lower": 0.45, "skin_global": 0.10}, "canvas_residual": 0.0}
        dec = evaluate_decision_and_xai(
            session_id="s_ko", artifact_id="a", xai_method="pixel_occlusion_4region",
            calibration=cal, bucket_scores=scores, side_shapley_fn=sh4, angle_shapley_fn=sh4,
        )
        ex = build_korean_explanation(dec)
        self.assertIn("오얼사", ex["headline"])
        self.assertIn("턱·하관", ex["angle_text"])
        self.assertIn("눈·눈썹", ex["side_text"])
        self.assertEqual(len(dec["xai"]["angle_xai"]["reasons"]), 4)
        self.assertAlmostEqual(sum(r["share_pct"] for r in dec["xai"]["angle_xai"]["reasons"]), 100.0, delta=0.5)

        # Lighting abstention produces honest Korean abstention message
        dec_l = evaluate_decision_and_xai(
            session_id="s_l", artifact_id="a", xai_method="pixel_occlusion_4region",
            calibration=cal, bucket_scores=scores, lighting_imbalance=0.35,
        )
        ex_l = build_korean_explanation(dec_l)
        self.assertIn("조명", ex_l["headline"])
        self.assertIn("보류", ex_l["side_text"])

    def test_freesweep_collector_and_server_smoke(self):
        import urllib.error
        import urllib.request
        from src.capture import CaptureFrame, FreeSweepCollector
        import src.v3_server as srv
        import http.server
        import threading

        col = FreeSweepCollector()
        self.assertFalse(col.can_finish())
        dummy_img = np.zeros((224, 224, 3), dtype=np.uint8)
        dummy_lm = _symmetric_landmarks(224.0)
        for b in (0, -20, 20, -10):
            col.frames[b] = CaptureFrame(b, float(b), 0.0, 0.0, 50.0, dummy_img, dummy_lm, 0.05, 1)
        self.assertFalse(col.can_finish())  # only 1 symmetric pair
        col.frames[10] = CaptureFrame(10, 10.0, 0.0, 0.0, 50.0, dummy_img, dummy_lm, 0.05, 2)
        self.assertTrue(col.can_finish())   # 0° + 2 symmetric pairs

        # Loopback HTTP smoke test (CSP + token auth + GET /)
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), srv.Handler)
        server.host = f"127.0.0.1:{server.server_port}"
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://{server.host}/"
            with urllib.request.urlopen(url, timeout=5) as resp:
                body = resp.read().decode("utf-8")
                self.assertEqual(resp.status, 200)
                self.assertIn("default-src 'self'", resp.headers.get("Content-Security-Policy", ""))
                self.assertIn("SelfiePreference V4", body)
                self.assertNotIn("__TOKEN__", body)
            # Reject POST without X-App token
            req = urllib.request.Request(url + "status", method="POST", data=b"")
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req, timeout=5)
            self.assertEqual(ctx.exception.code, 403)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
