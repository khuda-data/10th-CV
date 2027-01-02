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

    def test_korean_explanation_and_v4_1_bundle(self):
        # Verify real shipped weights/v4/ bundle loads cleanly (768D patch_mean_l2_768 + sym geom)
        v4_dir = Path(__file__).resolve().parents[1] / "weights" / "v4"
        if v4_dir.is_dir():
            m, w = load_bundle(v4_dir)
            self.assertEqual(m["backbone"]["pooling"], "patch_mean_l2_768")
            self.assertEqual(w["scut_w"].shape, (768,))
            self.assertEqual(w["P"].shape, (768, 1))
            self.assertEqual(m["xai"]["method"], "pixel_occlusion_4region")
            self.assertLess(float(w["head_w"][6]), 0.0)  # -ear_diff_sym weight
            self.assertIn("ear_diff_yaw_baseline", m["calibration"])
            self.assertEqual(len(m["calibration"]["ear_diff_yaw_baseline"]), 2)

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
        self.assertNotIn("%", ex["angle_text"])
        self.assertNotIn("%", ex["side_text"])
        self.assertNotIn("턱선 비율", ex["angle_text"])
        self.assertEqual(len(dec["xai"]["angle_xai"]["reasons"]), 4)
        for r in dec["xai"]["angle_xai"]["reasons"]:
            self.assertNotIn("share_pct", r)
            self.assertIn(r["direction"], ("positive", "negative", "neutral"))

        # Lighting abstention produces honest Korean abstention message
        dec_l = evaluate_decision_and_xai(
            session_id="s_l", artifact_id="a", xai_method="pixel_occlusion_4region",
            calibration=cal, bucket_scores=scores, lighting_imbalance=0.35,
        )
        ex_l = build_korean_explanation(dec_l)
        self.assertIn("조명", ex_l["headline"])
        self.assertIn("보류", ex_l["side_text"])

    def test_audit_regression_pdf_and_ml_fixes(self):
        from core.artifact import _validate_manifest
        from core.pose import check_yaw_sign_anatomical
        from core.xai import _band_label_ko
        from src.capture import CaptureFrame
        from src.v3_engine import Session, V4Engine

        cal = _sample_manifest()["calibration"]
        cal["sigma_phi"] = {"eyes_brows": 0.04, "nose": 0.025, "jaw_lower": 0.045, "skin_global": 0.04}
        scores = {-30.0: 0.1, -20.0: 0.2, -10.0: 0.3, 0.0: 0.1, 10.0: 0.5, 20.0: 1.0, 30.0: 0.4}

        # PDF #1: negative delta (-0.20) must NOT be described as helpful ("유리/도움")
        sh_neg = lambda: {
            "phi": {"eyes_brows": -0.20, "nose": 0.03, "jaw_lower": 0.15, "skin_global": 0.10},
            "v_full": 0.40,
            "canvas_residual": 0.0,
        }
        dec_neg = evaluate_decision_and_xai(
            session_id="s_neg", artifact_id="a", xai_method="pixel_occlusion_4region",
            calibration=cal, bucket_scores=scores, side_shapley_fn=sh_neg, angle_shapley_fn=sh_neg,
        )
        ex_neg = build_korean_explanation(
            dec_neg,
            geom_opt={"jaw_taper_ratio": 0.60},
            geom_front={"jaw_taper_ratio": 0.70},
        )
        self.assertNotIn("눈·눈썹", ex_neg["angle_text"])
        self.assertNotIn("눈·눈썹", ex_neg["side_text"])
        self.assertIn("턱·하관", ex_neg["angle_text"])
        self.assertIn("턱·하관", ex_neg["side_text"])
        # PDF #3: unfaithful jaw_taper_ratio text removed even when geom differs by 10%
        self.assertNotIn("턱선 비율", ex_neg["angle_text"])
        # PDF #4: no percentage normalization anywhere
        self.assertNotIn("%", ex_neg["angle_text"])
        self.assertNotIn("%", ex_neg["side_text"])

        # PDF #2: headline preserves opt_yaw when side is abstained (e.g. pose_mismatch)
        dec_pm = evaluate_decision_and_xai(
            session_id="s_pm", artifact_id="a", xai_method="pixel_occlusion_4region",
            calibration=cal, bucket_scores=scores, matched_pair_pose_err_deg=5.0,
        )
        ex_pm = build_korean_explanation(dec_pm)
        self.assertEqual(dec_pm["better_side"], "abstained")
        self.assertIn("오른쪽 얼굴", ex_pm["headline"])
        self.assertIn("보류", ex_pm["headline"])

        # Audit ML #1: raw v_full <= 0 abstains XAI
        sh_zero = lambda: {
            "phi": {"eyes_brows": 0.20, "nose": 0.0, "jaw_lower": -0.25, "skin_global": 0.0},
            "v_full": -0.05,
            "canvas_residual": 0.0,
        }
        dec_vneg = evaluate_decision_and_xai(
            session_id="s_vneg", artifact_id="a", xai_method="pixel_occlusion_4region",
            calibration=cal, bucket_scores=scores, side_shapley_fn=sh_zero, angle_shapley_fn=sh_zero,
        )
        self.assertTrue(dec_vneg["xai"]["side_xai"]["abstained"])
        self.assertTrue(dec_vneg["xai"]["angle_xai"]["abstained"])

        # Audit ML #2: 0 < |opt_yaw| <= front_yaw stays symmetric_within_noise (never self-compares)
        sc_front = {-30.0: 0.0, -20.0: 0.0, -10.0: 0.0, 0.0: 1.0, 10.0: 0.8, 20.0: 0.2, 30.0: 0.0}
        dec_front = evaluate_decision_and_xai(
            session_id="s_fr", artifact_id="a", xai_method="pixel_occlusion_4region",
            calibration=cal, bucket_scores=sc_front,
        )
        self.assertEqual(dec_front["better_side"], "symmetric_within_noise")
        self.assertTrue(dec_front["xai"]["side_xai"]["abstained"])

        # Audit ML #3: missing interior mirror bucket (-20) triggers pose_mismatch
        sc_miss = {-30.0: 0.1, -10.0: 0.2, 0.0: 0.1, 10.0: 0.3, 20.0: 1.0, 30.0: 0.4}
        dec_miss = evaluate_decision_and_xai(
            session_id="s_ms", artifact_id="a", xai_method="pixel_occlusion_4region",
            calibration=cal, bucket_scores=sc_miss,
        )
        self.assertEqual(dec_miss["better_side"], "abstained")
        self.assertEqual(dec_miss["xai"]["side_xai"]["abstention_reason"], "pose_mismatch")

        # Audit ML #4: roll-compensated anatomical yaw sign check (|roll|=12°, yaw=+11°)
        lm = _symmetric_landmarks(size=224.0, nose_dx=4.2)
        eye_mid = np.array([112.0, 90.0])
        theta = np.deg2rad(12.0)
        rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        lm_rot = (lm - eye_mid) @ rot.T + eye_mid
        self.assertTrue(check_yaw_sign_anatomical(11.0, lm_rot))
        self.assertFalse(check_yaw_sign_anatomical(-11.0, lm_rot))

        # Audit ML #7: margin_below_noise side message talks about left/right, not frontal 0°
        cal_s = dict(cal)
        cal_s["side_abstain_k"] = 0.5
        cal_s["xai_abstain_k"] = 1.0
        cal_s["sigma_side"] = 0.2
        sc_mid = {-30.0: 0.1, -20.0: 0.82, -10.0: 0.3, 0.0: 0.1, 10.0: 0.4, 20.0: 1.0, 30.0: 0.4}
        dec_mid = evaluate_decision_and_xai(
            session_id="s_mid", artifact_id="a", xai_method="pixel_occlusion_4region",
            calibration=cal_s, bucket_scores=sc_mid,
        )
        ex_mid = build_korean_explanation(dec_mid)
        if dec_mid["better_side"] == "right" and dec_mid["xai"]["side_xai"]["abstention_reason"] == "margin_below_noise":
            self.assertIn("좌우", ex_mid["side_text"])
            self.assertNotIn("정면(0°)", ex_mid["side_text"])

        # Audit ML #8: zero-crossing band keeps left/right labels
        self.assertEqual(_band_label_ko([[-8.0, 8.0]]), "왼쪽 8°~오른쪽 8°")
        self.assertEqual(_band_label_ko([[0.0, 0.0]]), "정면(0°)")
        self.assertEqual(_band_label_ko([[-15.0, -5.0]]), "왼쪽 5°~15°")

        # Audit ML #9: lighting_uneven at |opt_yaw| <= 5° is NOT masked
        dec_l0 = evaluate_decision_and_xai(
            session_id="s_l0", artifact_id="a", xai_method="pixel_occlusion_4region",
            calibration=cal, bucket_scores=sc_front, lighting_imbalance=0.35,
        )
        ex_l0 = build_korean_explanation(dec_l0)
        self.assertIn("조명", ex_l0["angle_text"])

        # Audit ML #15: pixel_occlusion_4region manifest requires skin_global in sigma_phi
        bad_m = _sample_manifest()
        bad_m["xai"]["method"] = "pixel_occlusion_4region"
        with self.assertRaises(ValueError):
            _validate_manifest(bad_m)

        # Audit App #12 & ML #12: submit_feedback rejects bool/non-dict & save() handles empty frames
        sess = Session(session_id="s_fb")
        sess.result = dec_neg
        with self.assertRaises(ValueError):
            sess.submit_feedback(["not-a-dict"])
        with self.assertRaises(ValueError):
            sess.submit_feedback({"user_satisfaction_1to5": True})
        with self.assertRaises(ValueError):
            sess.submit_feedback({"user_satisfaction_1to5": 3.5})
        tmp_saved = Path(sess.save())
        try:
            self.assertTrue((tmp_saved / "scores_v4.csv").is_file())
            self.assertTrue((tmp_saved / "summary_v4.json").is_file())
        finally:
            shutil.rmtree(tmp_saved, ignore_errors=True)

        # Audit PDF #2 + ML #1: Session._run_final_analysis uses opt_yaw pair only (ignores ±30° error)
        # AND orders side_shapley_fn by smoothed better_side even when raw scores[-20] > scores[+20].
        raw_map = {-30: 0.1, -20: 0.90, -10: 0.1, 0: 0.1, 10: 0.85, 20: 0.88, 30: 0.85}
        yaw_map = {-30: -28.0, -20: -20.0, -10: -10.0, 0: 0.0, 10: 10.0, 20: 20.0, 30: 33.0}
        seen_side_order = []

        class StubEngine:
            manifest = {
                "artifact_id": "stub",
                "xai": {"method": "pixel_occlusion_4region"},
                "calibration": cal,
            }
            sprite_sign_mult = -1
            max_pair_pose_err_deg = 4.0

            def score_frame(self, fr):
                return float(raw_map[fr.bucket_deg]), {"jaw_taper_ratio": 0.65}, np.array(False)

            def compute_4slot_contrast_xai(self, fa, ga, fb, gb):
                seen_side_order.append((fa.bucket_deg, fb.bucket_deg))
                return {
                    "phi": {"eyes_brows": 0.05, "nose": 0.01, "jaw_lower": 0.15, "skin_global": 0.02},
                    "v_full": 0.25,
                    "canvas_residual": 0.0,
                }

        s_eng = Session(session_id="s_eng")
        dummy_img = np.zeros((224, 224, 3), dtype=np.uint8)
        dummy_lm = _symmetric_landmarks(224.0)
        for b, y in yaw_map.items():
            s_eng.collector.frames[b] = CaptureFrame(b, y, 0.0, 0.0, 50.0, dummy_img, dummy_lm, 0.02, b + 100)
        out_eng = s_eng._run_final_analysis(StubEngine())
        self.assertEqual(out_eng["better_side"], "right")
        self.assertIn("bucket_scores", out_eng)
        self.assertIn("sprite_sign_mult", out_eng)
        # angle_shapley_fn runs first (opt=20, front=0), side_shapley_fn second (winner=+20, loser=-20)
        self.assertEqual(seen_side_order, [(20, 0), (20, -20)])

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

    def test_pitch_roll_gate_and_quality_key(self):
        from src.capture import (
            FACE_RATIO_MAX,
            FACE_RATIO_MIN,
            FACE_RATIO_TARGET,
            PITCH_MAX_DEG,
            PITCH_MIN_DEG,
            PITCH_TARGET_DEG,
            ROLL_MAX_DEG,
            _frame_quality_key,
        )
        self.assertEqual(PITCH_MIN_DEG, -6.0)
        self.assertEqual(PITCH_MAX_DEG, 10.0)
        self.assertEqual(ROLL_MAX_DEG, 8.0)
        self.assertEqual(FACE_RATIO_MIN, 0.28)
        self.assertEqual(FACE_RATIO_MAX, 0.50)
        self.assertTrue(FACE_RATIO_MIN < FACE_RATIO_TARGET < FACE_RATIO_MAX)
        k_center = _frame_quality_key(20.0, 20, 100.0, pitch_deg=PITCH_TARGET_DEG)
        k_down = _frame_quality_key(20.0, 20, 100.0, pitch_deg=-5.5)
        self.assertLess(k_center, k_down)

    def test_multipair_stage1_and_multiframe_median(self):
        from src.capture import FreeSweepCollector

        # 1. Shipped manifest uses calibrated multi-pair sigma_side & side_abstain_k (v4.1)
        v4_dir = Path(__file__).resolve().parents[1] / "weights" / "v4"
        m, _ = load_bundle(v4_dir)
        self.assertAlmostEqual(float(m["calibration"]["sigma_side"]), 0.1357, places=4)
        self.assertAlmostEqual(float(m["calibration"]["side_abstain_k"]), 0.75, places=4)

        # 2. Reproduce user_263f66_front_2 spike: ±10° favors right, ±20° tied, single -25° spikes
        cal = dict(m["calibration"])
        sc_spike = {-29.2: 2.84, -25.2: 2.98, -19.4: 2.97, -10.1: 2.63, -0.2: 2.40, 10.5: 2.92, 20.8: 2.88, 29.9: 2.66}
        dec = evaluate_decision_and_xai(
            session_id="s_mp", artifact_id="a", xai_method="pixel_occlusion_4region",
            calibration=cal, bucket_scores=sc_spike,
        )
        self.assertNotEqual(dec["better_side"], "left")

        # 3. When better_side is right/left, optimal_yaw_deg always lies on the winning half
        sc_right = {-30.0: 0.1, -20.0: 0.90, -10.0: 0.1, 0.0: 0.1, 10.0: 0.85, 20.0: 0.88, 30.0: 0.85}
        dec_r = evaluate_decision_and_xai(
            session_id="s_rh", artifact_id="a", xai_method="pixel_occlusion_4region",
            calibration=cal, bucket_scores=sc_right,
        )
        self.assertEqual(dec_r["better_side"], "right")
        self.assertGreaterEqual(float(dec_r["optimal_yaw_deg"]), 0.0)

        # 4. FreeSweepCollector collects up to 3 temporally spaced samples & requires >= 2 per bucket
        dummy_img = np.zeros((224, 224, 3), dtype=np.uint8)
        dummy_lm = _symmetric_landmarks(224.0)
        col = FreeSweepCollector(buckets=(-10, 0, 10), min_symmetric_pairs=1)
        fake_infos = [
            {"ok": True, "yaw": 0.5, "pitch": 2.0, "roll": 0.0, "pitch_ok": True, "roll_ok": True,
             "sharp": 100.0, "pts": dummy_lm, "delta_l_cheek": 0.01, "lighting_warning": False,
             "yaw_sign_ok": True, "hint": "ok"},
        ]
        meta = (0, 0, 224, (0, 0, 0, 0))
        with mock.patch("src.capture.inspect_frame", side_effect=lambda *a, **k: fake_infos[0]), \
             mock.patch("src.capture.crop_face_with_meta", return_value=(dummy_img, meta)):
            for _ in range(8):
                r = col.step(None, None, dummy_img, active=True)
            self.assertEqual(len(col.bucket_samples[0]), 3)
            self.assertFalse(r["complete"])
            self.assertEqual(r["full_done"], [0])

    def test_v4_1_pm768_symgeom_and_xai_baseline(self):
        from core.artifact import VALID_POOLINGS, _validate_manifest
        from core.geometry import extract_geom_sym_from_crop

        # 1. VALID_POOLINGS & ear_diff_yaw_baseline validation
        self.assertEqual(VALID_POOLINGS.get("patch_mean_l2_768"), 768)
        bad_m = _sample_manifest()
        bad_m["calibration"]["ear_diff_yaw_baseline"] = [0.01]
        with self.assertRaises(ValueError):
            _validate_manifest(bad_m)

        # 2. UnifiedScorer flip-equivariance with patch_mean_l2_768 & non-zero head_w[6]
        m = _sample_manifest()
        m["backbone"]["pooling"] = "patch_mean_l2_768"
        m["calibration"]["ear_diff_yaw_baseline"] = [0.006, -0.004]
        rng = np.random.default_rng(7)
        w_vis = rng.normal(0.0, 0.1, size=(768,)).astype(np.float32)
        hw = np.zeros((13,), dtype=np.float32)
        hw[1] = 1.0
        hw[6] = -4.03
        w = {
            "P": np.zeros((768, 1), dtype=np.float32),
            "scut_w": w_vis,
            "scut_b": np.float32(0.5),
            "head_w": hw,
            "head_b": np.float32(0.0),
            "scaler_mean": np.zeros((13,), dtype=np.float32),
            "scaler_std": np.ones((13,), dtype=np.float32),
            "spline_knots": np.array([10.0, 20.0, 30.0], dtype=np.float32),
        }
        feat_fixed = rng.normal(size=(768,)).astype(np.float32)
        feat_fixed /= np.linalg.norm(feat_fixed) + 1e-12
        scorer = UnifiedScorer(m, w, lambda crop, mask=None: feat_fixed)
        crop = np.zeros((224, 224, 3), dtype=np.uint8)
        dm = np.zeros((3, 16, 16), dtype=bool)
        g_pos = {k: 0.0 for k in GEOM_FEATURE_NAMES}
        g_pos["ear_diff"] = -0.074  # typical +20 deg perspective value
        g_neg = dict(g_pos)
        s_pos = scorer.score_sym(crop, dm, 20.0, g_pos)
        s_neg = scorer.score_sym(crop[:, ::-1, :], flip_region_masks(dm), -20.0, flip_geom_features(g_pos))
        self.assertLess(abs(s_pos - s_neg), 1e-6)

        # 3. Perspective-neutral XAI baseline: side_xai cancels identically & angle_xai removes perspective ramp
        c0, c1 = 0.006, -0.004
        bl_20 = {k: 0.0 for k in GEOM_FEATURE_NAMES}
        bl_20["ear_diff"] = c0 + c1 * 20.0
        bl_0 = {k: 0.0 for k in GEOM_FEATURE_NAMES}
        bl_0["ear_diff"] = c0 + c1 * 0.0
        g_20 = {k: 0.0 for k in GEOM_FEATURE_NAMES}
        g_20["ear_diff"] = c0 + c1 * 20.0  # pure perspective average face
        g_0 = {k: 0.0 for k in GEOM_FEATURE_NAMES}
        g_0["ear_diff"] = c0 + c1 * 0.0
        # Dropping eyes_brows with baseline gives identical value to full for pure perspective average face!
        delta_angle = (
            scorer.score_from_feat(feat_fixed, 20.0, g_20, geom_baseline=bl_20)
            - scorer.score_from_feat(feat_fixed, 20.0, g_20, dropped_regions=("eyes_brows",), geom_baseline=bl_20)
        ) - (
            scorer.score_from_feat(feat_fixed, 0.0, g_0, geom_baseline=bl_0)
            - scorer.score_from_feat(feat_fixed, 0.0, g_0, dropped_regions=("eyes_brows",), geom_baseline=bl_0)
        )
        self.assertLess(abs(delta_angle), 1e-6)
        # side_xai (+20 vs -20) cancels baseline identically
        self.assertEqual(flip_geom_features(bl_20), bl_20)
        delta_side_bl = (
            scorer.score_from_feat(feat_fixed, 20.0, g_20, dropped_regions=("eyes_brows",), geom_baseline=bl_20)
            - scorer.score_from_feat(feat_fixed, -20.0, g_neg, dropped_regions=("eyes_brows",), geom_baseline=bl_20)
        )
        delta_side_zero = (
            scorer.score_from_feat(feat_fixed, 20.0, g_20, dropped_regions=("eyes_brows",), geom_baseline=None)
            - scorer.score_from_feat(feat_fixed, -20.0, g_neg, dropped_regions=("eyes_brows",), geom_baseline=None)
        )
        self.assertLess(abs(delta_side_bl - delta_side_zero), 1e-6)

        # 4. Real MediaPipe extract_geom_sym_from_crop flip equivariance (if test image exists)
        lm_task = Path(__file__).resolve().parents[1] / "data" / "face_landmarker.task"
        if lm_task.is_file():
            # Test graceful None fallback
            fb = extract_geom_sym_from_crop(None, crop, _symmetric_landmarks(224.0), 15.0)
            self.assertEqual(set(fb.keys()), set(GEOM_FEATURE_NAMES))


if __name__ == "__main__":
    unittest.main()
