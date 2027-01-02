"""Exact 3-region Shapley, 4-slot LOO fallback, NW smoothing, and 8-row priority abstention FSM."""
from __future__ import annotations

import itertools
import math
from typing import Any, Callable

import numpy as np

try:
    from core.masks import CANVAS_ID, REGION_IDS
except ImportError:  # pragma: no cover
    from masks import CANVAS_ID, REGION_IDS

SLOTS_4: tuple[str, ...] = REGION_IDS + (CANVAS_ID,)


def exact_shapley_3region(eval_kept_fn: Callable[[tuple[str, ...]], float]) -> dict[str, Any]:
    """Compute exact Shapley values over the 3 canonical regions (2^3 = 8 subset calls).

    eval_kept_fn(kept_regions) evaluates v_diff(S) where S is the subset of ACTIVE (kept) regions
    while skin_global canvas stays active in every subset.
    Satisfies exact efficiency: v_diff(N) - v_diff(empty) == sum(phi.values()).
    """
    n = len(REGION_IDS)
    values: dict[frozenset[str], float] = {}
    for k in range(n + 1):
        for comb in itertools.combinations(REGION_IDS, k):
            values[frozenset(comb)] = float(eval_kept_fn(comb))

    phi: dict[str, float] = {r: 0.0 for r in REGION_IDS}
    fact_n = math.factorial(n)
    for r in REGION_IDS:
        others = [x for x in REGION_IDS if x != r]
        total = 0.0
        for k in range(n):
            weight = math.factorial(k) * math.factorial(n - k - 1) / fact_n
            for comb in itertools.combinations(others, k):
                s = frozenset(comb)
                total += weight * (values[s | {r}] - values[s])
        phi[r] = float(total)

    v_empty = values[frozenset()]
    v_full = values[frozenset(REGION_IDS)]
    return {
        "phi": phi,
        "v_empty": float(v_empty),
        "v_full": float(v_full),
        "canvas_residual": float(v_empty),
    }


def loo_4slot(eval_kept_fn: Callable[[tuple[str, ...]], float]) -> dict[str, Any]:
    """Leave-one-out attribution over the 4 canonical slots (eyes_brows, nose, jaw_lower, skin_global)."""
    v_full = float(eval_kept_fn(SLOTS_4))
    phi = {
        slot: float(v_full - float(eval_kept_fn(tuple(s for s in SLOTS_4 if s != slot))))
        for slot in SLOTS_4
    }
    return {"phi": phi, "v_empty": None, "v_full": v_full, "canvas_residual": 0.0}


def smooth_yaw_curve(
    bucket_scores: dict[float, float],
    *,
    sigma_deg: float,
    grid_step: float = 0.5,
    yaw_range: tuple[float, float] = (-30.0, 30.0),
) -> dict[str, Any]:
    """Nadaraya-Watson Gaussian smoothing strictly clamped to observed [min_yaw, max_yaw]."""
    if not bucket_scores:
        raise ValueError("bucket_scores must be non-empty.")
    obs_x = np.array(sorted(bucket_scores.keys()), dtype=np.float64)
    obs_y = np.array([float(bucket_scores[x]) for x in obs_x], dtype=np.float64)
    low = max(float(yaw_range[0]), float(obs_x.min()))
    high = min(float(yaw_range[1]), float(obs_x.max()))
    if high < low:
        low, high = float(obs_x.min()), float(obs_x.max())

    grid = np.arange(low, high + 1e-9, grid_step, dtype=np.float64)
    grid = grid[grid <= high + 1e-9]
    if len(grid) == 0:
        grid = np.array([low], dtype=np.float64)

    sigma = max(1e-3, float(sigma_deg))
    diff = grid[:, None] - obs_x[None, :]
    w = np.exp(-0.5 * (diff / sigma) ** 2)
    w_sum = np.maximum(w.sum(axis=1), 1e-12)
    smooth = (w @ obs_y) / w_sum

    # Tie-break: smallest |yaw| when scores match within 1e-9.
    max_s = float(smooth.max())
    near_max = np.where(smooth >= max_s - 1e-9)[0]
    best_idx = int(min(near_max, key=lambda i: abs(float(grid[i]))))
    optimal_yaw = float(grid[best_idx])

    curve = [{"yaw_deg": round(float(g), 2), "score": round(float(s), 6)} for g, s in zip(grid, smooth)]
    return {
        "grid": grid,
        "smooth": smooth,
        "curve": curve,
        "optimal_yaw_deg": optimal_yaw,
        "optimal_score": float(smooth[best_idx]),
    }


def _contiguous_bands(grid: np.ndarray, mask: np.ndarray) -> list[list[float]]:
    bands: list[list[float]] = []
    start: float | None = None
    for i, active in enumerate(mask):
        if active and start is None:
            start = float(grid[i])
        elif not active and start is not None:
            bands.append([round(start, 2), round(float(grid[i - 1]), 2)])
            start = None
    if start is not None:
        bands.append([round(start, 2), round(float(grid[-1]), 2)])
    return bands


def _detect_symmetric_bimodal(
    grid: np.ndarray,
    smooth: np.ndarray,
    *,
    opt_score: float,
    side_threshold: float,
    min_prominence: float,
    min_sep_deg: float = 15.0,
    max_pair_pose_err_deg: float = 4.0,
) -> float | None:
    """Detect opposite-sign symmetric peak pair near opt_score with real valley prominence."""
    n = len(smooth)
    if n < 3:
        return None
    peaks: list[int] = []
    if smooth[0] > smooth[1]:
        peaks.append(0)
    for i in range(1, n - 1):
        if smooth[i] >= smooth[i - 1] and smooth[i] >= smooth[i + 1] and (
            smooth[i] > smooth[i - 1] or smooth[i] > smooth[i + 1]
        ):
            peaks.append(i)
    if smooth[-1] > smooth[-2]:
        peaks.append(n - 1)

    neg_peaks = [i for i in peaks if grid[i] < -min_sep_deg * 0.5]
    pos_peaks = [i for i in peaks if grid[i] > min_sep_deg * 0.5]
    if not neg_peaks or not pos_peaks:
        return None
    best_neg = max(neg_peaks, key=lambda i: float(smooth[i]))
    best_pos = max(pos_peaks, key=lambda i: float(smooth[i]))
    if float(grid[best_pos] - grid[best_neg]) < min_sep_deg:
        return None
    # Both peaks must be near global optimum and symmetric in angle magnitude.
    if (opt_score - float(smooth[best_neg])) > side_threshold:
        return None
    if (opt_score - float(smooth[best_pos])) > side_threshold:
        return None
    if abs(abs(float(grid[best_neg])) - abs(float(grid[best_pos]))) > max_pair_pose_err_deg:
        return None
    if abs(float(smooth[best_pos] - smooth[best_neg])) >= side_threshold:
        return None
    valley = float(smooth[best_neg : best_pos + 1].min())
    prominence = min(float(smooth[best_neg]), float(smooth[best_pos])) - valley
    if prominence < min_prominence:
        return None
    return round(0.5 * (abs(float(grid[best_neg])) + abs(float(grid[best_pos]))), 2)


def _abstain_obj(reason: str) -> dict[str, Any]:
    return {"abstained": True, "abstention_reason": reason, "canvas_residual": None, "reasons": []}


def _format_xai(
    shapley_out: dict[str, Any],
    *,
    contrast_margin: float,
    margin_threshold: float,
    sigma_phi: dict[str, float],
    xai_abstain_k: float,
    region_ids: tuple[str, ...] = REGION_IDS,
) -> dict[str, Any]:
    if abs(contrast_margin) < margin_threshold:
        return _abstain_obj("margin_below_noise")
    reasons = []
    for r in region_ids:
        val = float(shapley_out["phi"][r])
        active = abs(val) >= float(xai_abstain_k) * float(sigma_phi.get(r, 0.0))
        reasons.append({"region_id": r, "delta": round(val, 6), "active": bool(active)})
    return {
        "abstained": False,
        "abstention_reason": None,
        "canvas_residual": round(float(shapley_out["canvas_residual"]), 6),
        "reasons": reasons,
    }


def evaluate_decision_and_xai(
    *,
    session_id: str,
    artifact_id: str,
    xai_method: str,
    calibration: dict[str, Any],
    bucket_scores: dict[float, float] | None = None,
    yaw_sign_mismatch: bool = False,
    landmark_missing: bool = False,
    lighting_imbalance: float | None = None,
    matched_pair_pose_err_deg: float | None = None,
    side_pair_missing: bool = False,
    side_mask_underflow: bool = False,
    angle_mask_underflow: bool = False,
    side_shapley_fn: Callable[[], dict[str, Any]] | None = None,
    angle_shapley_fn: Callable[[], dict[str, Any]] | None = None,
    max_pair_pose_err_deg: float = 4.0,
) -> dict[str, Any]:
    """Execute the top-down 8-row priority decision & independent side/angle XAI state machine."""
    light_thresh = float(calibration["lighting_warn_threshold"])
    lighting_warn = lighting_imbalance is not None and abs(float(lighting_imbalance)) > light_thresh
    region_ids = SLOTS_4 if xai_method == "pixel_occlusion_4region" else REGION_IDS

    def _pack(side, st1_ab, margin_norm, opt_yaw, bands, curve, side_xai, angle_xai):
        return {
            "session_id": session_id,
            "artifact_id": artifact_id,
            "better_side": side,
            "stage1_abstained": bool(st1_ab),
            "side_margin_norm": None if margin_norm is None else round(float(margin_norm), 4),
            "optimal_yaw_deg": None if opt_yaw is None else round(float(opt_yaw), 2),
            "recommended_bands": bands,
            "yaw_curve": curve,
            "lighting_imbalance": None if lighting_imbalance is None else round(float(lighting_imbalance), 4),
            "lighting_warning": bool(lighting_warn),
            "xai": {"method": xai_method, "side_xai": side_xai, "angle_xai": angle_xai},
        }

    # Priority 1: yaw_sign_mismatch
    if yaw_sign_mismatch:
        return _pack(
            "abstained", True, None, None, [], [],
            _abstain_obj("yaw_sign_mismatch"), _abstain_obj("yaw_sign_mismatch"),
        )
    # Priority 2: landmark_missing
    if landmark_missing or not bucket_scores:
        return _pack(
            "abstained", True, None, None, [], [],
            _abstain_obj("landmark_missing"), _abstain_obj("landmark_missing"),
        )

    sigma_side = max(1e-6, float(calibration["sigma_side"]))
    sigma_angle = max(1e-6, float(calibration["sigma_angle"]))
    sigma_phi = calibration["sigma_phi"]
    side_abstain_k = float(calibration["side_abstain_k"])
    angle_band_k = float(calibration["angle_band_k"])
    xai_abstain_k = float(calibration["xai_abstain_k"])
    front_yaw = float(calibration.get("front_yaw_deg", 5.0))
    yaw_range = tuple(calibration.get("yaw_range_deg", [-30.0, 30.0]))

    sm = smooth_yaw_curve(
        bucket_scores,
        sigma_deg=float(calibration["gaussian_sigma_deg"]),
        yaw_range=(float(yaw_range[0]), float(yaw_range[1])),
    )
    grid, smooth = sm["grid"], sm["smooth"]
    gmin, gmax = float(grid.min()), float(grid.max())
    opt_yaw = sm["optimal_yaw_deg"]
    opt_score = sm["optimal_score"]
    band_mask = smooth >= (opt_score - angle_band_k * sigma_angle)
    bands = _contiguous_bands(grid, band_mask)

    # Priority 3: lighting_uneven (unresolved)
    if lighting_warn:
        return _pack(
            "abstained", True, None, opt_yaw, bands, sm["curve"],
            _abstain_obj("lighting_uneven"), _abstain_obj("lighting_uneven"),
        )

    # Helper for independent angle_xai (priorities 5, 7, 8)
    zero_idx = int(np.argmin(np.abs(grid)))
    has_zero = abs(float(grid[zero_idx])) <= front_yaw
    angle_margin = float(opt_score - smooth[zero_idx]) if has_zero else 0.0
    if angle_mask_underflow:
        angle_xai = _abstain_obj("mask_underflow")
    elif not has_zero or abs(opt_yaw) <= front_yaw:
        angle_xai = _abstain_obj("margin_below_noise")
    elif abs(angle_margin) < xai_abstain_k * sigma_angle:
        angle_xai = _abstain_obj("margin_below_noise")
    elif angle_shapley_fn is None:
        angle_xai = _abstain_obj("margin_below_noise")
    else:
        angle_xai = _format_xai(
            angle_shapley_fn(),
            contrast_margin=angle_margin,
            margin_threshold=xai_abstain_k * sigma_angle,
            sigma_phi=sigma_phi,
            xai_abstain_k=xai_abstain_k,
            region_ids=region_ids,
        )

    # Priority 4: pose_mismatch or missing mirror bucket
    abs_opt = abs(opt_yaw)
    pos_idx = int(np.argmin(np.abs(grid - abs_opt)))
    neg_idx = int(np.argmin(np.abs(grid - (-abs_opt))))
    mirror_missing = abs_opt > front_yaw and (
        abs(float(grid[pos_idx]) - abs_opt) > max_pair_pose_err_deg
        or abs(float(grid[neg_idx]) + abs_opt) > max_pair_pose_err_deg
    )
    if (
        side_pair_missing
        or mirror_missing
        or (
            matched_pair_pose_err_deg is not None
            and float(matched_pair_pose_err_deg) > float(max_pair_pose_err_deg)
        )
    ):
        return _pack(
            "abstained", True, None, opt_yaw, bands, sm["curve"],
            _abstain_obj("pose_mismatch"), angle_xai,
        )

    # Stage 1 Δ_side(θ) = S_sym(x(+θ)) - S_sym(x(-θ)) evaluated at |θ*|
    delta_side = float(smooth[pos_idx] - smooth[neg_idx])
    side_margin_norm = abs(delta_side) / sigma_side
    side_thresh = side_abstain_k * sigma_side

    # Priority 5 (mask_underflow) strictly precedes Priority 6 (side_symmetric) for side_xai.
    sym_side_xai = _abstain_obj("mask_underflow") if side_mask_underflow else _abstain_obj("side_symmetric")

    # Priority 6: symmetric within noise or bimodal symmetric peaks (never return median 0°)
    bimodal_theta = _detect_symmetric_bimodal(
        grid,
        smooth,
        opt_score=opt_score,
        side_threshold=side_thresh,
        min_prominence=0.5 * sigma_angle,
        max_pair_pose_err_deg=max_pair_pose_err_deg,
    )
    if bimodal_theta is not None:
        neg_bands = [b for b in bands if b[1] < 0]
        pos_bands = [b for b in bands if b[0] > 0]
        out_bands = (neg_bands[:1] + pos_bands[-1:]) if (neg_bands and pos_bands) else [
            [round(max(gmin, -bimodal_theta - 5.0), 2), round(min(gmax, -bimodal_theta + 5.0), 2)],
            [round(max(gmin, bimodal_theta - 5.0), 2), round(min(gmax, bimodal_theta + 5.0), 2)],
        ]
        return _pack(
            "symmetric_within_noise", False, side_margin_norm, opt_yaw, out_bands, sm["curve"],
            sym_side_xai, angle_xai,
        )

    if abs(delta_side) < side_thresh:
        return _pack(
            "symmetric_within_noise", False, side_margin_norm, opt_yaw, bands, sm["curve"],
            sym_side_xai, angle_xai,
        )

    better_side = "right" if delta_side > 0.0 else "left"
    # Priority 5 (side) and 8 (side margin) — check margin BEFORE invoking side_shapley_fn()!
    if side_mask_underflow:
        side_xai = _abstain_obj("mask_underflow")
    elif abs(delta_side) < xai_abstain_k * sigma_side:
        side_xai = _abstain_obj("margin_below_noise")
    elif side_shapley_fn is None:
        side_xai = _abstain_obj("margin_below_noise")
    else:
        side_xai = _format_xai(
            side_shapley_fn(),
            contrast_margin=delta_side,
            margin_threshold=xai_abstain_k * sigma_side,
            sigma_phi=sigma_phi,
            xai_abstain_k=xai_abstain_k,
            region_ids=region_ids,
        )

    return _pack(better_side, False, side_margin_norm, opt_yaw, bands, sm["curve"], side_xai, angle_xai)
