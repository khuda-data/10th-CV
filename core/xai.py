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
    v_full = shapley_out.get("v_full")
    if v_full is not None and float(v_full) <= 0.0:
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
    obs_x = np.array(sorted(float(x) for x in bucket_scores.keys()), dtype=np.float64)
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
    has_zero = bool(np.min(np.abs(obs_x)) <= front_yaw)

    # Defer angle_shapley_fn until opt_yaw is finalized on the winning side (avoids duplicate call).
    def _build_angle_xai(eff_opt_yaw: float, eff_opt_score: float) -> dict[str, Any]:
        eff_margin = float(eff_opt_score - smooth[zero_idx]) if has_zero else 0.0
        if angle_mask_underflow:
            return _abstain_obj("mask_underflow")
        if not has_zero or abs(eff_opt_yaw) <= front_yaw:
            return _abstain_obj("margin_below_noise")
        if abs(eff_margin) < xai_abstain_k * sigma_angle:
            return _abstain_obj("margin_below_noise")
        if angle_shapley_fn is None:
            return _abstain_obj("margin_below_noise")
        return _format_xai(
            angle_shapley_fn(),
            contrast_margin=eff_margin,
            margin_threshold=xai_abstain_k * sigma_angle,
            sigma_phi=sigma_phi,
            xai_abstain_k=xai_abstain_k,
            region_ids=region_ids,
        )

    # Priority 4: pose_mismatch or missing mirror bucket (checked against observed buckets)
    abs_opt = abs(opt_yaw)
    if abs_opt <= front_yaw:
        return _pack(
            "symmetric_within_noise", False, 0.0, opt_yaw, bands, sm["curve"],
            _abstain_obj("side_symmetric"), _build_angle_xai(opt_yaw, opt_score),
        )
    pos_idx = int(np.argmin(np.abs(grid - abs_opt)))
    neg_idx = int(np.argmin(np.abs(grid - (-abs_opt))))
    pos_obs = obs_x[obs_x > 0.0]
    neg_obs = obs_x[obs_x < 0.0]
    mirror_support_tol = max(float(max_pair_pose_err_deg), 6.5)
    mirror_missing = (
        len(pos_obs) == 0
        or len(neg_obs) == 0
        or float(np.min(np.abs(pos_obs - abs_opt))) > mirror_support_tol
        or float(np.min(np.abs(neg_obs + abs_opt))) > mirror_support_tol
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
            _abstain_obj("pose_mismatch"), _build_angle_xai(opt_yaw, opt_score),
        )

    # Stage 1 Δ_side aggregated across supported symmetric angles (10°..30°, step 5°).
    sym_diffs: list[float] = []
    for th in (10.0, 15.0, 20.0, 25.0, 30.0):
        if (
            gmin <= -th + 1e-6
            and gmax >= th - 1e-6
            and float(np.min(np.abs(pos_obs - th))) <= mirror_support_tol
            and float(np.min(np.abs(neg_obs + th))) <= mirror_support_tol
        ):
            p_i = int(np.argmin(np.abs(grid - th)))
            n_i = int(np.argmin(np.abs(grid + th)))
            sym_diffs.append(float(smooth[p_i] - smooth[n_i]))
    delta_side = float(np.mean(sym_diffs)) if sym_diffs else float(smooth[pos_idx] - smooth[neg_idx])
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
            sym_side_xai, _build_angle_xai(opt_yaw, opt_score),
        )

    if abs(delta_side) < side_thresh:
        return _pack(
            "symmetric_within_noise", False, side_margin_norm, opt_yaw, bands, sm["curve"],
            sym_side_xai, _build_angle_xai(opt_yaw, opt_score),
        )

    better_side = "right" if delta_side > 0.0 else "left"
    # Restrict optimal angle & bands to the winning half so better_side and opt_yaw never contradict.
    half_idxs = np.where(grid >= 0.0)[0] if better_side == "right" else np.where(grid <= 0.0)[0]
    if len(half_idxs) > 0:
        half_max = float(smooth[half_idxs].max())
        near_half_max = half_idxs[smooth[half_idxs] >= half_max - 1e-9]
        best_half_idx = int(min(near_half_max, key=lambda i: abs(float(grid[i]))))
        opt_yaw = float(grid[best_half_idx])
        opt_score = float(smooth[best_half_idx])
        band_mask = smooth >= (opt_score - angle_band_k * sigma_angle)
        bands = _contiguous_bands(grid, band_mask)
    angle_xai = _build_angle_xai(opt_yaw, opt_score)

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


REGION_LABELS_KO: dict[str, str] = {
    "eyes_brows": "눈·눈썹",
    "nose": "코",
    "jaw_lower": "턱·하관",
    "skin_global": "얼굴 윤곽·피부톤",
}


def _yaw_label_ko(yaw_deg: float | None) -> str:
    if yaw_deg is None or abs(float(yaw_deg)) <= 5.0:
        return "정면(0°)"
    side_kr = "왼쪽 얼굴" if float(yaw_deg) < 0.0 else "오른쪽 얼굴"
    return f"{side_kr} {abs(float(yaw_deg)):.0f}°"


def _band_label_ko(bands: list[list[float]]) -> str:
    if not bands:
        return ""
    parts = []
    for lo, hi in bands:
        lo_f, hi_f = float(lo), float(hi)
        if abs(lo_f) <= 0.5 and abs(hi_f) <= 0.5:
            parts.append("정면(0°)")
        elif abs(lo_f - hi_f) <= 0.5:
            parts.append(_yaw_label_ko(lo_f))
        elif lo_f < 0 and hi_f <= 0:
            if abs(hi_f) <= 0.5:
                parts.append(f"정면~왼쪽 {abs(lo_f):.0f}°")
            else:
                parts.append(f"왼쪽 {abs(hi_f):.0f}°~{abs(lo_f):.0f}°")
        elif lo_f >= 0 and hi_f > 0:
            if abs(lo_f) <= 0.5:
                parts.append(f"정면~오른쪽 {hi_f:.0f}°")
            else:
                parts.append(f"오른쪽 {lo_f:.0f}°~{hi_f:.0f}°")
        else:
            parts.append(f"왼쪽 {abs(lo_f):.0f}°~오른쪽 {hi_f:.0f}°")
    return ", ".join(parts)


def _enrich_reasons_ko(xai_block: dict[str, Any]) -> list[dict[str, Any]]:
    reasons = xai_block.get("reasons") or []
    enriched = []
    for r in reasons:
        rid = str(r.get("region_id", ""))
        d = float(r.get("delta", 0.0))
        item = dict(r)
        item.pop("share_pct", None)
        item["label_ko"] = REGION_LABELS_KO.get(rid, rid)
        item["direction"] = "positive" if d > 0.0 else ("negative" if d < 0.0 else "neutral")
        enriched.append(item)
    xai_block["reasons"] = enriched
    return enriched


def _abstain_msg_ko(reason: str | None, scope: str) -> str:
    if reason == "margin_below_noise":
        if scope == "좌우":
            return "좌우 얼굴 점수 차이가 조명·자세 오차 범위 이내여서 특정 부위 우세를 단정하지 않았어요."
        return "정면(0°) 대비 점수 차이가 조명·자세 오차 범위 이내여서 특정 부위 우세를 단정하지 않았어요."
    msgs = {
        "yaw_sign_mismatch": "머리 회전 방향과 랜드마크 좌표가 일치하지 않아 판정과 설명을 중단했어요. 카메라 반전 설정을 확인해 주세요.",
        "landmark_missing": "얼굴 랜드마크가 충분히 인식되지 않아 부위별 설명을 만들 수 없었어요. 정면에서 다시 촬영해 주세요.",
        "lighting_uneven": "좌우 뺨 조명 편차가 커서 {scope} 설명을 보류했어요. 정면 조명에 가깝게 맞춘 뒤 다시 촬영해 주세요.",
        "pose_mismatch": "대칭되는 반대 각도 프레임이 부족하거나 각도 차이가 커서 좌우 비교 설명을 보류했어요.",
        "mask_underflow": "회전 각도에서 일부 얼굴 부위가 충분히 보이지 않아 부위별 설명을 보류했어요.",
        "side_symmetric": "좌우 얼굴 점수 차이가 오차 범위 이내여서 어느 한쪽 우세 부위를 단정하지 않았어요.",
    }
    tpl = msgs.get(reason or "", "근거 수치가 충분하지 않아 {scope} 설명을 보류했어요.")
    return tpl.format(scope=scope)


def build_korean_explanation(
    decision: dict[str, Any],
    *,
    geom_opt: dict[str, float] | None = None,
    geom_front: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Build grounded Korean natural-language explanations strictly from numerical XAI deltas."""
    del geom_opt, geom_front  # Retained for API compatibility; geometric weights are 0 in v4.
    side = str(decision.get("better_side", "abstained"))
    opt_yaw = decision.get("optimal_yaw_deg")
    bands = decision.get("recommended_bands") or []
    xai = decision.get("xai") or {}
    side_xai = xai.get("side_xai") or {}
    angle_xai = xai.get("angle_xai") or {}

    side_reasons = _enrich_reasons_ko(side_xai)
    angle_reasons = _enrich_reasons_ko(angle_xai)

    # Headline
    if side == "abstained":
        if decision.get("lighting_warning"):
            if opt_yaw is not None:
                headline = f"조명 편차로 좌우 판정을 보류했어요 (참고: {_yaw_label_ko(opt_yaw)})"
            else:
                headline = "조명 편차로 판정을 보류했어요"
        elif opt_yaw is not None:
            headline = f"{_yaw_label_ko(opt_yaw)} 추천 (좌우 비교 보류)"
        else:
            headline = "측정 조건 부족으로 판정을 보류했어요"
    elif side == "symmetric_within_noise":
        if opt_yaw is not None and abs(float(opt_yaw)) > 5.0:
            headline = f"좌우 균형이 비슷해요 (추천: 양쪽 약 {abs(float(opt_yaw)):.0f}°)"
        else:
            headline = "정면(0°)이 가장 자연스러워요"
    elif opt_yaw is not None and abs(float(opt_yaw)) <= 5.0:
        headline = "정면(0°)이 가장 자연스러워요"
    else:
        side_label = "왼얼사" if side == "left" else "오얼사"
        headline = f"{side_label} · {_yaw_label_ko(opt_yaw)} 추천"

    band_str = _band_label_ko(bands)

    # Angle explanation: x(theta*) vs x(0°)
    if angle_xai.get("abstained"):
        if (
            angle_xai.get("abstention_reason") == "margin_below_noise"
            and opt_yaw is not None
            and abs(float(opt_yaw)) <= 5.0
        ):
            angle_text = "정면(0°) 근처가 가장 높은 점수를 기록해 측면 회전 이득이 크지 않았어요."
        else:
            angle_text = _abstain_msg_ko(angle_xai.get("abstention_reason"), "각도")
    else:
        pos_active = sorted(
            [r for r in angle_reasons if r.get("active") and float(r.get("delta", 0.0)) > 0.0],
            key=lambda r: float(r.get("delta", 0.0)),
            reverse=True,
        )
        if not pos_active:
            angle_text = (
                f"정면(0°)보다 {_yaw_label_ko(opt_yaw)}"
                + (f"(추천 구간: {band_str})" if band_str else "")
                + " 점수가 높았으나, 개별 부위의 긍정 기여가 노이즈 기준 이하라 단일 원인으로 단정하지 않았어요."
            )
        else:
            top = pos_active[:2]
            top_desc = "과 ".join(r["label_ko"] for r in top) if len(top) == 2 else top[0]["label_ko"]
            angle_text = (
                f"정면(0°)보다 {_yaw_label_ko(opt_yaw)}"
                + (f"(추천 구간: {band_str})" if band_str else "")
                + f"에서 가장 높은 점수를 얻었어요. 이 각도 구간의 기본 선호도에 더해, 이 사진에서는 {top_desc} 영역이 각도 이득에 가장 크게 도움이 됐어요."
            )

    # Side explanation: x(theta*) vs flip(x(-theta*))
    if side_xai.get("abstained"):
        side_text = _abstain_msg_ko(side_xai.get("abstention_reason"), "좌우")
    else:
        win_kr = "왼쪽 얼굴(왼얼사)" if side == "left" else "오른쪽 얼굴(오얼사)"
        lose_kr = "오른쪽" if side == "left" else "왼쪽"
        pos_active_s = sorted(
            [r for r in side_reasons if r.get("active") and float(r.get("delta", 0.0)) > 0.0],
            key=lambda r: float(r.get("delta", 0.0)),
            reverse=True,
        )
        if not pos_active_s:
            side_text = (
                f"{win_kr} 점수가 {lose_kr}보다 높았지만, 개별 부위의 긍정 기여가 노이즈 기준 이하라 특정 부위로 단정하지 않았어요."
            )
        else:
            top = pos_active_s[:2]
            top_desc = "과 ".join(r["label_ko"] for r in top) if len(top) == 2 else top[0]["label_ko"]
            side_text = (
                f"같은 각도의 {lose_kr} 얼굴과 비교했을 때 {win_kr}이 우세했어요. "
                f"{top_desc} 영역을 가렸을 때 점수 차이가 가장 크게 줄어들어, 핵심 근거로 작용했어요."
            )

    out = {"headline": headline, "angle_text": angle_text, "side_text": side_text}
    decision["explanation"] = out
    return out

