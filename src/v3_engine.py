"""SelfiePreference v4 Engine: single frozen DINOv2-base (1536D) + 4-slot occlusion XAI."""
from __future__ import annotations

import base64
import csv
import json
import queue
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    from core.artifact import load_bundle
    from core.feedback import append_feedback
    from core.geometry import extract_geom_features
    from core.masks import compute_region_patch_masks
    from core.model import FrozenDinov2PatchBackbone, UnifiedScorer, occlude_pixels
    from core.xai import SLOTS_4, build_korean_explanation, evaluate_decision_and_xai, loo_4slot
    from src.capture import CaptureFrame, FreeSweepCollector, SWEEP_BUCKETS, create_models
except ImportError:  # pragma: no cover
    from ..core.artifact import load_bundle
    from ..core.feedback import append_feedback
    from ..core.geometry import extract_geom_features
    from ..core.masks import compute_region_patch_masks
    from ..core.model import FrozenDinov2PatchBackbone, UnifiedScorer, occlude_pixels
    from ..core.xai import SLOTS_4, build_korean_explanation, evaluate_decision_and_xai, loo_4slot
    from capture import CaptureFrame, FreeSweepCollector, SWEEP_BUCKETS, create_models

ROOT = Path(__file__).resolve().parents[1]


def encode_preview(tile: np.ndarray) -> str:
    buf = cv2.imencode(".jpg", cv2.cvtColor(tile, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1]
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


class V4Engine:
    """Single-backbone v4 engine (DINOv2-base 1536D, zero OpenCLIP dependency)."""

    def __init__(self, bundle_dir: Path | None = None, model_dir: Path | None = None) -> None:
        bdir = bundle_dir or (ROOT / "weights" / "v4")
        mdir = model_dir or (ROOT / "data" / "dinov2-base")
        st_path = mdir / "model.safetensors"
        self.manifest, self.weights = load_bundle(
            bdir, dinov2_safetensors_path=st_path if st_path.is_file() else None
        )
        bb_cfg = self.manifest["backbone"]
        self.backbone = FrozenDinov2PatchBackbone(
            mdir,
            device="auto",
            token_mode=self.manifest["xai"].get("token_mode", "none"),
            pooling=bb_cfg["pooling"],
        )
        self.device = self.backbone.device
        self.scorer = UnifiedScorer(self.manifest, self.weights, self.backbone)
        self.buckets = tuple(int(b) for b in self.manifest["preprocess"]["bucket_centers_deg"])
        self.sprite_sign_mult = int(self.manifest["preprocess"]["sprite_sign_mult"])
        self.lighting_threshold = float(self.manifest["calibration"]["lighting_warn_threshold"])
        self.min_symmetric_pairs = int(self.manifest["preprocess"].get("min_symmetric_pairs", 2))
        self.max_pair_pose_err_deg = float(self.manifest["preprocess"].get("max_pair_pose_err_deg", 4.0))

    def score_frame(self, frame: CaptureFrame) -> tuple[float, dict[str, float], np.ndarray]:
        geom = extract_geom_features(frame.lm_crop_px, frame.yaw_deg)
        mask_out = compute_region_patch_masks(
            frame.lm_crop_px,
            image_size=224,
            patch_size=14,
            min_patch_weight=float(self.manifest["regions"].get("min_patch_weight", 0.5)),
        )
        dm = mask_out["discrete_masks"]
        underflow = bool(mask_out["underflow_regions"])
        score = self.scorer.score_sym(frame.crop_rgb, dm, frame.yaw_deg, geom)
        return float(score), geom, np.array(underflow, dtype=bool)

    def _score_frame_with_slot_occlusions(self, frame: CaptureFrame, geom: dict[str, float]) -> dict[str, float]:
        """Batched 4-slot pixel occlusion (full + 4 slots, orig + flip = 10 crops in 1 forward pass)."""
        fill_mode = str(self.manifest["xai"].get("occlusion_fill", "face_mean_rgb"))
        crops: list[np.ndarray] = [frame.crop_rgb, np.ascontiguousarray(frame.crop_rgb[:, ::-1, :])]
        for slot in SLOTS_4:
            oc = occlude_pixels(frame.crop_rgb, frame.lm_crop_px, slot, fill_mode=fill_mode)
            crops.append(oc)
            crops.append(np.ascontiguousarray(oc[:, ::-1, :]))
        feats = self.backbone.encode_batch(crops)
        from core.geometry import flip_geom_features
        geom_f = flip_geom_features(geom)

        out: dict[str, float] = {}
        keys = ("full",) + SLOTS_4
        for idx, k in enumerate(keys):
            s_o = self.scorer.score_from_feat(feats[2 * idx], frame.yaw_deg, geom)
            s_f = self.scorer.score_from_feat(feats[2 * idx + 1], -frame.yaw_deg, geom_f)
            out[k] = 0.5 * (s_o + s_f)
        return out

    def compute_4slot_contrast_xai(
        self, frame_a: CaptureFrame, geom_a: dict[str, float], frame_b: CaptureFrame, geom_b: dict[str, float]
    ) -> dict[str, Any]:
        """Compute loo_4slot attribution on contrast S_sym(frame_a) - S_sym(frame_b)."""
        sa = self._score_frame_with_slot_occlusions(frame_a, geom_a)
        sb = self._score_frame_with_slot_occlusions(frame_b, geom_b)

        def _eval_kept(kept: tuple[str, ...]) -> float:
            dropped = [s for s in SLOTS_4 if s not in kept]
            if not dropped:
                return sa["full"] - sb["full"]
            slot = dropped[0]
            return sa[slot] - sb[slot]

        return loo_4slot(_eval_kept)


class Session:
    def __init__(self, *, session_id: str | None = None, engine_hint: V4Engine | None = None) -> None:
        self.session_id = session_id or datetime.now().strftime("v4_%Y%m%d_%H%M%S_%f")
        buckets = engine_hint.buckets if engine_hint else SWEEP_BUCKETS
        l_thr = engine_hint.lighting_threshold if engine_hint else 0.20
        min_pairs = engine_hint.min_symmetric_pairs if engine_hint else 2
        self.collector = FreeSweepCollector(
            buckets=buckets, min_symmetric_pairs=min_pairs, lighting_threshold=l_thr
        )
        self.scores: dict[int, float] = {}
        self.geoms: dict[int, dict[str, float]] = {}
        self.underflows: dict[int, bool] = {}
        self.jobs: queue.Queue[int] = queue.Queue()
        self.finish_event = threading.Event()
        self.closed = threading.Event()
        self.loading = True
        self.analyzing = False
        self.error = ""
        self.result: dict[str, Any] | None = None
        self.last = time.monotonic()
        self.saved_path: str | None = None
        self.artifact_id = engine_hint.manifest["artifact_id"] if engine_hint else "pending"
        self.device_name = engine_hint.device if engine_hint else "cpu"

    def frame(self, det, mesh, rgb: np.ndarray, active: bool) -> dict[str, Any]:
        prev_ids = {b: f.frame_id for b, f in self.collector.frames.items()}
        info = self.collector.step(det, mesh, rgb, active)
        b_upd = info.get("updated")
        if b_upd is not None and self.collector.frames[b_upd].frame_id != prev_ids.get(b_upd):
            self.jobs.put(int(b_upd))
        if info["complete"]:
            self.finish_event.set()
        return info

    def trigger_finish(self) -> None:
        if not self.collector.can_finish():
            raise ValueError("정면(0°)과 대칭되는 최소 2쌍의 각도를 먼저 촬영해 주세요.")
        self.finish_event.set()

    def _nearest_bucket(self, target_yaw: float) -> int:
        return min(self.scores.keys(), key=lambda b: abs(float(b) - float(target_yaw)))

    def _run_final_analysis(self, engine: V4Engine) -> dict[str, Any]:
        # Drain any queued newly-improved frames first
        while True:
            try:
                b = self.jobs.get_nowait()
            except queue.Empty:
                break
            fr = self.collector.frames.get(b)
            if fr is not None:
                sc, gm, uf = engine.score_frame(fr)
                self.scores[b] = sc
                self.geoms[b] = gm
                self.underflows[b] = bool(uf)

        bucket_scores = {float(self.collector.frames[b].yaw_deg): float(sc) for b, sc in self.scores.items()}
        med_dl, _ = self.collector.lighting_summary()
        max_pose_err = max(
            (abs(abs(self.collector.frames[b].yaw_deg) - abs(self.collector.frames[-b].yaw_deg))
             for b in self.scores if b > 0 and -b in self.scores),
            default=None,
        )
        # First pass (no XAI callbacks) to determine optimal yaw & winning side for contrast selection
        pre = evaluate_decision_and_xai(
            session_id=self.session_id,
            artifact_id=engine.manifest["artifact_id"],
            xai_method=engine.manifest["xai"]["method"],
            calibration=engine.manifest["calibration"],
            bucket_scores=bucket_scores,
            yaw_sign_mismatch=self.collector.yaw_sign_mismatch,
            landmark_missing=(len(bucket_scores) == 0),
            lighting_imbalance=med_dl,
            matched_pair_pose_err_deg=max_pose_err,
            side_pair_missing=(not any(b > 0 and -b in self.scores for b in self.scores)),
            max_pair_pose_err_deg=engine.max_pair_pose_err_deg,
        )
        opt_yaw = pre.get("optimal_yaw_deg")
        if opt_yaw is None or 0 not in self.scores:
            build_korean_explanation(pre)
            return pre

        b_opt = self._nearest_bucket(float(opt_yaw))
        b_front = 0
        b_opp = self._nearest_bucket(-float(self.collector.frames[b_opt].yaw_deg))
        f_opt, g_opt = self.collector.frames[b_opt], self.geoms[b_opt]
        f_front, g_front = self.collector.frames[b_front], self.geoms[b_front]
        f_opp, g_opp = self.collector.frames[b_opp], self.geoms[b_opp]

        # Ensure side contrast order matches delta_side (positive = right wins)
        if float(self.scores[b_opt]) >= float(self.scores[b_opp]):
            s_a, ga, s_b, gb = f_opt, g_opt, f_opp, g_opp
        else:
            s_a, ga, s_b, gb = f_opp, g_opp, f_opt, g_opt

        decision = evaluate_decision_and_xai(
            session_id=self.session_id,
            artifact_id=engine.manifest["artifact_id"],
            xai_method=engine.manifest["xai"]["method"],
            calibration=engine.manifest["calibration"],
            bucket_scores=bucket_scores,
            yaw_sign_mismatch=self.collector.yaw_sign_mismatch,
            landmark_missing=(len(bucket_scores) == 0),
            lighting_imbalance=med_dl,
            matched_pair_pose_err_deg=max_pose_err,
            side_pair_missing=(not any(b > 0 and -b in self.scores for b in self.scores)),
            side_mask_underflow=(self.underflows.get(b_opt, False) or self.underflows.get(b_opp, False)),
            angle_mask_underflow=(self.underflows.get(b_opt, False) or self.underflows.get(b_front, False)),
            side_shapley_fn=lambda: engine.compute_4slot_contrast_xai(s_a, ga, s_b, gb),
            angle_shapley_fn=lambda: engine.compute_4slot_contrast_xai(f_opt, g_opt, f_front, g_front),
            max_pair_pose_err_deg=engine.max_pair_pose_err_deg,
        )
        build_korean_explanation(decision, geom_opt=g_opt, geom_front=g_front)
        decision["sprite_sign_mult"] = engine.sprite_sign_mult
        decision["bucket_scores"] = {str(b): round(float(self.scores[b]), 5) for b in sorted(self.scores)}
        return decision

    def work(self, engine: V4Engine) -> None:
        self.loading = False
        self.artifact_id = engine.manifest["artifact_id"]
        self.device_name = engine.device
        while not self.closed.is_set():
            if self.finish_event.is_set() and self.jobs.empty() and self.result is None:
                self.analyzing = True
                self.result = self._run_final_analysis(engine)
                self.analyzing = False
                return
            try:
                b = self.jobs.get(timeout=0.2)
            except queue.Empty:
                continue
            fr = self.collector.frames.get(b)
            if fr is None:
                continue
            sc, gm, uf = engine.score_frame(fr)
            self.scores[b] = sc
            self.geoms[b] = gm
            self.underflows[b] = bool(uf)

    def status(self) -> dict[str, Any]:
        if self.error:
            raise ValueError(self.error)
        return {
            "loading": self.loading,
            "scored": len(self.scores),
            "total": len(self.collector.buckets),
            "complete": self.collector.is_complete(),
            "can_finish": self.collector.can_finish(),
            "analyzing": self.analyzing,
            "result": self.result,
        }

    def submit_feedback(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.result is None:
            raise ValueError("분석이 끝난 뒤에 피드백을 남길 수 있어요.")
        import mediapipe as mp
        import platform

        sat = payload.get("user_satisfaction_1to5")
        sel_yaw = payload.get("user_selected_yaw_deg")
        rec = {
            "session_id": self.session_id,
            "artifact_id": self.artifact_id,
            "os_platform": platform.system().lower(),
            "device": self.device_name,
            "mediapipe_version": getattr(mp, "__version__", "unknown"),
            "captured_buckets": len(self.collector.frames),
            "lighting_imbalance": self.result.get("lighting_imbalance"),
            "lighting_warning_fired": bool(self.result.get("lighting_warning")),
            "better_side": self.result.get("better_side"),
            "stage1_abstained": bool(self.result.get("stage1_abstained")),
            "optimal_yaw_deg": self.result.get("optimal_yaw_deg"),
            "side_xai_abstained": bool(self.result["xai"]["side_xai"]["abstained"]),
            "angle_xai_abstained": bool(self.result["xai"]["angle_xai"]["abstained"]),
            "user_satisfaction_1to5": int(sat) if sat is not None else None,
            "user_selected_yaw_deg": float(sel_yaw) if sel_yaw is not None else None,
        }
        out = append_feedback(rec, ROOT / "feedback_v4.jsonl")
        return {"saved": out is not None}

    def save(self) -> str:
        if self.result is None:
            raise ValueError("분석이 끝나면 저장할 수 있어요.")
        if self.saved_path:
            return self.saved_path
        folder = ROOT / datetime.now().strftime("SelfieV4_%Y%m%d_%H%M%S_%f")
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for b in sorted(self.collector.frames.keys()):
            fr = self.collector.frames[b]
            cv2.imencode(".png", cv2.cvtColor(fr.crop_rgb, cv2.COLOR_RGB2BGR))[1].tofile(
                str(folder / f"bucket_{b:+d}.png")
            )
            rows.append(
                {
                    "bucket_deg": b,
                    "measured_yaw_deg": round(fr.yaw_deg, 2),
                    "pitch_deg": round(fr.pitch_deg, 2),
                    "roll_deg": round(fr.roll_deg, 2),
                    "sharpness": round(fr.sharp, 2),
                    "delta_l_cheek": round(fr.delta_l_cheek, 4),
                    "score_sym": round(self.scores.get(b, 0.0), 6),
                }
            )
        with (folder / "scores_v4.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        (folder / "summary_v4.json").write_text(
            json.dumps(self.result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        self.saved_path = str(folder)
        return self.saved_path
