"""SelfiePreference v4.1 Engine: single frozen DINOv2-base (768D L2 patch_mean) + flip-sym geometry + 4-slot XAI."""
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
    from core.geometry import GEOM_FEATURE_NAMES, extract_geom_features, extract_geom_sym_from_crop, flip_geom_features
    from core.masks import REGION_IDS, compute_region_patch_masks
    from core.model import FrozenDinov2PatchBackbone, UnifiedScorer, compute_4slot_pixel_masks, occlude_pixels
    from core.xai import SLOTS_4, build_korean_explanation, evaluate_decision_and_xai, loo_4slot
    from src.capture import CaptureFrame, FreeSweepCollector, SWEEP_BUCKETS, create_models
except ImportError:  # pragma: no cover
    from ..core.artifact import load_bundle
    from ..core.feedback import append_feedback
    from ..core.geometry import GEOM_FEATURE_NAMES, extract_geom_features, extract_geom_sym_from_crop, flip_geom_features
    from ..core.masks import REGION_IDS, compute_region_patch_masks
    from ..core.model import FrozenDinov2PatchBackbone, UnifiedScorer, compute_4slot_pixel_masks, occlude_pixels
    from ..core.xai import SLOTS_4, build_korean_explanation, evaluate_decision_and_xai, loo_4slot
    from capture import CaptureFrame, FreeSweepCollector, SWEEP_BUCKETS, create_models

ROOT = Path(__file__).resolve().parents[1]
CSV_FIELDNAMES = (
    "bucket_deg",
    "measured_yaw_deg",
    "pitch_deg",
    "roll_deg",
    "sharpness",
    "delta_l_cheek",
    "score_sym",
)


def load_v4_manifest_meta(bundle_dir: Path | None = None) -> dict[str, Any]:
    """Read weights/v4/manifest.json synchronously without loading PyTorch or DINOv2."""
    path = (bundle_dir or (ROOT / "weights" / "v4")) / "manifest.json"
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def encode_preview(tile: np.ndarray) -> str:
    buf = cv2.imencode(".jpg", cv2.cvtColor(tile, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1]
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


class V4Engine:
    """Single-backbone v4.1 engine (DINOv2-base 768D/1536D + flip-sym MediaPipe geometry, zero OpenCLIP)."""

    def __init__(self, bundle_dir: Path | None = None, model_dir: Path | None = None) -> None:
        bdir = bundle_dir or (ROOT / "weights" / "v4")
        mdir = model_dir or (ROOT / "data" / "dinov2-base")
        st_path = mdir / "model.safetensors"
        if not st_path.is_file():
            raise FileNotFoundError(
                f"Missing DINOv2 weights: {st_path}. Run 'python prepare_models.py' first."
            )
        self.manifest, self.weights = load_bundle(bdir, dinov2_safetensors_path=st_path)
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
        bl_cfg = self.manifest["calibration"].get("ear_diff_yaw_baseline")
        self._ear_diff_yaw_baseline: tuple[float, float] | None = (
            (float(bl_cfg[0]), float(bl_cfg[1])) if bl_cfg is not None else None
        )
        self._geom_landmarker: Any = None
        lm_task = ROOT / "data" / "face_landmarker.task"
        if lm_task.is_file():
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            self._geom_landmarker = mp_vision.FaceLandmarker.create_from_options(
                mp_vision.FaceLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_buffer=lm_task.read_bytes()),
                    output_facial_transformation_matrixes=True,
                    num_faces=1,
                    min_face_detection_confidence=0.4,
                    min_face_presence_confidence=0.4,
                )
            )

    def _extract_geom(self, frame: CaptureFrame) -> dict[str, float]:
        if self._geom_landmarker is not None:
            return extract_geom_sym_from_crop(
                self._geom_landmarker, frame.crop_rgb, frame.lm_crop_px, frame.yaw_deg
            )
        return extract_geom_features(frame.lm_crop_px, frame.yaw_deg)

    def _xai_geom_baseline(self, yaw_deg: float) -> dict[str, float] | None:
        if self._ear_diff_yaw_baseline is None:
            return None
        c0, c1 = self._ear_diff_yaw_baseline
        bl = {k: 0.0 for k in GEOM_FEATURE_NAMES}
        bl["ear_diff"] = float(c0 + c1 * abs(float(yaw_deg)))
        return bl

    def score_frame(self, frame: CaptureFrame) -> tuple[float, dict[str, float], np.ndarray]:
        geom = self._extract_geom(frame)
        mask_out = compute_region_patch_masks(
            frame.lm_crop_px,
            image_size=224,
            patch_size=14,
            min_patch_weight=float(self.manifest["regions"].get("min_patch_weight", 0.5)),
        )
        dm = mask_out["discrete_masks"]
        if self.manifest["xai"].get("method") == "pixel_occlusion_4region":
            h, w = frame.crop_rgb.shape[:2]
            slot_masks = compute_4slot_pixel_masks(frame.lm_crop_px, h, w)
            min_px = 16
            underflow = any(int(slot_masks[s].sum()) < min_px for s in SLOTS_4)
        else:
            underflow = bool(mask_out["underflow_regions"])
        score = self.scorer.score_sym(frame.crop_rgb, dm, frame.yaw_deg, geom)
        return float(score), geom, np.array(underflow, dtype=bool)

    def score_bucket_samples(
        self, samples: list[CaptureFrame], rep: CaptureFrame
    ) -> tuple[float, dict[str, float], np.ndarray]:
        """Batch-score up to N frames in one bucket and return their median S_sym."""
        if len(samples) <= 1:
            return self.score_frame(rep)
        crops: list[np.ndarray] = []
        geoms: list[dict[str, float]] = []
        geoms_f: list[dict[str, float]] = []
        for fr in samples:
            crops.append(fr.crop_rgb)
            crops.append(np.ascontiguousarray(fr.crop_rgb[:, ::-1, :]))
            g = self._extract_geom(fr)
            geoms.append(g)
            geoms_f.append(flip_geom_features(g))
        feats = self.backbone.encode_batch(crops)
        sample_scores: list[float] = []
        for i, fr in enumerate(samples):
            s_o = self.scorer.score_from_feat(feats[2 * i], fr.yaw_deg, geoms[i])
            s_f = self.scorer.score_from_feat(feats[2 * i + 1], -fr.yaw_deg, geoms_f[i])
            sample_scores.append(0.5 * (s_o + s_f))
        score_med = float(np.median(sample_scores))
        rep_geom = next((geoms[i] for i, fr in enumerate(samples) if fr.frame_id == rep.frame_id), None)
        if rep_geom is None:
            rep_geom = self._extract_geom(rep)
        if self.manifest["xai"].get("method") == "pixel_occlusion_4region":
            h, w = rep.crop_rgb.shape[:2]
            slot_masks = compute_4slot_pixel_masks(rep.lm_crop_px, h, w)
            underflow = any(int(slot_masks[s].sum()) < 16 for s in SLOTS_4)
        else:
            mask_out = compute_region_patch_masks(
                rep.lm_crop_px,
                image_size=224,
                patch_size=14,
                min_patch_weight=float(self.manifest["regions"].get("min_patch_weight", 0.5)),
            )
            underflow = bool(mask_out["underflow_regions"])
        return score_med, rep_geom, np.array(underflow, dtype=bool)

    def _score_frame_with_slot_occlusions(self, frame: CaptureFrame, geom: dict[str, float]) -> dict[str, float]:
        """Batched 4-slot pixel occlusion (full + 4 slots, orig + flip = 10 crops in 1 forward pass)."""
        fill_mode = str(self.manifest["xai"].get("occlusion_fill", "face_mean_rgb"))
        crops: list[np.ndarray] = [frame.crop_rgb, np.ascontiguousarray(frame.crop_rgb[:, ::-1, :])]
        for slot in SLOTS_4:
            oc = occlude_pixels(frame.crop_rgb, frame.lm_crop_px, slot, fill_mode=fill_mode)
            crops.append(oc)
            crops.append(np.ascontiguousarray(oc[:, ::-1, :]))
        feats = self.backbone.encode_batch(crops)
        geom_f = flip_geom_features(geom)
        base_o = self._xai_geom_baseline(frame.yaw_deg)
        base_f = flip_geom_features(base_o) if base_o is not None else None

        out: dict[str, float] = {}
        keys = ("full",) + SLOTS_4
        for idx, k in enumerate(keys):
            dropped = (k,) if k in REGION_IDS else ()
            s_o = self.scorer.score_from_feat(
                feats[2 * idx], frame.yaw_deg, geom, dropped_regions=dropped, geom_baseline=base_o
            )
            s_f = self.scorer.score_from_feat(
                feats[2 * idx + 1], -frame.yaw_deg, geom_f, dropped_regions=dropped, geom_baseline=base_f
            )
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
        meta = engine_hint.manifest if engine_hint else load_v4_manifest_meta()
        pp = meta.get("preprocess") or {}
        cal = meta.get("calibration") or {}
        buckets = engine_hint.buckets if engine_hint else tuple(int(b) for b in pp.get("bucket_centers_deg", SWEEP_BUCKETS))
        l_thr = engine_hint.lighting_threshold if engine_hint else float(cal.get("lighting_warn_threshold", 0.20))
        min_pairs = engine_hint.min_symmetric_pairs if engine_hint else int(pp.get("min_symmetric_pairs", 2))
        self._lock = threading.RLock()
        self.collector = FreeSweepCollector(
            buckets=buckets, min_symmetric_pairs=min_pairs, lighting_threshold=l_thr
        )
        self.scores: dict[int, float] = {}
        self.geoms: dict[int, dict[str, float]] = {}
        self.underflows: dict[int, bool] = {}
        self._scored_frame_ids: dict[int, tuple[int, ...]] = {}
        self.jobs: queue.Queue[int] = queue.Queue()
        self.finish_event = threading.Event()
        self.closed = threading.Event()
        self.loading = True
        self.analyzing = False
        self.error = ""
        self.result: dict[str, Any] | None = None
        self.last = time.monotonic()
        self.saved_path: str | None = None
        self.artifact_id = str(meta.get("artifact_id", "pending"))
        self.device_name = engine_hint.device if engine_hint else "cpu"

    def frame(self, det, mesh, rgb: np.ndarray, active: bool) -> dict[str, Any]:
        with self._lock:
            if self.closed.is_set() or self.finish_event.is_set():
                med_dl, warn_dl = self.collector.lighting_summary()
                return {
                    "yaw": None,
                    "pitch": None,
                    "roll": None,
                    "pitch_ok": True,
                    "roll_ok": True,
                    "pitch_range": [-6.0, 10.0],
                    "pitch_target": 2.0,
                    "face_ratio": None,
                    "dist_ok": True,
                    "dist_state": "ok",
                    "face_ratio_range": [0.28, 0.50],
                    "hint": "분석이 진행 중이에요.",
                    "done": sorted(self.collector.frames.keys()),
                    "full_done": sorted(
                        b
                        for b in self.collector.buckets
                        if len(self.collector.bucket_samples.get(b, ())) >= self.collector.min_samples_complete
                    ),
                    "sample_counts": {
                        str(b): len(self.collector.bucket_samples.get(b, ())) for b in self.collector.buckets
                    },
                    "min_samples_complete": self.collector.min_samples_complete,
                    "updated": None,
                    "count": len(self.collector.frames),
                    "total": len(self.collector.buckets),
                    "can_finish": self.collector.can_finish(),
                    "complete": self.collector.is_complete(),
                    "lighting_imbalance": med_dl,
                    "lighting_warning": warn_dl,
                    "yaw_sign_ok": not self.collector.yaw_sign_mismatch,
                }
            prev_sigs = {
                b: tuple(f.frame_id for f in self.collector.bucket_samples.get(b, ()))
                for b in self.collector.buckets
            }
            info = self.collector.step(det, mesh, rgb, active)
            b_upd = info.get("updated")
            if b_upd is not None:
                cur_sig = tuple(f.frame_id for f in self.collector.bucket_samples.get(b_upd, ()))
                if cur_sig != prev_sigs.get(b_upd):
                    self.jobs.put(int(b_upd))
            if info["complete"]:
                self.finish_event.set()
            return info

    def trigger_finish(self) -> None:
        with self._lock:
            if not self.collector.can_finish():
                raise ValueError("정면(0°)과 대칭되는 최소 2쌍의 각도를 먼저 촬영해 주세요.")
            self.finish_event.set()

    def photos_payload(self) -> dict[str, str]:
        with self._lock:
            snap = sorted(self.collector.frames.items())
        return {str(b): encode_preview(f.crop_rgb) for b, f in snap}

    def _run_final_analysis(self, engine: V4Engine) -> dict[str, Any]:
        # Drain queued updates, then snapshot frames to ensure scores/geoms/frames match 100%.
        while True:
            try:
                self.jobs.get_nowait()
            except queue.Empty:
                break
        with self._lock:
            frames_snap = dict(self.collector.frames)
            samples_snap = {
                b: list(self.collector.bucket_samples.get(b) or ([fr] if fr is not None else []))
                for b, fr in frames_snap.items()
            }
            med_dl, _ = self.collector.lighting_summary()
            yaw_mismatch = bool(self.collector.yaw_sign_mismatch)
            scored_ids_snap = dict(self._scored_frame_ids)
            scores_snap = dict(self.scores)
            geoms_snap = dict(self.geoms)
            underflows_snap = dict(self.underflows)

        for b, fr in sorted(frames_snap.items()):
            s_list = samples_snap[b]
            sig = tuple(x.frame_id for x in s_list) if s_list else (fr.frame_id,)
            if scored_ids_snap.get(b) != sig:
                if hasattr(engine, "score_bucket_samples"):
                    sc, gm, uf = engine.score_bucket_samples(s_list, fr)
                else:
                    sc, gm, uf = engine.score_frame(fr)
                scores_snap[b] = sc
                geoms_snap[b] = gm
                underflows_snap[b] = bool(uf)
                scored_ids_snap[b] = sig
        with self._lock:
            self.scores.update(scores_snap)
            self.geoms.update(geoms_snap)
            self.underflows.update(underflows_snap)
            self._scored_frame_ids.update(scored_ids_snap)

        def _attach_meta(dec: dict[str, Any]) -> dict[str, Any]:
            dec["sprite_sign_mult"] = engine.sprite_sign_mult
            dec["bucket_scores"] = {str(b): round(float(scores_snap[b]), 5) for b in sorted(scores_snap)}
            dec["bucket_sample_counts"] = {str(b): len(samples_snap[b]) for b in sorted(samples_snap)}
            return dec

        bucket_scores = {float(frames_snap[b].yaw_deg): float(sc) for b, sc in scores_snap.items()}
        any_sym_pair = any(b > 0 and -b in frames_snap for b in frames_snap)

        # First pass (no XAI callbacks) to determine optimal yaw & winning side for contrast selection
        pre = evaluate_decision_and_xai(
            session_id=self.session_id,
            artifact_id=engine.manifest["artifact_id"],
            xai_method=engine.manifest["xai"]["method"],
            calibration=engine.manifest["calibration"],
            bucket_scores=bucket_scores,
            yaw_sign_mismatch=yaw_mismatch,
            landmark_missing=(len(bucket_scores) == 0),
            lighting_imbalance=med_dl,
            matched_pair_pose_err_deg=None,
            side_pair_missing=(not any_sym_pair),
            max_pair_pose_err_deg=engine.max_pair_pose_err_deg,
        )
        opt_yaw = pre.get("optimal_yaw_deg")
        if opt_yaw is None or 0 not in frames_snap:
            build_korean_explanation(pre)
            return _attach_meta(pre)

        front_yaw = float(engine.manifest["calibration"].get("front_yaw_deg", 5.0))
        b_opt = min(sorted(frames_snap.keys()), key=lambda b: abs(float(frames_snap[b].yaw_deg) - float(opt_yaw)))
        f_opt, g_opt = frames_snap[b_opt], geoms_snap[b_opt]
        f_front, g_front = frames_snap[0], geoms_snap[0]

        b_opp: int | None = None
        pair_pose_err: float | None = None
        pair_missing = False
        if abs(float(opt_yaw)) <= front_yaw or b_opt == 0:
            b_opp = None
        else:
            opp_cands = [b for b in sorted(frames_snap.keys()) if (frames_snap[b].yaw_deg * f_opt.yaw_deg) < 0.0]
            if opp_cands:
                b_opp = min(opp_cands, key=lambda b: abs(abs(frames_snap[b].yaw_deg) - abs(f_opt.yaw_deg)))
                pair_pose_err = abs(abs(f_opt.yaw_deg) - abs(frames_snap[b_opp].yaw_deg))
            else:
                pair_missing = True

        side_fn = None
        if b_opp is not None:
            b_pos = b_opt if f_opt.yaw_deg > 0.0 else b_opp
            b_neg = b_opp if f_opt.yaw_deg > 0.0 else b_opt
            if pre.get("better_side") == "right":
                s_a, ga, s_b, gb = frames_snap[b_pos], geoms_snap[b_pos], frames_snap[b_neg], geoms_snap[b_neg]
            else:
                s_a, ga, s_b, gb = frames_snap[b_neg], geoms_snap[b_neg], frames_snap[b_pos], geoms_snap[b_pos]
            side_fn = lambda: engine.compute_4slot_contrast_xai(s_a, ga, s_b, gb)

        decision = evaluate_decision_and_xai(
            session_id=self.session_id,
            artifact_id=engine.manifest["artifact_id"],
            xai_method=engine.manifest["xai"]["method"],
            calibration=engine.manifest["calibration"],
            bucket_scores=bucket_scores,
            yaw_sign_mismatch=yaw_mismatch,
            landmark_missing=(len(bucket_scores) == 0),
            lighting_imbalance=med_dl,
            matched_pair_pose_err_deg=pair_pose_err,
            side_pair_missing=pair_missing,
            side_mask_underflow=(underflows_snap.get(b_opt, False) or (underflows_snap.get(b_opp, False) if b_opp is not None else False)),
            angle_mask_underflow=(underflows_snap.get(b_opt, False) or underflows_snap.get(0, False)),
            side_shapley_fn=side_fn,
            angle_shapley_fn=lambda: engine.compute_4slot_contrast_xai(f_opt, g_opt, f_front, g_front),
            max_pair_pose_err_deg=engine.max_pair_pose_err_deg,
        )
        build_korean_explanation(decision)
        return _attach_meta(decision)

    def work(self, engine: V4Engine) -> None:
        self.loading = False
        self.artifact_id = engine.manifest["artifact_id"]
        self.device_name = engine.device
        while not self.closed.is_set():
            if self.finish_event.is_set() and self.jobs.empty() and self.result is None:
                self.analyzing = True
                try:
                    self.result = self._run_final_analysis(engine)
                finally:
                    self.analyzing = False
                return
            try:
                b = self.jobs.get(timeout=0.2)
            except queue.Empty:
                continue
            with self._lock:
                fr = self.collector.frames.get(b)
                s_list = list(self.collector.bucket_samples.get(b) or ([fr] if fr is not None else []))
                if fr is None:
                    continue
                sig = tuple(x.frame_id for x in s_list)
                if self._scored_frame_ids.get(b) == sig:
                    continue
            if hasattr(engine, "score_bucket_samples"):
                sc, gm, uf = engine.score_bucket_samples(s_list, fr)
            else:
                sc, gm, uf = engine.score_frame(fr)
            with self._lock:
                if self._scored_frame_ids.get(b) != sig:
                    self.scores[b] = sc
                    self.geoms[b] = gm
                    self.underflows[b] = bool(uf)
                    self._scored_frame_ids[b] = sig

    def status(self) -> dict[str, Any]:
        if self.error:
            raise ValueError(self.error)
        with self._lock:
            count = len(self.collector.frames)
            scored = len(self.scores)
            total = len(self.collector.buckets)
            complete = self.collector.is_complete()
            can_finish = self.collector.can_finish()
        return {
            "loading": self.loading,
            "scored": scored,
            "count": count,
            "total": total,
            "complete": complete,
            "can_finish": can_finish,
            "analyzing": self.analyzing,
            "result": self.result,
        }

    def submit_feedback(self, payload: Any) -> dict[str, Any]:
        if self.result is None:
            raise ValueError("분석이 끝난 뒤에 피드백을 남길 수 있어요.")
        if not isinstance(payload, dict):
            raise ValueError("피드백 형식이 올바르지 않아요.")
        import mediapipe as mp
        import platform

        sat = payload.get("user_satisfaction_1to5")
        if sat is not None and (isinstance(sat, bool) or not isinstance(sat, int)):
            raise ValueError("만족도는 1~5 사이의 정수여야 해요.")
        sel_yaw = payload.get("user_selected_yaw_deg")
        if sel_yaw is not None and (isinstance(sel_yaw, bool) or not isinstance(sel_yaw, (int, float))):
            raise ValueError("선호 각도 값이 올바르지 않아요.")
        with self._lock:
            captured_buckets = len(self.collector.frames)
        rec = {
            "session_id": self.session_id,
            "artifact_id": self.artifact_id,
            "os_platform": platform.system().lower(),
            "device": self.device_name,
            "mediapipe_version": getattr(mp, "__version__", "unknown"),
            "captured_buckets": captured_buckets,
            "lighting_imbalance": self.result.get("lighting_imbalance"),
            "lighting_warning_fired": bool(self.result.get("lighting_warning")),
            "better_side": self.result.get("better_side"),
            "stage1_abstained": bool(self.result.get("stage1_abstained")),
            "optimal_yaw_deg": self.result.get("optimal_yaw_deg"),
            "side_xai_abstained": bool(self.result["xai"]["side_xai"]["abstained"]),
            "angle_xai_abstained": bool(self.result["xai"]["angle_xai"]["abstained"]),
            "user_satisfaction_1to5": sat,
            "user_selected_yaw_deg": float(sel_yaw) if sel_yaw is not None else None,
        }
        out = append_feedback(rec, ROOT / "feedback_v4.jsonl")
        return {"saved": out is not None}

    def save(self) -> str:
        if self.result is None:
            raise ValueError("분석이 끝나면 저장할 수 있어요.")
        if self.saved_path:
            return self.saved_path
        with self._lock:
            frames_snap = sorted(self.collector.frames.items())
            scores_snap = dict(self.scores)
        folder = ROOT / datetime.now().strftime("SelfieV4_%Y%m%d_%H%M%S_%f")
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for b, fr in frames_snap:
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
                    "score_sym": round(scores_snap.get(b, 0.0), 6),
                }
            )
        with (folder / "scores_v4.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)
        (folder / "summary_v4.json").write_text(
            json.dumps(self.result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        self.saved_path = str(folder)
        return self.saved_path
