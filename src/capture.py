"""SelfiePreference v4 capture & free-sweep collector (canonical yaw < 0 = left cheek)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import cv2
import mediapipe as mp
import numpy as np

try:
    from core.crop import compute_cheek_lighting, crop_square_with_padding, project_landmarks_to_crop
    from core.pose import check_yaw_sign_anatomical, rotation_matrix_to_canonical_ypr
except ImportError:  # pragma: no cover
    from ..core.crop import compute_cheek_lighting, crop_square_with_padding, project_landmarks_to_crop
    from ..core.pose import check_yaw_sign_anatomical, rotation_matrix_to_canonical_ypr

TASK = Path(__file__).resolve().parents[1] / "data" / "face_landmarker.task"
vision = mp.tasks.vision

SWEEP_BUCKETS: tuple[int, ...] = (-30, -20, -10, 0, 10, 20, 30)
BUCKET_TOL_DEG = 3.0
MIN_SYMMETRIC_PAIRS = 2
FRONT_YAW_DEG = 5.0
PITCH_TARGET_DEG = 2.0
PITCH_MIN_DEG = -6.0
PITCH_MAX_DEG = 10.0
ROLL_MAX_DEG = 8.0
FACE_RATIO_MIN = 0.28
FACE_RATIO_MAX = 0.50
FACE_RATIO_TARGET = 0.38
MAX_SAMPLES_PER_BUCKET = 3
MIN_SAMPLES_COMPLETE = 2
MIN_SAMPLE_FRAME_GAP = 2


def create_models():
    """Load MediaPipe BlazeFace detector & FaceLandmarker strictly from asset buffer."""
    with ZipFile(TASK) as bundle:
        weights = bundle.read("face_detector.tflite")
    face = vision.FaceDetector.create_from_options(
        vision.FaceDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=weights),
            min_detection_confidence=0.5,
        )
    )
    pose = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=TASK.read_bytes()),
            output_facial_transformation_matrixes=True,
        )
    )
    return face, pose


def _mp_image(rgb: np.ndarray):
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))


def crop_face_with_meta(face, rgb: np.ndarray):
    """Fail-closed blazeface_135 crop returning (crop_rgb_224, crop_meta) or None."""
    boxes = [d.bounding_box for d in face.detect(_mp_image(rgb)).detections]
    if not boxes:
        return None
    b = max(boxes, key=lambda r: r.width * r.height)
    try:
        return crop_square_with_padding(
            rgb, (b.origin_x, b.origin_y, b.width, b.height), margin=1.35, out_size=224
        )
    except ValueError:
        return None


def crop_face(face, rgb: np.ndarray):
    res = crop_face_with_meta(face, rgb)
    return None if res is None else res[0]


@dataclass
class CaptureFrame:
    bucket_deg: int
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    sharp: float
    crop_rgb: np.ndarray
    lm_crop_px: np.ndarray
    delta_l_cheek: float
    frame_id: int


def inspect_frame(mesh, rgb: np.ndarray, *, lighting_threshold: float = 0.20) -> dict:
    """Measure canonical pose, quality gates, landmarks, and frontal ΔL_cheek."""
    h, w = rgb.shape[:2]
    scale = min(1.0, 640.0 / max(h, w))
    small = cv2.resize(rgb, None, fx=scale, fy=scale) if scale < 1.0 else rgb
    res = mesh.detect(_mp_image(small))
    if not res.face_landmarks or not res.facial_transformation_matrixes:
        return {"ok": False, "yaw": None, "pitch": None, "roll": None, "pitch_ok": False, "roll_ok": False, "face_ratio": None, "dist_ok": False, "dist_state": "none", "hint": "얼굴을 화면 중앙에 맞춰 주세요", "yaw_sign_ok": True}

    rot = np.asarray(res.facial_transformation_matrixes[0], dtype=np.float64)
    yaw, pitch, roll = rotation_matrix_to_canonical_ypr(rot)
    pitch_ok = bool(PITCH_MIN_DEG <= pitch <= PITCH_MAX_DEG)
    roll_ok = bool(abs(roll) <= ROLL_MAX_DEG)
    pts = np.array([(v.x * w, v.y * h) for v in res.face_landmarks[0]], dtype=np.float32)
    yaw_sign_ok = check_yaw_sign_anatomical(yaw, pts)

    dist = lambda a, b: float(np.linalg.norm(pts[a] - pts[b]))
    lo = pts.min(axis=0).astype(int)
    hi = pts.max(axis=0).astype(int)
    face_ratio = float(hi[1] - lo[1]) / float(max(1, h))
    if int(hi[0] - lo[0]) < 40 or int(hi[1] - lo[1]) < 80 or face_ratio < FACE_RATIO_MIN:
        dist_state = "too_far"
    elif face_ratio > FACE_RATIO_MAX:
        dist_state = "too_close"
    else:
        dist_state = "ok"
    dist_ok = bool(dist_state == "ok")
    face_ratio_r = round(face_ratio, 3)

    delta_l = None
    light_warn = False
    if abs(yaw) <= FRONT_YAW_DEG:
        l_info = compute_cheek_lighting(rgb, pts, threshold=lighting_threshold)
        delta_l = float(l_info["delta_l_cheek"])
        light_warn = bool(l_info["lighting_warning"])

    if not yaw_sign_ok:
        return {"ok": False, "yaw": yaw, "pitch": pitch, "roll": roll, "pitch_ok": pitch_ok, "roll_ok": roll_ok, "face_ratio": face_ratio_r, "dist_ok": dist_ok, "dist_state": dist_state, "hint": "카메라 반전 설정을 확인해 주세요", "yaw_sign_ok": False, "delta_l_cheek": delta_l, "lighting_warning": light_warn}
    if int(lo.min()) < 1 or int(hi[0]) >= w or int(hi[1]) >= h:
        return {"ok": False, "yaw": yaw, "pitch": pitch, "roll": roll, "pitch_ok": pitch_ok, "roll_ok": roll_ok, "face_ratio": face_ratio_r, "dist_ok": dist_ok, "dist_state": dist_state, "hint": "얼굴 전체가 화면에 보이게 해 주세요", "yaw_sign_ok": True, "delta_l_cheek": delta_l, "lighting_warning": light_warn}
    if dist_state == "too_far":
        return {"ok": False, "yaw": yaw, "pitch": pitch, "roll": roll, "pitch_ok": pitch_ok, "roll_ok": roll_ok, "face_ratio": face_ratio_r, "dist_ok": False, "dist_state": "too_far", "hint": "너무 멀어요 · 타원 안에 얼굴이 차도록 가까이 와 주세요", "yaw_sign_ok": True, "delta_l_cheek": delta_l, "lighting_warning": light_warn}
    if dist_state == "too_close":
        return {"ok": False, "yaw": yaw, "pitch": pitch, "roll": roll, "pitch_ok": pitch_ok, "roll_ok": roll_ok, "face_ratio": face_ratio_r, "dist_ok": False, "dist_state": "too_close", "hint": "너무 가까워요 · 타원 안에 들어오게 조금 뒤로 물러나 주세요", "yaw_sign_ok": True, "delta_l_cheek": delta_l, "lighting_warning": light_warn}
    if pitch > PITCH_MAX_DEG:
        return {"ok": False, "yaw": yaw, "pitch": pitch, "roll": roll, "pitch_ok": False, "roll_ok": roll_ok, "face_ratio": face_ratio_r, "dist_ok": dist_ok, "dist_state": dist_state, "hint": "고개가 들렸어요 · 턱을 살짝 당겨 내려 주세요", "yaw_sign_ok": True, "delta_l_cheek": delta_l, "lighting_warning": light_warn}
    if pitch < PITCH_MIN_DEG:
        return {"ok": False, "yaw": yaw, "pitch": pitch, "roll": roll, "pitch_ok": False, "roll_ok": roll_ok, "face_ratio": face_ratio_r, "dist_ok": dist_ok, "dist_state": dist_state, "hint": "고개가 숙여졌어요 · 턱을 살짝 들어 올려 주세요", "yaw_sign_ok": True, "delta_l_cheek": delta_l, "lighting_warning": light_warn}
    if abs(roll) > ROLL_MAX_DEG:
        return {"ok": False, "yaw": yaw, "pitch": pitch, "roll": roll, "pitch_ok": pitch_ok, "roll_ok": False, "face_ratio": face_ratio_r, "dist_ok": dist_ok, "dist_state": dist_state, "hint": "고개가 기울어졌어요 · 수평으로 맞춰 주세요", "yaw_sign_ok": True, "delta_l_cheek": delta_l, "lighting_warning": light_warn}
    ear_min = min(
        dist(159, 145) / max(1.0, dist(33, 133)),
        dist(386, 374) / max(1.0, dist(362, 263)),
    )
    if ear_min < 0.115:
        return {"ok": False, "yaw": yaw, "pitch": pitch, "roll": roll, "pitch_ok": pitch_ok, "roll_ok": roll_ok, "face_ratio": face_ratio_r, "dist_ok": dist_ok, "dist_state": dist_state, "hint": "눈을 자연스럽게 떠 주세요", "yaw_sign_ok": True, "delta_l_cheek": delta_l, "lighting_warning": light_warn}

    gray = cv2.cvtColor(rgb[lo[1] : hi[1], lo[0] : hi[0]], cv2.COLOR_RGB2GRAY)
    tile = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
    center = tile[32:96, 22:106]
    if float(center.mean()) < 42.0 or float(center.mean()) > 231.0:
        return {"ok": False, "yaw": yaw, "pitch": pitch, "roll": roll, "pitch_ok": pitch_ok, "roll_ok": roll_ok, "face_ratio": face_ratio_r, "dist_ok": dist_ok, "dist_state": dist_state, "hint": "얼굴에 비치는 빛의 밝기를 조절해 주세요", "yaw_sign_ok": True, "delta_l_cheek": delta_l, "lighting_warning": light_warn}
    sharp = float(cv2.Laplacian(tile, cv2.CV_32F).var())
    if sharp < 12.0:
        return {"ok": False, "yaw": yaw, "pitch": pitch, "roll": roll, "pitch_ok": pitch_ok, "roll_ok": roll_ok, "face_ratio": face_ratio_r, "dist_ok": dist_ok, "dist_state": dist_state, "hint": "잠시 천천히 움직여 초점을 맞춰 주세요", "yaw_sign_ok": True, "delta_l_cheek": delta_l, "lighting_warning": light_warn}

    return {
        "ok": True,
        "yaw": yaw,
        "pitch": pitch,
        "roll": roll,
        "pitch_ok": pitch_ok,
        "roll_ok": roll_ok,
        "face_ratio": face_ratio_r,
        "dist_ok": dist_ok,
        "dist_state": dist_state,
        "sharp": sharp,
        "pts": pts,
        "delta_l_cheek": delta_l,
        "lighting_warning": light_warn,
        "yaw_sign_ok": True,
        "hint": "조명이 한쪽으로 쏠렸어요. 정면 빛을 맞춰 주세요" if light_warn else "좋아요! 무표정으로 고개를 좌우로 천천히 돌려 보세요",
    }


def _frame_quality_key(
    yaw_deg: float, bucket_deg: int, sharp: float, pitch_deg: float = PITCH_TARGET_DEG
) -> float:
    return (
        abs(float(yaw_deg) - float(bucket_deg))
        + 0.35 * abs(float(pitch_deg) - PITCH_TARGET_DEG)
        - min(float(sharp), 300.0) / 1000.0
    )


class FreeSweepCollector:
    """Order-independent ±30° 7-bucket collector keeping the sharpest, closest frame per bucket."""

    def __init__(
        self,
        buckets: tuple[int, ...] = SWEEP_BUCKETS,
        *,
        tol_deg: float = BUCKET_TOL_DEG,
        min_symmetric_pairs: int = MIN_SYMMETRIC_PAIRS,
        lighting_threshold: float = 0.20,
        max_samples_per_bucket: int = MAX_SAMPLES_PER_BUCKET,
        min_samples_complete: int = MIN_SAMPLES_COMPLETE,
    ) -> None:
        self.buckets = tuple(int(b) for b in buckets)
        self.tol_deg = float(tol_deg)
        self.min_symmetric_pairs = int(min_symmetric_pairs)
        self.lighting_threshold = float(lighting_threshold)
        self.max_samples_per_bucket = max(1, int(max_samples_per_bucket))
        self.min_samples_complete = max(1, min(int(min_samples_complete), self.max_samples_per_bucket))
        self.frames: dict[int, CaptureFrame] = {}
        self.bucket_samples: dict[int, list[CaptureFrame]] = {}
        self.front_lighting_samples: list[float] = []
        self.yaw_sign_mismatch = False
        self._yaw_mismatch_streak = 0
        self.frame_id = 0

    def lighting_summary(self) -> tuple[float | None, bool]:
        if not self.front_lighting_samples:
            return None, False
        med = float(np.median(self.front_lighting_samples[-7:]))
        return round(med, 4), bool(abs(med) > self.lighting_threshold)

    def can_finish(self) -> bool:
        if 0 not in self.frames:
            return False
        pos_buckets = [b for b in self.buckets if b > 0]
        n_pairs = sum(1 for b in pos_buckets if (b in self.frames and -b in self.frames))
        return n_pairs >= self.min_symmetric_pairs

    def is_complete(self) -> bool:
        return all(len(self.bucket_samples.get(b, ())) >= self.min_samples_complete for b in self.buckets)

    def step(self, detector, mesh, rgb: np.ndarray, active: bool) -> dict:
        self.frame_id += 1
        info = inspect_frame(mesh, rgb, lighting_threshold=self.lighting_threshold)
        if active:
            if (
                not info["yaw_sign_ok"]
                and info["yaw"] is not None
                and abs(float(info["yaw"])) >= 12.0
            ):
                self._yaw_mismatch_streak += 1
                if self._yaw_mismatch_streak >= 3:
                    self.yaw_sign_mismatch = True
            elif info["yaw_sign_ok"] and info["ok"]:
                self._yaw_mismatch_streak = 0

        dl = info.get("delta_l_cheek")
        if active and info["ok"] and dl is not None:
            self.front_lighting_samples.append(float(dl))

        updated_bucket = None
        if active and info["ok"]:
            yaw = float(info["yaw"])
            best_b = min(self.buckets, key=lambda b: abs(yaw - float(b)))
            if abs(yaw - float(best_b)) <= self.tol_deg:
                new_key = _frame_quality_key(yaw, best_b, float(info["sharp"]), float(info["pitch"]))
                samples = self.bucket_samples.setdefault(best_b, [])
                replace_idx: int | None = None
                append_new = False
                if len(samples) == 0:
                    append_new = True
                elif len(samples) < self.max_samples_per_bucket:
                    if self.frame_id - samples[-1].frame_id >= MIN_SAMPLE_FRAME_GAP:
                        append_new = True
                    elif new_key < _frame_quality_key(
                        samples[-1].yaw_deg, best_b, samples[-1].sharp, samples[-1].pitch_deg
                    ):
                        replace_idx = len(samples) - 1
                else:
                    worst_i = max(
                        range(len(samples)),
                        key=lambda i: _frame_quality_key(
                            samples[i].yaw_deg, best_b, samples[i].sharp, samples[i].pitch_deg
                        ),
                    )
                    if new_key < _frame_quality_key(
                        samples[worst_i].yaw_deg, best_b, samples[worst_i].sharp, samples[worst_i].pitch_deg
                    ):
                        replace_idx = worst_i

                if append_new or replace_idx is not None:
                    res = crop_face_with_meta(detector, rgb)
                    if res is not None:
                        crop_rgb, meta = res
                        lm_crop = project_landmarks_to_crop(info["pts"], meta, out_size=224)
                        dl_val = (
                            float(dl)
                            if dl is not None
                            else float(self.front_lighting_samples[-1])
                            if self.front_lighting_samples
                            else 0.0
                        )
                        cf = CaptureFrame(
                            bucket_deg=best_b,
                            yaw_deg=yaw,
                            pitch_deg=float(info["pitch"]),
                            roll_deg=float(info["roll"]),
                            sharp=float(info["sharp"]),
                            crop_rgb=crop_rgb,
                            lm_crop_px=lm_crop,
                            delta_l_cheek=dl_val,
                            frame_id=self.frame_id,
                        )
                        if append_new:
                            samples.append(cf)
                        else:
                            samples[replace_idx] = cf  # type: ignore[index]
                        self.frames[best_b] = min(
                            samples,
                            key=lambda f: _frame_quality_key(f.yaw_deg, best_b, f.sharp, f.pitch_deg),
                        )
                        updated_bucket = best_b

        if not active and dl is not None:
            rep_dl: float | None = round(float(dl), 4)
            rep_warn = bool(abs(float(dl)) > self.lighting_threshold)
        else:
            rep_dl, rep_warn = self.lighting_summary()
        sample_counts = {str(b): len(self.bucket_samples.get(b, ())) for b in self.buckets}
        full_done = sorted(
            b for b in self.buckets if len(self.bucket_samples.get(b, ())) >= self.min_samples_complete
        )
        return {
            "yaw": None if info["yaw"] is None else round(float(info["yaw"]), 2),
            "pitch": None if info["pitch"] is None else round(float(info["pitch"]), 2),
            "roll": None if info["roll"] is None else round(float(info["roll"]), 2),
            "pitch_ok": bool(info.get("pitch_ok", False)),
            "roll_ok": bool(info.get("roll_ok", False)),
            "pitch_range": [PITCH_MIN_DEG, PITCH_MAX_DEG],
            "pitch_target": PITCH_TARGET_DEG,
            "face_ratio": info.get("face_ratio"),
            "dist_ok": bool(info.get("dist_ok", False)),
            "dist_state": str(info.get("dist_state", "none")),
            "face_ratio_range": [FACE_RATIO_MIN, FACE_RATIO_MAX],
            "hint": info["hint"],
            "done": sorted(self.frames.keys()),
            "full_done": full_done,
            "sample_counts": sample_counts,
            "min_samples_complete": self.min_samples_complete,
            "updated": updated_bucket,
            "count": len(self.frames),
            "total": len(self.buckets),
            "can_finish": self.can_finish(),
            "complete": self.is_complete(),
            "lighting_imbalance": rep_dl,
            "lighting_warning": rep_warn,
            "yaw_sign_ok": bool(info["yaw_sign_ok"]) and (not self.yaw_sign_mismatch),
        }
