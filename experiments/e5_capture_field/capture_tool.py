"""Lightweight cross-platform (macOS/Windows CPU-only) teammate capture & self-labeling tool.

Captures a free-sweep 15-bucket yaw session (-35..+35 deg, 5 deg steps), monitors left/right
cheek luminance imbalance (non-blocking), lets the user visually label better side and
best/worst angles, and exports a single .zip bundle ready to share over KakaoTalk.

Zero PyTorch / transformers / OpenCLIP dependencies: requires only numpy, opencv-python, mediapipe.
"""
from __future__ import annotations

import argparse
import base64
import dataclasses
import datetime as dt
import hashlib
import http.server as http
import json
import math
import platform
import re
import secrets
import sys
import threading
import time
import traceback
import urllib.parse
import urllib.request
import webbrowser
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO_ROOT / "data"
TASK_PATH = MODEL_DIR / "face_landmarker.task"
TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
TASK_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"

DEFAULT_OUTPUT_DIR = REPO_ROOT / "local_captures"

# Canonical convention (docs/CONTRACTS.md Section 1):
#   yaw_deg < 0  => user's LEFT cheek exposed ("왼얼")
#   yaw_deg > 0  => user's RIGHT cheek exposed ("오얼")
YAW_SIGN_CONVENTION = "negative_left_face_exposed"
BUCKETS: tuple[int, ...] = (-35, -30, -25, -20, -15, -10, -5, 0, 5, 10, 15, 20, 25, 30, 35)
BUCKET_TOLERANCE_DEG = 2.4
SUBSET_7 = frozenset({-30, -20, -10, 0, 10, 20, 30})
SUBSET_9 = frozenset({-30, -25, -20, -10, 0, 10, 20, 25, 30})
SUBSET_15 = frozenset(BUCKETS)

LIGHTING_WARN_THRESHOLD = 0.25
RIGHT_CHEEK_IDX = (50, 101, 118, 119, 123, 205)  # person's right cheek (viewer left, unmirrored)
LEFT_CHEEK_IDX = (280, 330, 347, 348, 352, 425)  # person's left cheek (viewer right, unmirrored)
PREFERRED_PAIR_ANGLES = (20, 25, 30, 15, 10, 35, 5)

VALID_SESSION_TAGS = frozenset({"front_1", "front_2", "side_L", "side_R", "custom"})
VALID_PRIOR_BELIEFS = frozenset({"left_cheek", "right_cheek", "symmetric", "unknown"})
VALID_BETTER_SIDES = frozenset({"left_cheek", "right_cheek", "symmetric"})

MAX_UPLOAD_BYTES = 4_000_000
DOWNLOAD_TTL_SEC = 3600.0
SESSION_IDLE_TIMEOUT_SEC = 1800.0


def ensure_landmarker_model(task_path: Path = TASK_PATH) -> Path:
    """Download MediaPipe face_landmarker.task once and verify SHA-256."""
    if task_path.exists():
        digest = hashlib.sha256(task_path.read_bytes()).hexdigest()
        if digest == TASK_SHA256:
            return task_path
        raise ValueError(
            f"Unexpected SHA-256 for {task_path}: {digest}. Delete the file and retry."
        )
    task_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = task_path.with_suffix(".task.tmp")
    print("Downloading MediaPipe face_landmarker.task (~3.7 MB)...", flush=True)
    with urllib.request.urlopen(TASK_URL, timeout=90) as resp:
        blob = resp.read()
    digest = hashlib.sha256(blob).hexdigest()
    if digest != TASK_SHA256:
        raise ValueError(f"Downloaded face_landmarker.task hash mismatch: {digest}")
    tmp_path.write_bytes(blob)
    tmp_path.replace(task_path)
    return task_path


def create_landmarker(task_path: Path = TASK_PATH):
    """Lazily import MediaPipe and load FaceLandmarker via buffer (Windows Unicode-path safe)."""
    import mediapipe as mp

    path = ensure_landmarker_model(task_path)
    vision = mp.tasks.vision
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=path.read_bytes()),
        output_facial_transformation_matrixes=True,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
    )
    return mp, vision.FaceLandmarker.create_from_options(options)


def rotation_matrix_to_canonical_ypr(rot: np.ndarray) -> tuple[float, float, float]:
    """Convert MediaPipe 3x3 facial transformation matrix to canonical (yaw, pitch, roll) degrees.

    Convention (negative_left_face_exposed):
      - yaw_deg < 0 => head turned toward user's right, exposing user's LEFT cheek ("왼얼").
      - yaw_deg > 0 => head turned toward user's left, exposing user's RIGHT cheek ("오얼").
    """
    r = np.asarray(rot, dtype=np.float64)[:3, :3]
    sy = math.sqrt(float(r[0, 0] ** 2 + r[1, 0] ** 2))
    if sy > 1e-6:
        pitch = math.atan2(float(-r[2, 1]), float(r[2, 2]))
        yaw = math.atan2(float(r[2, 0]), sy)
        roll = math.atan2(float(-r[1, 0]), float(r[0, 0]))
    else:
        pitch = math.atan2(float(r[1, 2]), float(r[1, 1]))
        yaw = math.atan2(float(r[2, 0]), sy)
        roll = 0.0
    # MediaPipe +yaw exposes left cheek -> negate for canonical negative=left.
    return (-math.degrees(yaw), math.degrees(pitch), math.degrees(roll))


def check_yaw_sign_anatomical(yaw_deg: float, landmarks_px: np.ndarray) -> bool:
    """Verify canonical yaw sign matches nose displacement relative to eye midpoint (unmirrored)."""
    if abs(yaw_deg) < 10.0:
        return True
    eye_r_x = float(landmarks_px[[33, 133], 0].mean())
    eye_l_x = float(landmarks_px[[263, 362], 0].mean())
    eye_mid_x = 0.5 * (eye_r_x + eye_l_x)
    nose_x = float(landmarks_px[1, 0])
    dx = nose_x - eye_mid_x
    if abs(dx) < 1e-3:
        return True
    return bool((yaw_deg < 0.0) == (dx < 0.0))


def _sample_patch_mean(gray: np.ndarray, pts_xy: np.ndarray, half: int) -> float:
    h, w = gray.shape[:2]
    cx = int(round(float(pts_xy[:, 0].mean())))
    cy = int(round(float(pts_xy[:, 1].mean())))
    x0 = max(0, cx - half)
    x1 = min(w, cx + half + 1)
    y0 = max(0, cy - half)
    y1 = min(h, cy + half + 1)
    if x1 <= x0 or y1 <= y0:
        xs = np.clip(np.round(pts_xy[:, 0]).astype(int), 0, w - 1)
        ys = np.clip(np.round(pts_xy[:, 1]).astype(int), 0, h - 1)
        return float(gray[ys, xs].mean())
    return float(gray[y0:y1, x0:x1].mean())


def compute_cheek_lighting(rgb: np.ndarray, landmarks_px: np.ndarray) -> dict[str, float | bool]:
    """Compute non-blocking left/right cheek luminance imbalance (delta_l_cheek).

    Positive delta_l_cheek => user's left cheek (viewer right in unmirrored frame) is brighter.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape[:2]
    lo = np.clip(np.floor(landmarks_px[:, :2].min(axis=0)).astype(int), [0, 0], [w - 1, h - 1])
    hi = np.clip(np.ceil(landmarks_px[:, :2].max(axis=0)).astype(int), [1, 1], [w, h])
    face_w = max(1, int(hi[0] - lo[0]))
    half = max(6, int(0.06 * face_w))

    l_right = _sample_patch_mean(gray, landmarks_px[list(RIGHT_CHEEK_IDX), :2], half)
    l_left = _sample_patch_mean(gray, landmarks_px[list(LEFT_CHEEK_IDX), :2], half)
    mean_luma = float(gray[lo[1] : hi[1], lo[0] : hi[0]].mean())
    denom = max(1.0, 0.5 * (l_left + l_right))
    delta_l_cheek = (l_left - l_right) / denom
    return {
        "l_left_cheek": round(l_left, 2),
        "l_right_cheek": round(l_right, 2),
        "mean_luma": round(mean_luma, 2),
        "delta_l_cheek": round(float(delta_l_cheek), 4),
        "lighting_warning": bool(abs(delta_l_cheek) > LIGHTING_WARN_THRESHOLD),
    }


def compute_ear_min(landmarks_px: np.ndarray) -> float:
    """Minimum eye aspect ratio across both eyes for blink filtering."""
    p = landmarks_px[:, :2]
    r_v = float(np.linalg.norm(p[159] - p[145]))
    r_h = max(1.0, float(np.linalg.norm(p[33] - p[133])))
    l_v = float(np.linalg.norm(p[386] - p[374]))
    l_h = max(1.0, float(np.linalg.norm(p[362] - p[263])))
    return min(r_v / r_h, l_v / l_h)


def compute_sharpness(rgb: np.ndarray, bbox_px: tuple[int, int, int, int]) -> float:
    """Laplacian variance on 128x128 grayscale face ROI."""
    x0, y0, x1, y1 = bbox_px
    roi = rgb[y0:y1, x0:x1]
    if roi.size == 0:
        return 0.0
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    tile = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(tile, cv2.CV_32F).var())


def assign_bucket(yaw_deg: float) -> int | None:
    best = min(BUCKETS, key=lambda b: abs(yaw_deg - b))
    if abs(yaw_deg - best) <= BUCKET_TOLERANCE_DEG:
        return best
    return None


def sanitize_slug(raw: str, fallback: str = "user") -> str:
    """ASCII-safe slug for filenames and HTTP Content-Disposition headers."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (raw or "").strip()).strip("_-")
    if cleaned:
        return cleaned[:32]
    if raw and raw.strip():
        short_hash = hashlib.sha256(raw.strip().encode("utf-8")).hexdigest()[:6]
        return f"{fallback}_{short_hash}"
    return fallback


def encode_thumbnail_data_url(
    rgb: np.ndarray, bbox_px: tuple[int, int, int, int], width: int = 240, quality: int = 82
) -> str:
    """Face-centered JPEG thumbnail data URL for the browser labeling step."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = bbox_px
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    side = max(int(round(1.55 * max(x1 - x0, y1 - y0))), 64)
    side = min(side, max(w, h))
    sx0 = int(round(cx - side / 2))
    sy0 = int(round(cy - side / 2))
    sx0 = max(0, min(sx0, max(0, w - side)))
    sy0 = max(0, min(sy0, max(0, h - side)))
    sx1 = min(w, sx0 + side)
    sy1 = min(h, sy0 + side)
    crop = rgb[sy0:sy1, sx0:sx1]
    if crop.size == 0:
        crop = rgb
    ch, cw = crop.shape[:2]
    out_h = max(1, int(round(width * ch / max(1, cw))))
    interp = cv2.INTER_AREA if cw > width else cv2.INTER_LINEAR
    thumb = cv2.resize(crop, (width, out_h), interpolation=interp)
    ok, buf = cv2.imencode(
        ".jpg",
        cv2.cvtColor(thumb, cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)],
    )
    if not ok:
        raise RuntimeError("Failed to encode thumbnail JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def render_contact_sheet(
    records: dict[int, "BucketFrame"],
    best_yaw: int | None = None,
    worst_yaw: int | None = None,
    cell_w: int = 220,
    cell_h: int = 220,
) -> np.ndarray:
    """Render an ASCII-labeled BGR contact sheet summarizing all captured angles."""
    ordered = sorted(records.keys())
    if not ordered:
        return np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
    cols = min(5, max(1, len(ordered)))
    rows = math.ceil(len(ordered) / cols)
    pad = 8
    header_h = 34
    canvas = np.full(
        (header_h + rows * (cell_h + pad) + pad, cols * (cell_w + pad) + pad, 3),
        24,
        dtype=np.uint8,
    )
    cv2.putText(
        canvas,
        f"E5 Capture Contact Sheet ({len(ordered)} angles, neg=left_cheek, pos=right_cheek)",
        (pad + 4, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (225, 228, 235),
        1,
        cv2.LINE_AA,
    )
    for idx, b in enumerate(ordered):
        rec = records[b]
        r_i, c_i = divmod(idx, cols)
        ox = pad + c_i * (cell_w + pad)
        oy = header_h + pad + r_i * (cell_h + pad)

        h, w = rec.rgb.shape[:2]
        x0, y0, x1, y1 = rec.face_bbox_px
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        side = max(int(round(1.55 * max(x1 - x0, y1 - y0))), 64)
        sx0 = max(0, min(int(round(cx - side / 2)), max(0, w - side)))
        sy0 = max(0, min(int(round(cy - side / 2)), max(0, h - side)))
        sx1 = min(w, sx0 + side)
        sy1 = min(h, sy0 + side)
        crop = rec.rgb[sy0:sy1, sx0:sx1]
        if crop.size == 0:
            crop = rec.rgb
        tile = cv2.resize(
            cv2.cvtColor(crop, cv2.COLOR_RGB2BGR),
            (cell_w, cell_h),
            interpolation=cv2.INTER_AREA,
        )
        # Bottom translucent label bar
        overlay = tile.copy()
        cv2.rectangle(overlay, (0, cell_h - 32), (cell_w, cell_h), (12, 14, 18), -1)
        cv2.addWeighted(overlay, 0.72, tile, 0.28, 0, tile)
        cv2.putText(
            tile,
            f"{b:+d} deg  dL:{rec.delta_l_cheek:+.2f}",
            (8, cell_h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (240, 244, 248),
            1,
            cv2.LINE_AA,
        )
        if rec.lighting_warning:
            cv2.putText(
                tile,
                "LIGHT!",
                (cell_w - 60, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 195, 255),
                2,
                cv2.LINE_AA,
            )
        border_color = (60, 66, 78)
        thickness = 1
        if best_yaw is not None and b == best_yaw:
            border_color = (85, 210, 110)
            thickness = 4
            cv2.rectangle(tile, (4, 4), (62, 26), (40, 150, 70), -1)
            cv2.putText(
                tile, "BEST", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA
            )
        elif worst_yaw is not None and b == worst_yaw:
            border_color = (80, 90, 235)
            thickness = 4
            cv2.rectangle(tile, (4, 4), (72, 26), (45, 55, 195), -1)
            cv2.putText(
                tile, "WORST", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA
            )
        cv2.rectangle(tile, (0, 0), (cell_w - 1, cell_h - 1), border_color, thickness)
        canvas[oy : oy + cell_h, ox : ox + cell_w] = tile
    return canvas


@dataclasses.dataclass
class BucketFrame:
    bucket: int
    rgb: np.ndarray
    landmarks_norm: np.ndarray
    landmarks_px: np.ndarray
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    sharpness: float
    ear_min: float
    delta_l_cheek: float
    l_left_cheek: float
    l_right_cheek: float
    mean_luma: float
    lighting_warning: bool
    yaw_sign_ok: bool
    face_bbox_px: tuple[int, int, int, int]
    quality_score: float
    first_captured_sec: float
    updated_sec: float


def _get_mediapipe_version() -> str:
    try:
        import mediapipe as mp

        return str(getattr(mp, "__version__", "unknown"))
    except Exception:
        return "not_imported"


class CaptureSession:
    """Thread-caller-managed capture & export state for a single free-sweep session."""

    def __init__(
        self,
        alias: str = "",
        session_tag: str = "front_1",
        prior_belief: str = "unknown",
        camera_label: str = "",
        start_monotonic: float | None = None,
    ) -> None:
        self.session_id = secrets.token_hex(8)
        self.alias = (alias or "").strip()[:64]
        self.session_tag = session_tag if session_tag in VALID_SESSION_TAGS else "custom"
        self.prior_belief = prior_belief if prior_belief in VALID_PRIOR_BELIEFS else "unknown"
        self.camera_label = (camera_label or "").strip()[:120]
        self.start_monotonic = time.monotonic() if start_monotonic is None else start_monotonic
        self.last_active_monotonic = self.start_monotonic
        self.frames: dict[int, BucketFrame] = {}
        self.prev_yaw: float | None = None
        self.prev_yaw_time: float | None = None
        self.frame_size: tuple[int, int] | None = None
        self.time_to_7_sec: float | None = None
        self.time_to_9_sec: float | None = None
        self.time_to_15_sec: float | None = None
        self.yaw_sign_mismatch_count = 0

    def _symmetric_pairs(self) -> list[int]:
        return sorted(b for b in self.frames if b > 0 and (-b) in self.frames)

    def can_finish(self) -> bool:
        return (0 in self.frames) and (len(self._symmetric_pairs()) >= 2)

    def status_payload(
        self,
        *,
        hint: str,
        now_monotonic: float | None = None,
        yaw_deg: float | None = None,
        pitch_deg: float | None = None,
        roll_deg: float | None = None,
        delta_l_cheek: float | None = None,
        lighting_warning: bool = False,
        accepted: bool = False,
        accepted_bucket: int | None = None,
    ) -> dict[str, Any]:
        now = time.monotonic() if now_monotonic is None else now_monotonic
        captured = sorted(self.frames.keys())
        captured_set = set(captured)
        return {
            "session_id": self.session_id,
            "elapsed_sec": round(max(0.0, now - self.start_monotonic), 2),
            "hint": hint,
            "yaw_deg": None if yaw_deg is None else round(yaw_deg, 1),
            "pitch_deg": None if pitch_deg is None else round(pitch_deg, 1),
            "roll_deg": None if roll_deg is None else round(roll_deg, 1),
            "delta_l_cheek": None if delta_l_cheek is None else round(delta_l_cheek, 3),
            "lighting_warning": bool(lighting_warning),
            "captured_buckets": captured,
            "captured_count": len(captured),
            "total_buckets": len(BUCKETS),
            "symmetric_pairs": self._symmetric_pairs(),
            "done_7": SUBSET_7.issubset(captured_set),
            "done_9": SUBSET_9.issubset(captured_set),
            "done_15": SUBSET_15.issubset(captured_set),
            "can_finish": self.can_finish(),
            "accepted": accepted,
            "accepted_bucket": accepted_bucket,
            "yaw_sign_mismatch_count": self.yaw_sign_mismatch_count,
        }

    def ingest_frame(
        self,
        rgb: np.ndarray,
        landmarks_norm: np.ndarray,
        landmarks_px: np.ndarray,
        rot_matrix: np.ndarray,
        *,
        now_monotonic: float | None = None,
    ) -> dict[str, Any]:
        now = time.monotonic() if now_monotonic is None else now_monotonic
        self.last_active_monotonic = now
        h, w = rgb.shape[:2]
        self.frame_size = (w, h)

        yaw_deg, pitch_deg, roll_deg = rotation_matrix_to_canonical_ypr(rot_matrix)
        lighting = compute_cheek_lighting(rgb, landmarks_px)
        delta_l = float(lighting["delta_l_cheek"])
        light_warn = bool(lighting["lighting_warning"])
        yaw_sign_ok = check_yaw_sign_anatomical(yaw_deg, landmarks_px)
        if not yaw_sign_ok:
            self.yaw_sign_mismatch_count += 1
            return self.status_payload(
                hint="좌우 반전(미러) 입력이 감지됐어요. 카메라 설정을 확인하세요.",
                now_monotonic=now,
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                roll_deg=roll_deg,
                delta_l_cheek=delta_l,
                lighting_warning=light_warn,
            )

        lo = np.floor(landmarks_px[:, :2].min(axis=0)).astype(int)
        hi = np.ceil(landmarks_px[:, :2].max(axis=0)).astype(int)
        if lo[0] < 2 or lo[1] < 2 or hi[0] > w - 3 or hi[1] > h - 3:
            return self.status_payload(
                hint="얼굴 전체가 화면 안에 들어오게 맞춰 주세요",
                now_monotonic=now,
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                roll_deg=roll_deg,
                delta_l_cheek=delta_l,
                lighting_warning=light_warn,
            )

        face_h = int(hi[1] - lo[1])
        if face_h < max(80, int(0.22 * h)):
            return self.status_payload(
                hint="카메라에 조금 더 가까이 와 주세요",
                now_monotonic=now,
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                roll_deg=roll_deg,
                delta_l_cheek=delta_l,
                lighting_warning=light_warn,
            )

        if abs(pitch_deg) > 18.0 or abs(roll_deg) > 14.0:
            return self.status_payload(
                hint="고개를 세우고 카메라를 눈높이에 맞춰 주세요",
                now_monotonic=now,
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                roll_deg=roll_deg,
                delta_l_cheek=delta_l,
                lighting_warning=light_warn,
            )

        ear_min = compute_ear_min(landmarks_px)
        if ear_min < 0.13:
            return self.status_payload(
                hint="눈을 자연스럽게 떠 주세요",
                now_monotonic=now,
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                roll_deg=roll_deg,
                delta_l_cheek=delta_l,
                lighting_warning=light_warn,
            )

        # Angular speed filter (only when previous sample is recent)
        if self.prev_yaw is not None and self.prev_yaw_time is not None:
            dt_sec = now - self.prev_yaw_time
            if 0.0 < dt_sec <= 0.5:
                speed = abs(yaw_deg - self.prev_yaw) / max(dt_sec, 0.02)
                if speed > 45.0:
                    self.prev_yaw = yaw_deg
                    self.prev_yaw_time = now
                    return self.status_payload(
                        hint="천천히 고개를 돌려 주세요",
                        now_monotonic=now,
                        yaw_deg=yaw_deg,
                        pitch_deg=pitch_deg,
                        roll_deg=roll_deg,
                        delta_l_cheek=delta_l,
                        lighting_warning=light_warn,
                    )
        self.prev_yaw = yaw_deg
        self.prev_yaw_time = now

        bbox = (
            max(0, int(lo[0])),
            max(0, int(lo[1])),
            min(w, int(hi[0])),
            min(h, int(hi[1])),
        )
        sharpness = compute_sharpness(rgb, bbox)
        if sharpness < 12.0:
            return self.status_payload(
                hint="잠시 멈춰서 초점을 맞춰 주세요",
                now_monotonic=now,
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                roll_deg=roll_deg,
                delta_l_cheek=delta_l,
                lighting_warning=light_warn,
            )

        bucket = assign_bucket(yaw_deg)
        if bucket is None:
            hint = "조금 더 중앙(-35°~+35°) 범위로 돌려 주세요" if abs(yaw_deg) > 37.0 else "천천히 좌우로 돌려 주세요"
            return self.status_payload(
                hint=hint,
                now_monotonic=now,
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                roll_deg=roll_deg,
                delta_l_cheek=delta_l,
                lighting_warning=light_warn,
            )

        elapsed = max(0.0, now - self.start_monotonic)
        score = min(sharpness, 400.0) - 10.0 * abs(yaw_deg - bucket)
        existing = self.frames.get(bucket)
        if existing is not None and score <= existing.quality_score + 5.0:
            return self.status_payload(
                hint=f"{bucket:+d}° 확보됨 — 다음 각도로 천천히 돌려 주세요",
                now_monotonic=now,
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                roll_deg=roll_deg,
                delta_l_cheek=delta_l,
                lighting_warning=light_warn,
            )

        first_sec = elapsed if existing is None else existing.first_captured_sec
        self.frames[bucket] = BucketFrame(
            bucket=bucket,
            rgb=rgb.copy(),
            landmarks_norm=np.asarray(landmarks_norm, dtype=np.float32).copy(),
            landmarks_px=np.asarray(landmarks_px, dtype=np.float32).copy(),
            yaw_deg=float(yaw_deg),
            pitch_deg=float(pitch_deg),
            roll_deg=float(roll_deg),
            sharpness=float(sharpness),
            ear_min=float(ear_min),
            delta_l_cheek=delta_l,
            l_left_cheek=float(lighting["l_left_cheek"]),
            l_right_cheek=float(lighting["l_right_cheek"]),
            mean_luma=float(lighting["mean_luma"]),
            lighting_warning=light_warn,
            yaw_sign_ok=True,
            face_bbox_px=bbox,
            quality_score=float(score),
            first_captured_sec=round(first_sec, 2),
            updated_sec=round(elapsed, 2),
        )

        captured_set = set(self.frames.keys())
        if self.time_to_7_sec is None and SUBSET_7.issubset(captured_set):
            self.time_to_7_sec = round(elapsed, 2)
        if self.time_to_9_sec is None and SUBSET_9.issubset(captured_set):
            self.time_to_9_sec = round(elapsed, 2)
        if self.time_to_15_sec is None and SUBSET_15.issubset(captured_set):
            self.time_to_15_sec = round(elapsed, 2)

        if len(captured_set) == len(BUCKETS):
            hint = "15개 모든 구간 촬영 완료! 아래 [촬영 완료 → 라벨링으로] 버튼을 눌러 주세요."
        elif existing is None:
            hint = f"{bucket:+d}° 캡처 완료! ({len(captured_set)}/{len(BUCKETS)})"
        else:
            hint = f"{bucket:+d}° 더 선명한 프레임으로 갱신됨"

        return self.status_payload(
            hint=hint,
            now_monotonic=now,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            delta_l_cheek=delta_l,
            lighting_warning=light_warn,
            accepted=True,
            accepted_bucket=bucket,
        )

    def review_data(self) -> dict[str, Any]:
        """Return base64 thumbnails and available symmetric pairs for Step 2 self-labeling."""
        if not self.frames:
            raise ValueError("촬영된 프레임이 없습니다.")
        buckets = sorted(self.frames.keys())
        thumbnails: dict[str, str] = {}
        frames_meta: dict[str, dict[str, Any]] = {}
        for b in buckets:
            rec = self.frames[b]
            thumbnails[str(b)] = encode_thumbnail_data_url(rec.rgb, rec.face_bbox_px)
            frames_meta[str(b)] = {
                "bucket": b,
                "yaw_deg": round(rec.yaw_deg, 1),
                "delta_l_cheek": round(rec.delta_l_cheek, 3),
                "lighting_warning": rec.lighting_warning,
                "sharpness": round(rec.sharpness, 1),
            }
        pairs = [p for p in PREFERRED_PAIR_ANGLES if (-p) in self.frames and p in self.frames]
        return {
            "session_id": self.session_id,
            "alias": self.alias,
            "session_tag": self.session_tag,
            "prior_belief": self.prior_belief,
            "buckets": buckets,
            "thumbnails": thumbnails,
            "frames_meta": frames_meta,
            "pairs": pairs,
            "can_finish": self.can_finish(),
        }

    def export_bundle(self, output_root: Path, labels_in: dict[str, Any]) -> dict[str, Any]:
        """Write raw/, contact_sheet.jpg, labels.json, meta.json, landmarks.npz and pack one .zip."""
        if not self.frames:
            raise ValueError("저장할 촬영 프레임이 없습니다.")

        alias_raw = str(labels_in.get("alias", self.alias) or self.alias).strip()[:64]
        session_tag = str(labels_in.get("session_tag", self.session_tag) or self.session_tag).strip()
        if session_tag not in VALID_SESSION_TAGS:
            session_tag = "custom"
        prior_belief = str(labels_in.get("prior_belief", self.prior_belief) or self.prior_belief).strip()
        if prior_belief not in VALID_PRIOR_BELIEFS:
            prior_belief = "unknown"

        better_side = str(labels_in.get("label_better_side", "")).strip()
        if better_side not in VALID_BETTER_SIDES:
            raise ValueError("왼얼 / 오얼 / 비슷함(대칭) 중 하나를 선택해 주세요.")

        def _parse_bucket(val: Any, name: str) -> int | None:
            if val is None or val == "":
                return None
            try:
                b = int(val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} 각도 값이 올바르지 않습니다.") from exc
            if b not in self.frames:
                raise ValueError(f"선택한 {name} 각도({b:+d}°)가 촬영된 구간에 없습니다.")
            return b

        best_yaw = _parse_bucket(labels_in.get("label_best_yaw"), "베스트")
        worst_yaw = _parse_bucket(labels_in.get("label_worst_yaw"), "워스트")
        if best_yaw is not None and worst_yaw is not None and best_yaw == worst_yaw:
            raise ValueError("베스트 각도와 워스트 각도는 서로 다르게 선택해 주세요.")

        try:
            confidence = int(labels_in.get("label_confidence_1to5", 3))
        except (TypeError, ValueError) as exc:
            raise ValueError("확신도는 1~5 사이의 정수여야 합니다.") from exc
        if not 1 <= confidence <= 5:
            raise ValueError("확신도는 1~5 사이여야 합니다.")
        note = str(labels_in.get("note", "") or "").strip()[:300]

        now_utc = dt.datetime.now(dt.timezone.utc)
        ts_folder = now_utc.strftime("%Y%m%d_%H%M%S")
        safe_alias = sanitize_slug(alias_raw, fallback="user")
        safe_tag = sanitize_slug(session_tag, fallback="session")
        session_name = f"{safe_alias}_{safe_tag}_{ts_folder}"

        output_root = Path(output_root).resolve()
        output_root.mkdir(parents=True, exist_ok=True)
        session_dir = output_root / session_name
        suffix = 1
        while session_dir.exists() or (output_root / f"{session_name}.zip").exists():
            session_name = f"{safe_alias}_{safe_tag}_{ts_folder}_{suffix}"
            session_dir = output_root / session_name
            suffix += 1
        raw_dir = session_dir / "raw"
        raw_dir.mkdir(parents=True, exist_ok=False)

        ordered = sorted(self.frames.keys())
        frame_meta_dict: dict[str, dict[str, Any]] = {}
        abs_deltas: list[float] = []
        warn_count = 0

        lm_norm_list: list[np.ndarray] = []
        lm_px_list: list[np.ndarray] = []
        ypr_list: list[list[float]] = []
        dl_list: list[float] = []

        for b in ordered:
            rec = self.frames[b]
            rel_file = f"raw/yaw_{b:+03d}.jpg"
            ok = cv2.imwrite(
                str(session_dir / rel_file),
                cv2.cvtColor(rec.rgb, cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), 90],
            )
            if not ok:
                raise RuntimeError(f"Failed to write {rel_file}")
            abs_deltas.append(abs(rec.delta_l_cheek))
            if rec.lighting_warning:
                warn_count += 1
            frame_meta_dict[str(b)] = {
                "file": rel_file,
                "yaw_deg": round(rec.yaw_deg, 3),
                "pitch_deg": round(rec.pitch_deg, 3),
                "roll_deg": round(rec.roll_deg, 3),
                "sharpness": round(rec.sharpness, 2),
                "ear_min": round(rec.ear_min, 4),
                "delta_l_cheek": round(rec.delta_l_cheek, 4),
                "l_left_cheek": round(rec.l_left_cheek, 2),
                "l_right_cheek": round(rec.l_right_cheek, 2),
                "mean_luma": round(rec.mean_luma, 2),
                "lighting_warning": rec.lighting_warning,
                "yaw_sign_ok": rec.yaw_sign_ok,
                "first_captured_sec": rec.first_captured_sec,
                "updated_sec": rec.updated_sec,
                "face_bbox_px": list(rec.face_bbox_px),
            }
            lm_norm_list.append(rec.landmarks_norm.astype(np.float32))
            lm_px_list.append(rec.landmarks_px[:, :2].astype(np.float32))
            ypr_list.append([rec.yaw_deg, rec.pitch_deg, rec.roll_deg])
            dl_list.append(rec.delta_l_cheek)

        sheet = render_contact_sheet(self.frames, best_yaw=best_yaw, worst_yaw=worst_yaw)
        cv2.imwrite(
            str(session_dir / "contact_sheet.jpg"),
            sheet,
            [int(cv2.IMWRITE_JPEG_QUALITY), 88],
        )

        np.savez_compressed(
            str(session_dir / "landmarks.npz"),
            buckets=np.array(ordered, dtype=np.int32),
            landmarks_norm=np.stack(lm_norm_list, axis=0).astype(np.float32),
            landmarks_px=np.stack(lm_px_list, axis=0).astype(np.float32),
            ypr_deg=np.array(ypr_list, dtype=np.float32),
            delta_l_cheek=np.array(dl_list, dtype=np.float32),
        )

        median_abs_dl = float(np.median(abs_deltas)) if abs_deltas else 0.0
        warn_ratio = float(warn_count) / max(1, len(ordered))
        elapsed_sec = round(max(0.0, self.last_active_monotonic - self.start_monotonic), 2)
        captured_at_utc = now_utc.isoformat().replace("+00:00", "Z")

        labels_doc = {
            "schema_version": "e5_label_v1",
            "session_id": self.session_id,
            "session_name": session_name,
            "alias": alias_raw,
            "session_tag": session_tag,
            "captured_at_utc": captured_at_utc,
            "yaw_sign_convention": YAW_SIGN_CONVENTION,
            "prior_belief": prior_belief,
            "label_better_side": better_side,
            "label_best_yaw": best_yaw,
            "label_worst_yaw": worst_yaw,
            "label_confidence_1to5": confidence,
            "note": note,
            "captured_buckets": ordered,
            "median_abs_delta_l_cheek": round(median_abs_dl, 4),
            "lighting_warning_ratio": round(warn_ratio, 4),
        }
        (session_dir / "labels.json").write_text(
            json.dumps(labels_doc, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        meta_doc = {
            "schema_version": "e5_capture_v1",
            "session_id": self.session_id,
            "session_name": session_name,
            "yaw_sign_convention": YAW_SIGN_CONVENTION,
            "alias": alias_raw,
            "session_tag": session_tag,
            "prior_belief": prior_belief,
            "camera_label": self.camera_label,
            "captured_at_utc": captured_at_utc,
            "elapsed_sec": elapsed_sec,
            "frame_size": list(self.frame_size) if self.frame_size else None,
            "frame_is_mirrored": False,
            "mediapipe_version": _get_mediapipe_version(),
            "os_platform": f"{platform.system().lower()}-{platform.machine().lower()}",
            "labels": labels_doc,
            "summary": {
                "captured_count": len(ordered),
                "captured_buckets": ordered,
                "symmetric_pairs": self._symmetric_pairs(),
                "median_abs_delta_l_cheek": round(median_abs_dl, 4),
                "lighting_warning_ratio": round(warn_ratio, 4),
                "time_to_7_buckets_sec": self.time_to_7_sec,
                "time_to_9_buckets_sec": self.time_to_9_sec,
                "time_to_15_buckets_sec": self.time_to_15_sec,
                "yaw_sign_mismatch_count": self.yaw_sign_mismatch_count,
            },
            "frames": frame_meta_dict,
        }
        (session_dir / "meta.json").write_text(
            json.dumps(meta_doc, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        zip_path = output_root / f"{session_name}.zip"
        with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(session_dir.rglob("*")):
                if item.is_file():
                    arcname = Path(session_name) / item.relative_to(session_dir)
                    zf.write(item, arcname=arcname.as_posix())

        size_bytes = zip_path.stat().st_size
        return {
            "session_name": session_name,
            "folder_path": str(session_dir),
            "zip_filename": zip_path.name,
            "zip_path": str(zip_path),
            "size_bytes": int(size_bytes),
            "captured_count": len(ordered),
        }


INDEX_HTML = r"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="app-token" content="__TOKEN__">
<title>KHUDA 10th E5 얼굴 촬영 &amp; 셀프 라벨링</title>
<style>
  :root {
    --bg: #0f1116; --card: #171b23; --card-2: #1f2530; --border: #2c3442;
    --text: #e8ecf2; --muted: #98a2b3; --accent: #3b82f6; --ok: #22c55e;
    --warn: #f59e0b; --danger: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Apple SD Gothic Neo", "Malgun Gothic", sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.45;
  }
  .wrap { max-width: 920px; margin: 0 auto; padding: 20px 16px 48px; }
  h1 { font-size: 20px; margin: 0 0 4px; }
  .sub { color: var(--muted); font-size: 13px; margin-bottom: 16px; }
  .card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 12px; padding: 16px; margin-bottom: 14px;
  }
  .hidden { display: none !important; }
  .row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  .field { display: flex; flex-direction: column; gap: 4px; flex: 1; min-width: 160px; }
  label { font-size: 12px; color: var(--muted); }
  input[type=text], select, textarea {
    background: var(--card-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; font-size: 14px;
  }
  textarea { width: 100%; resize: vertical; min-height: 54px; }
  button {
    cursor: pointer; border: 1px solid var(--border); background: var(--card-2);
    color: var(--text); border-radius: 8px; padding: 9px 14px; font-size: 14px; font-weight: 600;
  }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  button.ok { background: var(--ok); border-color: var(--ok); color: #052e16; }
  button.chip { padding: 6px 10px; font-size: 13px; }
  button.chip.active { background: var(--accent); border-color: var(--accent); color: #fff; }
  .video-box {
    position: relative; background: #000; border-radius: 10px; overflow: hidden;
    aspect-ratio: 4/3; max-height: 440px; margin: 12px auto 0;
  }
  video { width: 100%; height: 100%; object-fit: cover; display: block; }
  video.mirrored { transform: scaleX(-1); }
  .warn-banner {
    margin-top: 10px; padding: 8px 12px; border-radius: 8px;
    background: rgba(245, 158, 11, 0.14); border: 1px solid var(--warn);
    color: #fde68a; font-size: 13px; font-weight: 600;
  }
  .hint {
    margin-top: 10px; padding: 10px 12px; border-radius: 8px;
    background: var(--card-2); font-size: 14px; min-height: 42px;
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
  }
  .gauge {
    display: grid; grid-template-columns: repeat(15, 1fr); gap: 4px; margin-top: 12px;
  }
  .cell {
    background: var(--card-2); border: 1px solid var(--border); border-radius: 6px;
    padding: 7px 2px; text-align: center; font-size: 11px; color: var(--muted);
    transition: background .12s, border-color .12s;
  }
  .cell.done { background: rgba(34, 197, 94, 0.22); border-color: var(--ok); color: #dcfce7; font-weight: 700; }
  .cell.cur { outline: 2px solid var(--accent); }
  .badges { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; font-size: 12px; }
  .badge {
    padding: 3px 8px; border-radius: 999px; background: var(--card-2);
    border: 1px solid var(--border); color: var(--muted);
  }
  .badge.done { border-color: var(--ok); color: #86efac; }
  .meter-wrap { margin-top: 10px; }
  .meter {
    position: relative; height: 8px; background: var(--card-2);
    border-radius: 999px; border: 1px solid var(--border); overflow: hidden;
  }
  .meter-bar {
    position: absolute; top: 0; bottom: 0; width: 10px; margin-left: -5px;
    left: 50%; background: var(--ok); border-radius: 999px;
  }
  .meter-bar.warn { background: var(--warn); }
  .pair-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin: 10px 0; }
  .pair-card {
    background: var(--card-2); border: 1px solid var(--border); border-radius: 10px;
    padding: 8px; text-align: center;
  }
  .pair-card img { width: 100%; border-radius: 6px; display: block; }
  .thumb-grid {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(120px, 1fr));
    gap: 8px; margin-top: 10px;
  }
  .thumb {
    position: relative; background: var(--card-2); border: 2px solid var(--border);
    border-radius: 8px; padding: 4px; cursor: pointer; text-align: center; font-size: 12px;
  }
  .thumb img { width: 100%; border-radius: 5px; display: block; }
  .thumb.best { border-color: var(--ok); background: rgba(34, 197, 94, 0.14); }
  .thumb.worst { border-color: var(--danger); background: rgba(239, 68, 68, 0.14); }
  .tag-pill {
    position: absolute; top: 8px; left: 8px; padding: 2px 6px; border-radius: 4px;
    font-size: 10px; font-weight: 800; color: #fff;
  }
  .tag-pill.best { background: #16a34a; }
  .tag-pill.worst { background: #dc2626; }
  .result-box {
    border: 1px solid var(--ok); background: rgba(34, 197, 94, 0.1);
    border-radius: 10px; padding: 14px; margin-top: 14px;
  }
  code { background: #0b0d12; padding: 2px 5px; border-radius: 4px; font-size: 12px; word-break: break-all; }
  .note-small { font-size: 12px; color: var(--muted); }
</style>
</head>
<body>
<div class="wrap">
  <h1>KHUDA 10th · E5 얼굴 촬영 &amp; 셀프 라벨링</h1>
  <div class="sub">로컬 CPU 전용 · 사진은 외부 서버로 전송되지 않으며, 종료 시 카톡 공유용 <strong>.zip 1개</strong>로 묶여 저장됩니다.</div>

  <section id="step-capture" class="card">
    <div class="row">
      <div class="field">
        <label for="alias">이름 또는 별칭</label>
        <input id="alias" type="text" placeholder="예: minsu" maxlength="40">
      </div>
      <div class="field">
        <label for="prior-belief">촬영 전 본인 생각</label>
        <select id="prior-belief">
          <option value="unknown">모름</option>
          <option value="left_cheek">왼얼사 (왼쪽 뺨)</option>
          <option value="right_cheek">오얼사 (오른쪽 뺨)</option>
          <option value="symmetric">비슷함 / 대칭</option>
        </select>
      </div>
      <div class="field">
        <label for="camera-select">카메라</label>
        <select id="camera-select"></select>
      </div>
    </div>

    <div class="row" style="margin-top:10px; justify-content:space-between;">
      <div class="row" style="gap:6px;">
        <span class="note-small">세션 태그:</span>
        <button type="button" class="chip active" data-tag="front_1">front_1</button>
        <button type="button" class="chip" data-tag="front_2">front_2</button>
        <button type="button" class="chip" data-tag="side_L">side_L</button>
        <button type="button" class="chip" data-tag="side_R">side_R</button>
      </div>
      <label class="row" style="gap:6px; cursor:pointer; color:var(--text);">
        <input id="mirror-toggle" type="checkbox" checked> 미리보기 좌우 반전 (저장 원본은 미반전)
      </label>
    </div>

    <div class="video-box">
      <video id="video" class="mirrored" autoplay playsinline muted></video>
    </div>

    <div class="hint">
      <span id="hint-text">카메라를 준비한 뒤 [촬영 시작]을 눌러 천천히 좌우(-35°~+35°)로 돌려 주세요.</span>
      <span id="telemetry" class="note-small">yaw --° · 0.0s</span>
    </div>

    <div id="light-warn" class="warn-banner hidden">
      ⚠️ 좌우 조명 차이 큼 — 정면 조명 권장 (촬영은 계속 진행됩니다)
    </div>

    <div class="meter-wrap">
      <div class="row" style="justify-content:space-between;">
        <span class="note-small">조명 대칭도 (오른쪽 뺨 ← 균형 → 왼쪽 뺨)</span>
        <span id="dl-text" class="note-small">ΔL --</span>
      </div>
      <div class="meter"><div id="dl-bar" class="meter-bar"></div></div>
    </div>

    <div id="gauge" class="gauge"></div>
    <div class="badges">
      <span id="badge-7" class="badge">7구간</span>
      <span id="badge-9" class="badge">9구간</span>
      <span id="badge-15" class="badge">15구간</span>
      <span id="badge-count" class="badge">0 / 15</span>
      <span class="note-small">음수(-) = 본인 왼쪽 뺨(왼얼) 노출 · 양수(+) = 오른쪽 뺨(오얼) 노출</span>
    </div>

    <div class="row" style="margin-top:14px;">
      <button id="btn-start" type="button" class="primary">촬영 시작</button>
      <button id="btn-reset" type="button" disabled>다시 찍기</button>
      <button id="btn-to-label" type="button" class="ok" disabled>촬영 완료 → 라벨링으로</button>
    </div>
  </section>

  <section id="step-label" class="card hidden">
    <h2 style="font-size:17px; margin:0 0 6px;">2단계: 사진 확인 &amp; 셀프 라벨링</h2>
    <div class="note-small">저장될 원본(미반전)을 직접 보고 선택해 주세요.</div>

    <div style="margin-top:14px;">
      <div class="row" style="justify-content:space-between;">
        <strong>Q1. 어느 쪽 얼굴이 더 잘 나왔나요?</strong>
        <div id="pair-tabs" class="row" style="gap:6px;"></div>
      </div>
      <div class="pair-grid">
        <div class="pair-card">
          <img id="pair-left-img" alt="왼쪽 뺨 노출">
          <div id="pair-left-cap" class="note-small" style="margin-top:4px;">왼얼 (-)</div>
        </div>
        <div class="pair-card">
          <img id="pair-right-img" alt="오른쪽 뺨 노출">
          <div id="pair-right-cap" class="note-small" style="margin-top:4px;">오얼 (+)</div>
        </div>
      </div>
      <div class="row" style="gap:8px;">
        <button type="button" class="chip side-btn" data-side="left_cheek">왼얼 (왼쪽 뺨)</button>
        <button type="button" class="chip side-btn" data-side="right_cheek">오얼 (오른쪽 뺨)</button>
        <button type="button" class="chip side-btn" data-side="symmetric">비슷함 / 대칭</button>
      </div>
    </div>

    <div style="margin-top:18px;">
      <div class="row" style="justify-content:space-between;">
        <strong>Q2. 베스트 각도 / 워스트 각도 선택</strong>
        <div class="row" style="gap:6px;">
          <button id="mode-best" type="button" class="chip active">베스트 선택 (초록)</button>
          <button id="mode-worst" type="button" class="chip">워스트 선택 (빨강)</button>
        </div>
      </div>
      <div class="note-small" id="bw-summary" style="margin-top:4px;">베스트: 미선택 · 워스트: 미선택</div>
      <div id="thumb-grid" class="thumb-grid"></div>
    </div>

    <div class="row" style="margin-top:16px;">
      <div class="field" style="max-width:220px;">
        <label for="confidence">Q3. 확신도 (1~5)</label>
        <select id="confidence">
          <option value="1">1 - 매우 애매함</option>
          <option value="2">2 - 약간 애매함</option>
          <option value="3" selected>3 - 보통</option>
          <option value="4">4 - 꽤 확실함</option>
          <option value="5">5 - 매우 확실함</option>
        </select>
      </div>
      <div class="field">
        <label for="note">메모 (선택, 예: 창가 오른쪽 조명)</label>
        <input id="note" type="text" maxlength="300" placeholder="특이사항이 있으면 짧게 적어 주세요">
      </div>
    </div>

    <div id="label-error" class="warn-banner hidden"></div>

    <div class="row" style="margin-top:14px;">
      <button id="btn-back" type="button">← 다시 촬영</button>
      <button id="btn-export" type="button" class="ok">저장 및 ZIP 다운로드 (카톡 공유용)</button>
    </div>

    <div id="export-result" class="result-box hidden">
      <div style="font-weight:700; margin-bottom:6px;">ZIP 생성 완료! 카톡 팀방에 아래 파일을 그대로 전송해 주세요.</div>
      <div id="export-summary" class="note-small" style="color:var(--text);"></div>
      <div class="row" style="margin-top:10px;">
        <a id="download-link" href="#" style="color:#86efac; font-weight:700; text-decoration:underline;">ZIP 다시 다운로드</a>
        <button id="btn-next-session" type="button" class="primary">다음 세션 찍기</button>
      </div>
    </div>
  </section>
</div>
<script src="/app.js"></script>
</body>
</html>
"""

APP_JS = r"""(() => {
  const tokenMeta = document.querySelector('meta[name="app-token"]');
  const TOKEN = tokenMeta ? tokenMeta.content : "";
  const BUCKETS = [-35, -30, -25, -20, -15, -10, -5, 0, 5, 10, 15, 20, 25, 30, 35];
  const VIRTUAL_WORDS = ["iphone", "obs", "snap", "virtual", "desk view", "continuity"];
  const NEXT_TAG_MAP = { front_1: "front_2", front_2: "side_L", side_L: "side_R", side_R: "front_1" };

  const $ = (id) => document.getElementById(id);
  const el = {
    stepCapture: $("step-capture"),
    stepLabel: $("step-label"),
    alias: $("alias"),
    prior: $("prior-belief"),
    cameraSelect: $("camera-select"),
    mirrorToggle: $("mirror-toggle"),
    video: $("video"),
    hintText: $("hint-text"),
    telemetry: $("telemetry"),
    lightWarn: $("light-warn"),
    dlText: $("dl-text"),
    dlBar: $("dl-bar"),
    gauge: $("gauge"),
    badge7: $("badge-7"),
    badge9: $("badge-9"),
    badge15: $("badge-15"),
    badgeCount: $("badge-count"),
    btnStart: $("btn-start"),
    btnReset: $("btn-reset"),
    btnToLabel: $("btn-to-label"),
    pairTabs: $("pair-tabs"),
    pairLeftImg: $("pair-left-img"),
    pairRightImg: $("pair-right-img"),
    pairLeftCap: $("pair-left-cap"),
    pairRightCap: $("pair-right-cap"),
    modeBest: $("mode-best"),
    modeWorst: $("mode-worst"),
    bwSummary: $("bw-summary"),
    thumbGrid: $("thumb-grid"),
    confidence: $("confidence"),
    note: $("note"),
    labelError: $("label-error"),
    btnBack: $("btn-back"),
    btnExport: $("btn-export"),
    exportResult: $("export-result"),
    exportSummary: $("export-summary"),
    downloadLink: $("download-link"),
    btnNextSession: $("btn-next-session"),
  };

  let sessionTag = "front_1";
  let stream = null;
  let running = false;
  let inflight = false;
  let review = null;
  let betterSide = "";
  let bestYaw = null;
  let worstYaw = null;
  let pickMode = "best";
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");

  // Build 15-bucket gauge
  const cells = {};
  for (const b of BUCKETS) {
    const div = document.createElement("div");
    div.className = "cell";
    div.textContent = b > 0 ? `+${b}°` : `${b}°`;
    el.gauge.appendChild(div);
    cells[b] = div;
  }

  async function apiPost(path, body, isJson = true) {
    const headers = { "X-App": TOKEN };
    let payload = body;
    if (isJson) {
      headers["Content-Type"] = "application/json";
      payload = JSON.stringify(body || {});
    }
    const res = await fetch(path, { method: "POST", headers, body: payload });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `요청 실패 (${res.status})`);
    return data;
  }

  function isVirtualLabel(label) {
    const low = (label || "").toLowerCase();
    return VIRTUAL_WORDS.some((w) => low.includes(w));
  }

  async function listCameras() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const cams = devices.filter((d) => d.kind === "videoinput");
      el.cameraSelect.innerHTML = "";
      let selectedIdx = 0;
      cams.forEach((cam, idx) => {
        const opt = document.createElement("option");
        opt.value = cam.deviceId;
        opt.textContent = cam.label || `카메라 ${idx + 1}`;
        el.cameraSelect.appendChild(opt);
      });
      const nonVirtual = cams.findIndex((c) => !isVirtualLabel(c.label));
      if (nonVirtual >= 0) selectedIdx = nonVirtual;
      if (cams.length > 0) el.cameraSelect.selectedIndex = selectedIdx;
    } catch (e) {
      console.warn("enumerateDevices failed", e);
    }
  }

  async function openCamera() {
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }
    const devId = el.cameraSelect.value;
    const videoConstraint = {
      width: { ideal: 640 },
      height: { ideal: 480 },
      facingMode: "user",
    };
    if (devId) {
      delete videoConstraint.facingMode;
      videoConstraint.deviceId = { exact: devId };
    }
    stream = await navigator.mediaDevices.getUserMedia({ video: videoConstraint, audio: false });
    el.video.srcObject = stream;
    await el.video.play();
    if (!el.cameraSelect.options.length || !el.cameraSelect.options[0].textContent.includes("(")) {
      await listCameras();
    }
  }

  function updateGauge(status) {
    const doneSet = new Set(status.captured_buckets || []);
    let nearest = null;
    if (typeof status.yaw_deg === "number") {
      nearest = BUCKETS.reduce((best, b) =>
        Math.abs(b - status.yaw_deg) < Math.abs(best - status.yaw_deg) ? b : best
      );
    }
    for (const b of BUCKETS) {
      cells[b].classList.toggle("done", doneSet.has(b));
      cells[b].classList.toggle("cur", nearest === b);
    }
    el.badge7.classList.toggle("done", !!status.done_7);
    el.badge9.classList.toggle("done", !!status.done_9);
    el.badge15.classList.toggle("done", !!status.done_15);
    el.badgeCount.textContent = `${status.captured_count || 0} / ${status.total_buckets || 15}`;
    el.btnToLabel.disabled = !status.can_finish;

    const yawTxt = typeof status.yaw_deg === "number" ? `${status.yaw_deg.toFixed(1)}°` : "--°";
    const tTxt = typeof status.elapsed_sec === "number" ? `${status.elapsed_sec.toFixed(1)}s` : "0.0s";
    el.telemetry.textContent = `yaw ${yawTxt} · ${tTxt}`;
    el.hintText.textContent = status.hint || "";

    if (typeof status.delta_l_cheek === "number") {
      el.dlText.textContent = `ΔL ${status.delta_l_cheek >= 0 ? "+" : ""}${status.delta_l_cheek.toFixed(2)}`;
      const clamped = Math.max(-0.5, Math.min(0.5, status.delta_l_cheek));
      el.dlBar.style.left = `${50 + clamped * 96}%`;
      el.dlBar.classList.toggle("warn", !!status.lighting_warning);
    }
    el.lightWarn.classList.toggle("hidden", !status.lighting_warning);
  }

  function resetGaugeUI() {
    for (const b of BUCKETS) {
      cells[b].classList.remove("done", "cur");
    }
    el.badge7.classList.remove("done");
    el.badge9.classList.remove("done");
    el.badge15.classList.remove("done");
    el.badgeCount.textContent = "0 / 15";
    el.btnToLabel.disabled = true;
    el.lightWarn.classList.add("hidden");
    el.dlText.textContent = "ΔL --";
    el.dlBar.style.left = "50%";
    el.dlBar.classList.remove("warn");
  }

  function captureLoop() {
    if (!running) return;
    if (!inflight && el.video.readyState >= 2 && el.video.videoWidth > 0) {
      inflight = true;
      const vw = el.video.videoWidth;
      const vh = el.video.videoHeight;
      const scale = Math.min(1, 640 / Math.max(vw, vh));
      canvas.width = Math.round(vw * scale);
      canvas.height = Math.round(vh * scale);
      // Always capture raw unmirrored frame regardless of CSS mirror toggle.
      ctx.drawImage(el.video, 0, 0, canvas.width, canvas.height);
      canvas.toBlob(async (blob) => {
        try {
          if (!blob || !running) return;
          const status = await apiPost("/frame", blob, false);
          if (running) updateGauge(status);
        } catch (err) {
          el.hintText.textContent = `오류: ${err.message}`;
        } finally {
          inflight = false;
          if (running) setTimeout(captureLoop, 110);
        }
      }, "image/jpeg", 0.90);
      return;
    }
    setTimeout(captureLoop, 90);
  }

  async function startSession() {
    try {
      await openCamera();
      const camOpt = el.cameraSelect.options[el.cameraSelect.selectedIndex];
      await apiPost("/start", {
        alias: el.alias.value.trim(),
        session_tag: sessionTag,
        prior_belief: el.prior.value,
        camera_label: camOpt ? camOpt.textContent : "",
      });
      resetGaugeUI();
      el.btnReset.disabled = false;
      el.btnStart.textContent = "촬영 중...";
      el.btnStart.disabled = true;
      el.hintText.textContent = "천천히 왼쪽(-35°)과 오른쪽(+35°)으로 고개를 돌려 주세요.";
      running = true;
      captureLoop();
    } catch (err) {
      el.hintText.textContent = `카메라/세션 시작 실패: ${err.message}`;
    }
  }

  function renderPair(p) {
    if (!review) return;
    const lm = review.frames_meta[String(-p)];
    const rm = review.frames_meta[String(p)];
    el.pairLeftImg.src = review.thumbnails[String(-p)] || "";
    el.pairRightImg.src = review.thumbnails[String(p)] || "";
    el.pairLeftCap.textContent = `왼얼 -${p}° (dL ${lm ? lm.delta_l_cheek.toFixed(2) : "-"})`;
    el.pairRightCap.textContent = `오얼 +${p}° (dL ${rm ? rm.delta_l_cheek.toFixed(2) : "-"})`;
    Array.from(el.pairTabs.children).forEach((btn) => {
      btn.classList.toggle("active", Number(btn.dataset.pair) === p);
    });
  }

  function refreshThumbs() {
    const bTxt = bestYaw === null ? "미선택" : `${bestYaw > 0 ? "+" : ""}${bestYaw}°`;
    const wTxt = worstYaw === null ? "미선택" : `${worstYaw > 0 ? "+" : ""}${worstYaw}°`;
    el.bwSummary.textContent = `베스트: ${bTxt} · 워스트: ${wTxt}`;
    Array.from(el.thumbGrid.children).forEach((card) => {
      const b = Number(card.dataset.bucket);
      card.classList.toggle("best", b === bestYaw);
      card.classList.toggle("worst", b === worstYaw);
      const pill = card.querySelector(".tag-pill");
      if (pill) pill.remove();
      if (b === bestYaw || b === worstYaw) {
        const span = document.createElement("span");
        span.className = `tag-pill ${b === bestYaw ? "best" : "worst"}`;
        span.textContent = b === bestYaw ? "BEST" : "WORST";
        card.appendChild(span);
      }
    });
  }

  async function openReview() {
    running = false;
    try {
      review = await apiPost("/review", {});
      betterSide = "";
      bestYaw = null;
      worstYaw = null;
      pickMode = "best";
      el.labelError.classList.add("hidden");
      el.exportResult.classList.add("hidden");
      document.querySelectorAll(".side-btn").forEach((b) => b.classList.remove("active"));
      el.modeBest.classList.add("active");
      el.modeWorst.classList.remove("active");

      // Pairs selector
      el.pairTabs.innerHTML = "";
      const pairs = review.pairs && review.pairs.length ? review.pairs : [];
      if (pairs.length) {
        pairs.slice(0, 4).forEach((p, idx) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = `chip ${idx === 0 ? "active" : ""}`;
          btn.dataset.pair = String(p);
          btn.textContent = `±${p}°`;
          btn.addEventListener("click", () => renderPair(p));
          el.pairTabs.appendChild(btn);
        });
        renderPair(pairs[0]);
      } else {
        const first = review.buckets[0];
        const last = review.buckets[review.buckets.length - 1];
        el.pairLeftImg.src = review.thumbnails[String(first)] || "";
        el.pairRightImg.src = review.thumbnails[String(last)] || "";
        el.pairLeftCap.textContent = `${first}°`;
        el.pairRightCap.textContent = `${last > 0 ? "+" : ""}${last}°`;
      }

      // All thumbnails
      el.thumbGrid.innerHTML = "";
      review.buckets.forEach((b) => {
        const div = document.createElement("div");
        div.className = "thumb";
        div.dataset.bucket = String(b);
        const img = document.createElement("img");
        img.src = review.thumbnails[String(b)];
        img.alt = `${b}°`;
        const cap = document.createElement("div");
        cap.textContent = `${b > 0 ? "+" : ""}${b}°`;
        div.appendChild(img);
        div.appendChild(cap);
        div.addEventListener("click", () => {
          if (pickMode === "best") {
            if (worstYaw === b) worstYaw = null;
            bestYaw = bestYaw === b ? null : b;
          } else {
            if (bestYaw === b) bestYaw = null;
            worstYaw = worstYaw === b ? null : b;
          }
          refreshThumbs();
        });
        el.thumbGrid.appendChild(div);
      });
      refreshThumbs();

      el.stepCapture.classList.add("hidden");
      el.stepLabel.classList.remove("hidden");
    } catch (err) {
      el.hintText.textContent = `리뷰 준비 실패: ${err.message}`;
      running = true;
      captureLoop();
    }
  }

  function triggerDownload(url, filename) {
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  // Event bindings
  document.querySelectorAll("[data-tag]").forEach((btn) => {
    btn.addEventListener("click", () => {
      sessionTag = btn.dataset.tag;
      document.querySelectorAll("[data-tag]").forEach((b) => b.classList.toggle("active", b === btn));
    });
  });

  el.mirrorToggle.addEventListener("change", () => {
    el.video.classList.toggle("mirrored", el.mirrorToggle.checked);
  });

  el.cameraSelect.addEventListener("change", async () => {
    if (running) {
      try {
        await openCamera();
      } catch (err) {
        el.hintText.textContent = `카메라 전환 실패: ${err.message}`;
      }
    }
  });

  el.btnStart.addEventListener("click", startSession);
  el.btnReset.addEventListener("click", startSession);
  el.btnToLabel.addEventListener("click", openReview);

  document.querySelectorAll(".side-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      betterSide = btn.dataset.side;
      document.querySelectorAll(".side-btn").forEach((b) => b.classList.toggle("active", b === btn));
    });
  });

  el.modeBest.addEventListener("click", () => {
    pickMode = "best";
    el.modeBest.classList.add("active");
    el.modeWorst.classList.remove("active");
  });
  el.modeWorst.addEventListener("click", () => {
    pickMode = "worst";
    el.modeWorst.classList.add("active");
    el.modeBest.classList.remove("active");
  });

  el.btnBack.addEventListener("click", () => {
    el.stepLabel.classList.add("hidden");
    el.stepCapture.classList.remove("hidden");
    el.btnStart.disabled = false;
    el.btnStart.textContent = "촬영 다시 시작";
    running = false;
  });

  el.btnExport.addEventListener("click", async () => {
    el.labelError.classList.add("hidden");
    if (!betterSide) {
      el.labelError.textContent = "Q1. 왼얼 / 오얼 / 비슷함(대칭) 중 하나를 선택해 주세요.";
      el.labelError.classList.remove("hidden");
      return;
    }
    el.btnExport.disabled = true;
    try {
      const res = await apiPost("/export", {
        alias: el.alias.value.trim(),
        session_tag: sessionTag,
        prior_belief: el.prior.value,
        label_better_side: betterSide,
        label_best_yaw: bestYaw,
        label_worst_yaw: worstYaw,
        label_confidence_1to5: Number(el.confidence.value),
        note: el.note.value.trim(),
      });
      const kb = (res.size_bytes / 1024).toFixed(0);
      el.exportSummary.textContent = "";
      el.exportSummary.append("파일명: ");
      const c1 = document.createElement("code");
      c1.textContent = res.zip_filename;
      el.exportSummary.append(c1, ` (${kb} KB · ${res.captured_count}장)`, document.createElement("br"), "저장 위치: ");
      const c2 = document.createElement("code");
      c2.textContent = res.zip_path;
      el.exportSummary.append(c2);
      el.downloadLink.href = res.download_url;
      el.downloadLink.download = res.zip_filename;
      el.exportResult.classList.remove("hidden");
      triggerDownload(res.download_url, res.zip_filename);
    } catch (err) {
      el.labelError.textContent = err.message;
      el.labelError.classList.remove("hidden");
    } finally {
      el.btnExport.disabled = false;
    }
  });

  el.btnNextSession.addEventListener("click", () => {
    const nextTag = NEXT_TAG_MAP[sessionTag] || "front_1";
    sessionTag = nextTag;
    document.querySelectorAll("[data-tag]").forEach((b) => b.classList.toggle("active", b.dataset.tag === nextTag));
    el.note.value = "";
    el.stepLabel.classList.add("hidden");
    el.stepCapture.classList.remove("hidden");
    el.btnStart.disabled = false;
    el.btnStart.textContent = "촬영 시작";
    resetGaugeUI();
    el.hintText.textContent = `다음 세션(${nextTag}) 준비 완료. [촬영 시작]을 눌러 주세요.`;
  });

  listCameras();
})();
"""


class CaptureServerState:
    def __init__(self, output_dir: Path) -> None:
        self.output_dir = Path(output_dir).resolve()
        self.token = secrets.token_urlsafe(24)
        self.guard = threading.Lock()
        self.mp_lock = threading.Lock()
        self.mp = None
        self.landmarker = None
        self.session: CaptureSession | None = None
        self.downloads: dict[str, tuple[Path, float]] = {}

    def ensure_landmarker(self) -> None:
        with self.mp_lock:
            if self.landmarker is None:
                self.mp, self.landmarker = create_landmarker()

    def close(self) -> None:
        with self.mp_lock:
            if self.landmarker is not None:
                try:
                    self.landmarker.close()
                except Exception:
                    pass
                self.landmarker = None

    def register_download(self, zip_path: Path) -> str:
        now = time.monotonic()
        with self.guard:
            expired = [k for k, (_, ts) in self.downloads.items() if now - ts > DOWNLOAD_TTL_SEC]
            for k in expired:
                self.downloads.pop(k, None)
            dl_token = secrets.token_urlsafe(24)
            self.downloads[dl_token] = (zip_path, now)
            return dl_token

    def resolve_download(self, dl_token: str) -> Path | None:
        with self.guard:
            item = self.downloads.get(dl_token)
            if item is None:
                return None
            zip_path, ts = item
            if time.monotonic() - ts > DOWNLOAD_TTL_SEC or not zip_path.is_file():
                return None
            return zip_path


def make_handler(state: CaptureServerState):
    class Handler(http.BaseHTTPRequestHandler):
        def log_message(self, *args):  # noqa: D102
            pass

        def _send(self, body: bytes | dict[str, Any], content: str = "application/json", status: int = 200, extra_headers: dict[str, str] | None = None):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            ctype = content if content == "application/zip" else f"{content}; charset=utf-8"
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
            )
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Length", str(len(body)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            try:
                self.wfile.write(body)
            except (ConnectionError, OSError):
                pass

        def do_GET(self):
            if self.headers.get("Host") != self.server.host:
                return self._send({}, status=403)
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/":
                html = INDEX_HTML.replace("__TOKEN__", state.token).encode("utf-8")
                return self._send(html, content="text/html")
            if parsed.path == "/app.js":
                return self._send(APP_JS.encode("utf-8"), content="text/javascript")
            if parsed.path == "/download":
                qs = urllib.parse.parse_qs(parsed.query)
                dl_token = (qs.get("token") or [""])[0]
                zip_path = state.resolve_download(dl_token)
                if zip_path is None:
                    return self._send({"error": "다운로드 링크가 만료되었거나 존재하지 않습니다."}, status=404)
                return self._send(
                    zip_path.read_bytes(),
                    content="application/zip",
                    extra_headers={"Content-Disposition": f'attachment; filename="{zip_path.name}"'},
                )
            return self._send({}, status=404)

        def do_POST(self):
            expected_host = self.server.host
            if (
                self.headers.get("Host") != expected_host
                or self.headers.get("Origin") != f"http://{expected_host}"
                or self.headers.get("X-App") != state.token
            ):
                return self._send({}, status=403)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 <= length <= MAX_UPLOAD_BYTES:
                    raise ValueError("요청 크기가 허용 범위를 초과했습니다.")
                raw_body = self.rfile.read(length)
                action = self.path.lstrip("/")

                if action == "start":
                    payload = json.loads(raw_body.decode("utf-8") or "{}")
                    state.ensure_landmarker()
                    with state.guard:
                        state.session = CaptureSession(
                            alias=str(payload.get("alias", "")),
                            session_tag=str(payload.get("session_tag", "front_1")),
                            prior_belief=str(payload.get("prior_belief", "unknown")),
                            camera_label=str(payload.get("camera_label", "")),
                        )
                        return self._send({"session_id": state.session.session_id})

                if action == "frame":
                    arr = np.frombuffer(raw_body, dtype=np.uint8)
                    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if bgr is None:
                        raise ValueError("프레임 이미지를 읽지 못했습니다.")
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    state.ensure_landmarker()
                    with state.mp_lock:
                        mp_img = state.mp.Image(
                            image_format=state.mp.ImageFormat.SRGB,
                            data=np.ascontiguousarray(rgb),
                        )
                        res = state.landmarker.detect(mp_img)
                    with state.guard:
                        if state.session is None:
                            raise ValueError("세션이 시작되지 않았습니다.")
                        if not res.face_landmarks or not res.facial_transformation_matrixes:
                            return self._send(
                                state.session.status_payload(hint="얼굴을 화면 중앙에 맞춰 주세요")
                            )
                        h, w = rgb.shape[:2]
                        lm_norm = np.array(
                            [(v.x, v.y, v.z) for v in res.face_landmarks[0]], dtype=np.float32
                        )
                        lm_px = np.column_stack([lm_norm[:, 0] * w, lm_norm[:, 1] * h]).astype(np.float32)
                        rot = np.asarray(res.facial_transformation_matrixes[0], dtype=np.float64)
                        return self._send(state.session.ingest_frame(rgb, lm_norm, lm_px, rot))

                if action == "review":
                    with state.guard:
                        if state.session is None:
                            raise ValueError("진행 중인 세션이 없습니다.")
                        return self._send(state.session.review_data())

                if action == "export":
                    payload = json.loads(raw_body.decode("utf-8") or "{}")
                    with state.guard:
                        if state.session is None:
                            raise ValueError("진행 중인 세션이 없습니다.")
                        out = state.session.export_bundle(state.output_dir, payload)
                    dl_token = state.register_download(Path(out["zip_path"]))
                    out["download_url"] = f"/download?token={dl_token}"
                    return self._send(out)

                return self._send({"error": "잘못된 요청 경로입니다."}, status=404)
            except ValueError as exc:
                return self._send({"error": str(exc)}, status=400)
            except Exception:
                traceback.print_exc()
                return self._send({"error": "처리 중 오류가 발생했습니다. 터미널 로그를 확인하세요."}, status=500)

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="KHUDA 10th E5 teammate webcam capture & self-labeling ZIP exporter (CPU-only)."
    )
    parser.add_argument("--port", type=int, default=0, help="Localhost port (default: random free port).")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for captured sessions and .zip files (gitignored).",
    )
    args = parser.parse_args(argv)

    cv2.setNumThreads(1)
    state = CaptureServerState(args.output_dir)
    server = http.ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state))
    server.host = f"127.0.0.1:{server.server_port}"
    server.timeout = 1.0
    url = f"http://{server.host}"
    print(f"E5 Capture Tool running at {url}", flush=True)
    print(f"Outputs will be saved to: {state.output_dir}", flush=True)
    print("종료하려면 Ctrl+C 를 누르세요.", flush=True)
    if not args.no_browser:
        webbrowser.open(url)

    try:
        while True:
            server.handle_request()
            with state.guard:
                if (
                    state.session is not None
                    and time.monotonic() - state.session.last_active_monotonic > SESSION_IDLE_TIMEOUT_SEC
                ):
                    state.session = None
    except KeyboardInterrupt:
        pass
    finally:
        state.close()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
