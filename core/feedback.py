"""Scalar-only append-only JSONL feedback logger with Windows PermissionError spillover."""
from __future__ import annotations

import datetime as dt
import json
import logging
import threading
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)
_WRITE_LOCK = threading.Lock()

FORBIDDEN_KEYS = frozenset({"image", "rgb", "jpeg", "jpg", "png", "raw", "frame", "pixels", "base64"})
ALLOWED_KEYS = frozenset(
    {
        "session_id",
        "timestamp_utc",
        "artifact_id",
        "os_platform",
        "device",
        "mediapipe_version",
        "captured_buckets",
        "lighting_imbalance",
        "lighting_warning_fired",
        "better_side",
        "stage1_abstained",
        "optimal_yaw_deg",
        "side_xai_abstained",
        "angle_xai_abstained",
        "user_satisfaction_1to5",
        "user_selected_yaw_deg",
    }
)


def validate_feedback_record(record: dict[str, Any]) -> dict[str, Any]:
    for key in record:
        low = str(key).lower()
        if low in FORBIDDEN_KEYS:
            raise ValueError(f"Image/binary field forbidden in scalar feedback log: {key}")
    cleaned = {k: v for k, v in record.items() if k in ALLOWED_KEYS}
    sat = cleaned.get("user_satisfaction_1to5")
    if sat is not None and (not isinstance(sat, int) or isinstance(sat, bool) or not 1 <= sat <= 5):
        raise ValueError("user_satisfaction_1to5 must be an integer between 1 and 5.")
    return cleaned


def append_feedback(
    record: dict[str, Any],
    path: str | Path,
    *,
    max_bytes: int = 5 * 1024 * 1024,
) -> Path | None:
    """Append one validated scalar record to feedback_v4.jsonl (Windows lock spillover safe)."""
    cleaned = validate_feedback_record(record)
    cleaned.setdefault(
        "timestamp_utc", dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")
    )
    line = json.dumps(cleaned, ensure_ascii=False) + "\n"
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    with _WRITE_LOCK:
        try:
            if target.exists() and target.stat().st_size >= max_bytes:
                ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
                target.rename(target.with_name(f"{target.stem}_{ts}{target.suffix}"))
            with target.open("a", encoding="utf-8", newline="\n") as f:
                f.write(line)
                f.flush()
            return target
        except PermissionError:
            ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
            spill = target.with_name(f"feedback_v4_spill_{ts}.jsonl")
            try:
                with spill.open("a", encoding="utf-8", newline="\n") as f:
                    f.write(line)
                    f.flush()
                return spill
            except OSError as exc:
                LOGGER.warning("Feedback spillover write failed (%s); dropping record.", exc)
                return None
        except OSError as exc:
            LOGGER.warning("Feedback write failed (%s); dropping record.", exc)
            return None
