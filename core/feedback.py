"""Scalar-only append-only JSONL feedback logger with Windows PermissionError spillover."""
from __future__ import annotations

import datetime as dt
import json
import logging
import math
import threading
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)
_WRITE_LOCK = threading.Lock()

FORBIDDEN_SUBSTRINGS = (
    "image",
    "frame",
    "jpeg",
    "jpg",
    "png",
    "pixel",
    "base64",
    "b64",
    "rgb",
    "raw",
)
VALID_BETTER_SIDES = frozenset({"left", "right", "symmetric_within_noise", "abstained"})
MAX_STR_LEN = 128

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


def _validate_scalar(key: str, value: Any) -> None:
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float forbidden in feedback field '{key}': {value}")
        return
    if isinstance(value, str):
        if len(value) > MAX_STR_LEN:
            raise ValueError(f"String field '{key}' exceeds max length {MAX_STR_LEN}.")
        low = value.lower()
        if "data:image" in low or ";base64," in low:
            raise ValueError(f"Embedded image/base64 payload forbidden in field '{key}'.")
        return
    raise ValueError(f"Non-scalar value forbidden in feedback field '{key}': {type(value).__name__}")


def validate_feedback_record(record: dict[str, Any]) -> dict[str, Any]:
    for key in record:
        low = str(key).lower()
        if any(tok in low for tok in FORBIDDEN_SUBSTRINGS):
            raise ValueError(f"Image/binary field forbidden in scalar feedback log: {key}")
    cleaned = {k: v for k, v in record.items() if k in ALLOWED_KEYS}
    for k, v in cleaned.items():
        _validate_scalar(k, v)
    side = cleaned.get("better_side")
    if side is not None and side not in VALID_BETTER_SIDES:
        raise ValueError(f"Invalid better_side value: {side}")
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
    line = json.dumps(cleaned, ensure_ascii=False, allow_nan=False) + "\n"
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    with _WRITE_LOCK:
        try:
            if target.exists() and target.stat().st_size >= max_bytes:
                ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
                target.rename(target.with_name(f"{target.stem}_{ts}{target.suffix}"))
            with target.open("a", encoding="utf-8", newline="\n") as f:
                f.write(line)
                f.flush()
            return target
        except PermissionError:
            ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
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
