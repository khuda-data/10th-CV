"""Offline CPU analyzer for E5 field capture ZIPs (+ preliminary E3-A/E3-B real-landmark checks).

Supports both direct E5 session .zip files and nested wrapper .zip archives.
Never saves or prints raw images; use --anonymize to replace teammate aliases with S01, S02, ...
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.crop import crop_square_with_padding, project_landmarks_to_crop
from core.geometry import GEOM_FEATURE_NAMES, GEOM_FEATURE_PARITY, extract_geom_features
from core.masks import REGION_IDS, compute_region_patch_masks, flip_region_masks

SUBSET_30_BUCKETS = frozenset({-30, -25, -20, -15, -10, -5, 0, 5, 10, 15, 20, 25, 30})
SWAP_PAIRS = (
    (33, 263), (133, 362), (159, 386), (145, 374),
    (70, 300), (63, 293), (105, 334), (66, 296), (107, 336),
    (156, 383), (124, 353), (98, 327), (48, 278), (102, 331),
    (234, 454), (93, 323), (132, 361), (58, 288), (172, 397),
    (136, 365), (150, 379), (149, 378), (176, 400), (148, 377),
    (61, 291),
)


def _iter_sessions(input_dir: Path) -> list[dict[str, Any]]:
    sessions: list[dict[str, Any]] = []

    def _read_e5_zip(zf: zipfile.ZipFile, source_name: str, group_hint: str) -> bool:
        names = [n for n in zf.namelist() if not n.startswith("__MACOSX")]
        meta_candidates = [n for n in names if n.endswith("/meta.json") or n == "meta.json"]
        if not meta_candidates:
            return False
        meta = json.loads(zf.read(meta_candidates[0]).decode("utf-8"))
        if meta.get("schema_version") != "e5_capture_v1":
            return False
        npz_candidates = [n for n in names if n.endswith("/landmarks.npz") or n == "landmarks.npz"]
        lm_data = None
        if npz_candidates:
            with zf.open(npz_candidates[0]) as f:
                with np.load(f, allow_pickle=False) as d:
                    lm_data = {k: d[k] for k in d.files}
        sessions.append(
            {
                "source": source_name,
                "group_hint": group_hint,
                "meta": meta,
                "landmarks": lm_data,
            }
        )
        return True

    for zp in sorted(input_dir.glob("*.zip")):
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                if _read_e5_zip(zf, zp.name, zp.stem.split("_front")[0].split("_side")[0]):
                    continue
                inner_zips = [
                    n for n in zf.namelist() if n.endswith(".zip") and not n.startswith("__MACOSX")
                ]
                for iz in sorted(inner_zips):
                    with zipfile.ZipFile(io.BytesIO(zf.read(iz)), "r") as z2:
                        _read_e5_zip(z2, f"{zp.name}::{iz}", zp.stem)
        except Exception as exc:
            print(f"[WARN] Skipping {zp.name}: {exc}", file=sys.stderr)
    return sessions


def _mirror_landmarks_px(lm_px: np.ndarray, width: float) -> np.ndarray:
    out = lm_px.copy()
    out[:, 0] = (width - 1.0) - out[:, 0]
    for r, l in SWAP_PAIRS:
        out[r], out[l] = out[l].copy(), out[r].copy()
    return out


def analyze_sessions(sessions: list[dict[str, Any]], *, anonymize: bool = True) -> dict[str, Any]:
    by_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sess in sessions:
        alias = (sess["meta"].get("alias") or "").strip()
        key = alias if alias else sess["group_hint"]
        by_subject[key].append(sess)

    subj_map = {
        raw: (f"S{idx:02d}" if anonymize else raw)
        for idx, raw in enumerate(sorted(by_subject.keys()), 1)
    }

    t7, t9, t15, elapsed_all = [], [], [], []
    dl_records = []  # (is_side, dl_zero, dl_front5, dl_med_abs)
    retest_rows = []
    flip_rows = []
    total_yaw_mismatch = 0

    # Preliminary E3-A/E3-B counters on real captured frames
    e3_frames_30 = 0
    underflow_counts = {r: 0 for r in REGION_IDS}
    patch_totals = {r: [] for r in REGION_IDS}
    max_mask_flip_err = 0.0
    max_geom_flip_err = 0.0
    e3_frames_all = 0

    for raw_key, items in sorted(by_subject.items()):
        sid = subj_map[raw_key]
        tag_map: dict[str, dict[str, Any]] = {}
        for sess in items:
            m = sess["meta"]
            s = m.get("summary", {})
            l = m.get("labels", {})
            tag = m.get("session_tag", "custom")
            tag_map[tag] = m
            total_yaw_mismatch += int(s.get("yaw_sign_mismatch_count", 0))
            if s.get("time_to_7_buckets_sec") is not None:
                t7.append(float(s["time_to_7_buckets_sec"]))
            if s.get("time_to_9_buckets_sec") is not None:
                t9.append(float(s["time_to_9_buckets_sec"]))
            if s.get("time_to_15_buckets_sec") is not None:
                t15.append(float(s["time_to_15_buckets_sec"]))
            if m.get("elapsed_sec") is not None:
                elapsed_all.append(float(m["elapsed_sec"]))

            frames = m.get("frames", {})
            dl_zero = frames.get("0", {}).get("delta_l_cheek")
            f5_vals = [
                abs(float(frames[k]["delta_l_cheek"]))
                for k in ("-5", "0", "5")
                if k in frames
            ]
            dl_front5 = float(np.mean(f5_vals)) if f5_vals else None
            dl_med_abs = float(s.get("median_abs_delta_l_cheek", 0.0))
            is_side = tag.startswith("side_")
            dl_records.append(
                {
                    "subject": sid,
                    "tag": tag,
                    "is_side": is_side,
                    "dl_zero": None if dl_zero is None else float(dl_zero),
                    "dl_front5_abs": dl_front5,
                    "dl_med_abs": dl_med_abs,
                }
            )

            # Preliminary E3 check using real landmarks.npz + face_bbox_px
            lm_data = sess["landmarks"]
            fsize = m.get("frame_size") or [640, 480]
            fw, fh = int(fsize[0]), int(fsize[1])
            if lm_data is not None:
                buckets = lm_data["buckets"].tolist()
                lms_px = lm_data["landmarks_px"]
                yprs = lm_data["ypr_deg"]
                dummy_rgb = np.zeros((fh, fw, 3), dtype=np.uint8)
                for idx, b in enumerate(buckets):
                    finfo = frames.get(str(b))
                    if not finfo or "face_bbox_px" not in finfo:
                        continue
                    x0, y0, x1, y1 = finfo["face_bbox_px"]
                    _, meta_crop = crop_square_with_padding(
                        dummy_rgb, (x0, y0, x1 - x0, y1 - y0), margin=1.35, out_size=224
                    )
                    lm_crop = project_landmarks_to_crop(lms_px[idx], meta_crop, out_size=224)
                    mask_out = compute_region_patch_masks(lm_crop, image_size=224, patch_size=14, min_patch_weight=0.5)
                    e3_frames_all += 1
                    if b in SUBSET_30_BUCKETS:
                        e3_frames_30 += 1
                        for r in REGION_IDS:
                            cnt = mask_out["patch_counts"][r]
                            patch_totals[r].append(cnt)
                            if cnt == 0:
                                underflow_counts[r] += 1

                    # Real-landmark flip equivariance check
                    lm_crop_flip = _mirror_landmarks_px(lm_crop, 224.0)
                    mask_flip_recomp = compute_region_patch_masks(
                        lm_crop_flip, image_size=224, patch_size=14, min_patch_weight=0.5
                    )
                    m_err = float(
                        np.abs(flip_region_masks(mask_out["soft_masks"]) - mask_flip_recomp["soft_masks"]).max()
                    )
                    max_mask_flip_err = max(max_mask_flip_err, m_err)

                    yaw = float(yprs[idx, 0])
                    g1 = extract_geom_features(lm_crop, yaw)
                    g2 = extract_geom_features(lm_crop_flip, -yaw)
                    for k in GEOM_FEATURE_NAMES:
                        max_geom_flip_err = max(
                            max_geom_flip_err, abs(g2[k] - GEOM_FEATURE_PARITY[k] * g1[k])
                        )

        # Self-label retest & lighting flip summary
        if "front_1" in tag_map and "front_2" in tag_map:
            l1, l2 = tag_map["front_1"]["labels"], tag_map["front_2"]["labels"]
            b1, b2 = l1.get("label_best_yaw"), l2.get("label_best_yaw")
            retest_rows.append(
                {
                    "subject": sid,
                    "side_match": l1.get("label_better_side") == l2.get("label_better_side"),
                    "f1_side": l1.get("label_better_side"),
                    "f2_side": l2.get("label_better_side"),
                    "best_yaw_diff": None if (b1 is None or b2 is None) else abs(int(b1) - int(b2)),
                }
            )
        if "front_1" in tag_map:
            base_side = tag_map["front_1"]["labels"].get("label_better_side")
            for stag in ("side_L", "side_R"):
                if stag in tag_map:
                    ss = tag_map[stag]["labels"].get("label_better_side")
                    flip_rows.append(
                        {"subject": sid, "tag": stag, "front_side": base_side, "side_label": ss, "flipped": ss != base_side}
                    )

    # Threshold sweep across frontal 0° / |yaw|<=5° / all-angle median
    sweep = {}
    for metric_name, extractor in (
        ("yaw_0_abs", lambda r: None if r["dl_zero"] is None else abs(r["dl_zero"])),
        ("front_abs_le5", lambda r: r["dl_front5_abs"]),
        ("all_median_abs", lambda r: r["dl_med_abs"]),
    ):
        rows = []
        for thr in (0.15, 0.18, 0.20, 0.22, 0.25):
            tp = fp = tn = fn = 0
            for r in dl_records:
                val = extractor(r)
                if val is None:
                    continue
                pred_side = val > thr
                if r["is_side"] and pred_side:
                    tp += 1
                elif r["is_side"] and not pred_side:
                    fn += 1
                elif not r["is_side"] and pred_side:
                    fp += 1
                else:
                    tn += 1
            rows.append(
                {
                    "threshold": thr,
                    "tp": tp,
                    "fn": fn,
                    "fp": fp,
                    "tn": tn,
                    "tpr": round(tp / max(1, tp + fn), 3),
                    "fpr": round(fp / max(1, fp + tn), 3),
                    "acc": round((tp + tn) / max(1, tp + fn + fp + tn), 3),
                }
            )
        sweep[metric_name] = rows

    def _stats(vals: list[float]) -> dict[str, float] | None:
        if not vals:
            return None
        return {
            "n": len(vals),
            "mean": round(float(np.mean(vals)), 2),
            "median": round(float(np.median(vals)), 2),
            "min": round(float(np.min(vals)), 2),
            "max": round(float(np.max(vals)), 2),
        }

    return {
        "subject_count": len(by_subject),
        "session_count": len(sessions),
        "yaw_sign_mismatch_total": total_yaw_mismatch,
        "timing_sec": {
            "to_7_buckets": _stats(t7),
            "to_9_buckets": _stats(t9),
            "to_15_buckets": _stats(t15),
            "elapsed": _stats(elapsed_all),
        },
        "delta_l_cheek_sessions": dl_records,
        "threshold_sweep": sweep,
        "self_label_retest": retest_rows,
        "self_label_lighting_flip": flip_rows,
        "preliminary_e3_real_landmarks": {
            "frames_all": e3_frames_all,
            "frames_pm30": e3_frames_30,
            "underflow_pm30": underflow_counts,
            "mean_patches_pm30": {
                r: (round(float(np.mean(patch_totals[r])), 2) if patch_totals[r] else 0.0)
                for r in REGION_IDS
            },
            "min_patches_pm30": {
                r: (int(np.min(patch_totals[r])) if patch_totals[r] else 0) for r in REGION_IDS
            },
            "max_mask_flip_err": round(max_mask_flip_err, 6),
            "max_geom_flip_err": round(max_geom_flip_err, 8),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze E5 field capture ZIPs (CPU-only).")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory holding E5 .zip files.")
    parser.add_argument("--anonymize", action="store_true", help="Replace teammate aliases with S01, S02, ...")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON summary.")
    args = parser.parse_args(argv)

    sessions = _iter_sessions(args.input_dir)
    if not sessions:
        print(f"No E5 capture ZIPs found in {args.input_dir}", file=sys.stderr)
        return 1

    report = analyze_sessions(sessions, anonymize=args.anonymize)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
