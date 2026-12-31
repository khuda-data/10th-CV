"""Cache MediaPipe landmarks once so that evaluate.py runs in seconds. Photos, ratings and caches stay on this computer.

python landmarks.py london LONDON_DIR OUT_DIR LANDMARKER.task DETECTOR.tflite
python landmarks.py scut   SCUT_DIR   OUT_DIR LANDMARKER.task          (has Images/ and train_test_files/)
python landmarks.py mebeauty PARQUET_DIR OUT_DIR LANDMARKER.task
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e5_capture_field"))
from capture_tool import rotation_matrix_to_canonical_ypr  # noqa: E402


def london(d):
    for expr in ("neutral", "smiling"):
        for view in ("left", "right", "front"):
            for f in sorted((d / (f"{expr}_front" if view == "front" else f"{expr}_{view}_3quarter")).glob("*.jpg")):
                yield f"{f.stem.split('_')[0].zfill(3)}|{expr}|{view}", np.nan, np.fromfile(f, np.uint8)


def scut(d):
    split = next(d.rglob("cross_validation_1"))
    for line in sorted((split / "test_1.txt").read_text().splitlines() + (split / "train_1.txt").read_text().splitlines()):
        if line.strip():
            name, score = line.split()
            yield name, float(score), np.fromfile(d / "Images" / name, np.uint8)


def mebeauty(d):
    import pandas as pd
    for f in sorted(d.glob("*.parquet")):
        t = pd.read_parquet(f, columns=["image", "beauty_score"])
        for i, (im, score) in enumerate(zip(t.image, t.beauty_score)):
            yield f"{f.stem}|{i}", float(score), np.frombuffer(im["bytes"], np.uint8)


def main(kind, folder, out, landmarker, detector=None):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    base = lambda p: BaseOptions(model_asset_buffer=Path(p).read_bytes())  # noqa: E731
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=base(landmarker), output_facial_transformation_matrixes=True))
    fd = detector and vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(base_options=base(detector)))
    rows, missed = [], 0
    for name, score, data in {"london": london, "scut": scut, "mebeauty": mebeauty}[kind](Path(folder)):
        rgb = np.ascontiguousarray(cv2.cvtColor(cv2.imdecode(data, 1), cv2.COLOR_BGR2RGB))
        im = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        r, found = lm.detect(im), fd.detect(im).detections if fd else None
        if not r.face_landmarks or found == []:
            missed += 1
            continue
        square = [np.nan] * 3
        if found:  # same square as face_crop.py blazeface_135
            b = max((x.bounding_box for x in found), key=lambda b: b.width * b.height)
            side = max(1, round(max(b.width, b.height) * 1.35))
            square = [round(b.origin_x + b.width / 2 - side / 2), round(b.origin_y + b.height / 2 - side / 2), side]
        h, w = rgb.shape[:2]
        rows.append((name, score, np.float32([(p.x * w, p.y * h, p.z * w) for p in r.face_landmarks[0]]),
                     rotation_matrix_to_canonical_ypr(np.asarray(r.facial_transformation_matrixes[0])), square))
    np.savez(Path(out) / f"{kind}.npz", **dict(zip(("id", "score", "p", "ypr", "square"), map(np.array, zip(*rows)))))
    print(kind, len(rows), "photos,", missed, "without a face")


if __name__ == "__main__":
    main(*sys.argv[1:])
