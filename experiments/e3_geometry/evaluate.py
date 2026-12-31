"""E3 check on the London photos (local only; nothing personal is printed or saved).

python experiments/e3_geometry/evaluate.py LONDON_DIR VOTES_CSV LANDMARKER.task DETECTOR.tflite [CAPTURE_DIR]
LONDON_DIR has {neutral,smiling}_{left,right}_3quarter/*.jpg. CAPTURE_DIR has E5 sessions (landmarks.npz only).
The 10 features were fixed before looking at any vote. London is a final test set: do not pick features from this output.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments/e5_capture_field")]
from core.geometry import REGION_IDS, extract_geom_features, region_patch_masks  # noqa: E402
from capture_tool import rotation_matrix_to_canonical_ypr  # noqa: E402


def models(landmarker, detector):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=Path(landmarker).read_bytes()), output_facial_transformation_matrixes=True))
    fd = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
        base_options=BaseOptions(model_asset_buffer=Path(detector).read_bytes())))

    def run(rgb):
        im = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        r, d = lm.detect(im), fd.detect(im).detections
        if not r.face_landmarks or not d:
            return None
        px = np.array([(q.x, q.y) for q in r.face_landmarks[0]]) * [rgb.shape[1], rgb.shape[0]]
        b = max((x.bounding_box for x in d), key=lambda b: b.width * b.height)
        side = max(1, round(max(b.width, b.height) * 1.35))  # same square as face_crop.py blazeface_135
        corner = np.round([b.origin_x + b.width / 2 - side / 2, b.origin_y + b.height / 2 - side / 2])
        return px, rotation_matrix_to_canonical_ypr(np.asarray(r.facial_transformation_matrixes[0]))[0], (px - corner) * 224 / side
    return run


def agreement(margin, d, draws):
    """Share of non-tie votes that agree, and its person-bootstrap samples."""
    hit = np.where(margin > 0, d.L, d.R)
    q = pd.DataFrame({"p": d.person_id.values, "h": hit, "n": (d.L + d.R).values}).groupby("p").sum()
    return q.h.sum() / q.n.sum(), q.h.values[draws].sum(1) / q.n.values[draws].sum(1)


def cross_fit(X, d, seed, lam=1.0):
    """Ridge logistic without intercept, 5 folds by person. lam is fixed in advance, not tuned."""
    from scipy.optimize import minimize
    ids = np.random.default_rng(seed).permutation(d.person_id.unique())
    fold = d.person_id.map({p: i % 5 for i, p in enumerate(ids)}).values
    out = np.zeros(len(d))
    for k in range(5):
        a = fold != k
        sd = X[a].std(0)
        Z, L, R = X[a] / sd, d.L.values[a], d.R.values[a]
        f = lambda w: (L * np.logaddexp(0, -Z @ w) + R * np.logaddexp(0, Z @ w)).mean() + lam * w @ w / len(Z)  # noqa: B023,E731
        out[~a] = X[~a] / sd @ minimize(f, np.zeros(X.shape[1])).x
    return out


def main(london, votes, landmarker, detector, captures=None):
    run, rows, masks, flips = models(landmarker, detector), [], [], []
    for expr in ("neutral", "smiling"):
        for name in ("left", "right"):
            for f in sorted(Path(london, f"{expr}_{name}_3quarter").glob("*.jpg")):
                rgb = cv2.cvtColor(cv2.imdecode(np.fromfile(f, np.uint8), 1), cv2.COLOR_BGR2RGB)
                r = run(rgb)
                if r is None:
                    print("no face in one photo")
                    continue
                px, yaw, crop = r
                x = extract_geom_features(px, yaw)
                rows.append({"person_id": f.stem.split("_")[0].zfill(3), "expression": expr, "left": yaw < 0, "yaw": abs(yaw), **x})
                masks.append(region_patch_masks(crop))
                if len(flips) < 60 and (m := run(rgb[:, ::-1])):
                    flips.append(np.abs(np.subtract(list(x.values()), list(extract_geom_features(m[0], m[1]).values()))))
    t = pd.DataFrame(rows)
    names = list(t.columns[4:])
    yaw = t.pop("yaw")
    print(f"photos {len(t)}, |yaw| {yaw.quantile([.05, .5, .95]).round(1).tolist()}")
    print("landmarker re-run on mirrored photos, median error / feature SD:",
          dict(zip(names, (np.median(flips, 0) / t[names].std().values).round(2))))

    w = t.assign(yaw=yaw).drop_duplicates(["person_id", "expression", "left"]).set_index(["person_id", "expression", "left"]).unstack("left").dropna()
    D = pd.DataFrame({k: w[k, True] - w[k, False] for k in names + ["yaw"]})  # left cheek photo minus right cheek photo
    v = pd.read_csv(votes, dtype={"person_id": str}, encoding="utf-8-sig")
    v["person_id"] = v.person_id.str.zfill(3)
    n = v.groupby(["person_id", "expression"]).choice_canonical.agg(L=lambda c: (c == "left_cheek").sum(), R=lambda c: (c == "right_cheek").sum())
    d = n.join(D, how="inner").reset_index()
    print(f"pairs {len(d)}, people {d.person_id.nunique()}, votes without ties {int((d.L + d.R).sum())}")
    P = d.person_id.nunique()
    draws = np.random.default_rng(0).integers(0, P, (4000, P))
    both = D[names].unstack("expression")
    signs = np.random.default_rng(1).choice([-1, 1], (4000, P))
    person = d.person_id.astype("category").cat.codes.values

    def z(x):  # does the feature follow the votes? person-level sign-flip test, two-sided
        s = pd.Series(x / x.std() * (d.L - d.R)).groupby(person).sum().values
        return s.sum() / np.sqrt((s ** 2).sum()), signs @ s / np.sqrt((s ** 2).sum())
    Z = {k: z(d[k].values) for k in names}
    top = np.max([np.abs(b) for _, b in Z.values()], 0)
    print("feature           repeat(neutral-smiling)  r with |yaw| gap  z    p(corrected for 10)")
    for k in names:
        rep = np.corrcoef(both[k, "neutral"], both[k, "smiling"])[0, 1] if both[k].notna().all().all() else both[k].corr().iloc[0, 1]
        print(f"{k:17s} {rep:+.2f}  {np.corrcoef(d[k], d.yaw)[0, 1]:+.2f}  {Z[k][0]:+.2f}  {(top >= abs(Z[k][0])).mean():.2f}")
    for label, X in (("10 features", d[names].values), ("|yaw| gap only", d[["yaw"]].values), ("both", d[names + ["yaw"]].values)):
        a = [agreement(cross_fit(X, d, s), d, draws) for s in range(5)]
        lo, hi = np.percentile(np.mean([b for _, b in a], 0), [2.5, 97.5])
        print(f"{label}: unseen people, votes matched {np.mean([p for p, _ in a]):.1%} [{lo:.1%}, {hi:.1%}]")

    M = np.stack(masks)
    kept = (M >= .5).sum((2, 3))
    for b, a in (("<=30 deg", yaw.values <= 30), (">30 deg", yaw.values > 30)):
        if a.any():
            print(f"masks {b}: photos {a.sum()}", {r: f"patches min {kept[a, i].min()} median {np.median(kept[a, i]):.0f}, empty {(kept[a, i] == 0).mean():.1%}"
                                                  for i, r in enumerate(REGION_IDS)})
    for c in sorted(Path(captures).glob("*/landmarks.npz")) if captures else []:
        q, meta = np.load(c, allow_pickle=False), json.loads((c.parent / "meta.json").read_text(encoding="utf-8"))
        X = np.array([list(extract_geom_features(p, y[0]).values()) for p, y in zip(q["landmarks_px"], q["ypr_deg"])])
        print("capture", meta["session_tag"], "largest step between 5 deg neighbours / feature SD:", round(float((np.abs(np.diff(X, axis=0)) / t[names].std().values).max()), 2))


if __name__ == "__main__":
    main(*sys.argv[1:])
