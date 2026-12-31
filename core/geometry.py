"""phi_geom and 16x16 region masks from MediaPipe Face Mesh landmarks (docs/CONTRACTS.md section 2).

Yaw is canonical: negative = left cheek exposed. Landmark indices follow the unmirrored person,
so index 33 is the person's right eye.
"""
import cv2
import numpy as np

# (person's right, person's left) landmark pairs
EYE_OUT, EYE_IN, EYE_TOP, EYE_BOT = (33, 263), (133, 362), (159, 386), (145, 374)
BROW, MOUTH_CORNER, JAW, SIDE_OVAL = (105, 334), (61, 291), (172, 397), (234, 454)
FOREHEAD, NOSE_TIP, NOSE_BASE, CHIN = 10, 1, 2, 152
BLEND_DEG = 15.0  # near/far sides swap smoothly inside +-15 deg, so the angle curve has no step at 0

REGION_IDS = ("eyes_brows", "nose", "jaw_lower")
# One convex polygon per row. Earlier regions win where two overlap.
REGION_POLYGONS = {
    "eyes_brows": ((70, 63, 105, 66, 107, 46, 53, 52, 65, 55, 33, 133, 145, 153, 144),
                   (300, 293, 334, 296, 336, 276, 283, 282, 295, 285, 263, 362, 374, 380, 373)),
    "nose": ((168, 6, 1, 4, 193, 417, 129, 358, 49, 279, 98, 327, 2),),
    "jaw_lower": ((2, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361),),
}


def extract_geom_features(landmarks_px, yaw_deg, frame_is_mirrored=False):
    """Return 10 yaw-relevant ratios. A photo and its exact mirror image give the same values.

    yaw_deg is the person's own yaw. If yaw was measured on a mirrored frame, pass frame_is_mirrored=False.
    """
    p = np.asarray(landmarks_px, dtype=np.float64)[:, :2].copy()
    if frame_is_mirrored:  # MediaPipe names sides by the image, so only the person's yaw must follow the image
        yaw_deg = -yaw_deg

    def side(pair):
        return p[pair[0]], p[pair[1]]

    axis = p[CHIN] - p[FOREHEAD]
    height = np.linalg.norm(axis)
    if not np.isfinite(p).all() or not np.isfinite(yaw_deg) or height < 1e-6:
        raise ValueError("invalid face landmarks")
    down = axis / height                     # removes roll
    out = np.array([down[1], -down[0]])      # points to the person's left side
    turn = np.clip(-yaw_deg / BLEND_DEG, -1, 1)
    near_left = (1 + turn) / 2

    def near_far(values):
        right, left = values
        return near_left * left + (1 - near_left) * right, near_left * right + (1 - near_left) * left

    def outward(pair, origin):  # signed: the far side goes below 0 when the nose passes it (|yaw| over about 25)
        right, left = side(pair)
        return -(right - p[origin]) @ out, (left - p[origin]) @ out

    eye_open = [np.linalg.norm(t - b) / max(np.linalg.norm(o - i), 1e-6) for t, b, o, i in
                zip(*map(side, (EYE_TOP, EYE_BOT, EYE_OUT, EYE_IN)))]
    brow_gap = [(t - b) @ down / height for t, b in zip(side(EYE_TOP), side(BROW))]
    mouth_mid = sum(side(MOUTH_CORNER)) / 2
    mouth_drop = [(q - p[NOSE_BASE]) @ down / height for q in side(MOUTH_CORNER)]
    jaw = [np.degrees(np.arctan2(x, (p[CHIN] - q) @ down)) / 90 for x, q in zip(outward(JAW, CHIN), side(JAW))]
    eye_mid = sum(side(EYE_IN)) / 2
    eye_near, eye_far = near_far(eye_open)
    cheek_near, cheek_far = near_far([x / height for x in outward(SIDE_OVAL, NOSE_TIP)])
    return {k: float(v) for k, v in {
        "eye_open_near": eye_near,
        "eye_open_far": eye_far,
        "brow_gap_near": near_far(brow_gap)[0],
        "mouth_drop_near": near_far(mouth_drop)[0],
        "cheek_width_near": cheek_near,
        "cheek_width_far": cheek_far,
        "jaw_angle_near": near_far(jaw)[0],
        "nose_shift": -turn * ((p[NOSE_TIP] - eye_mid) @ out) / height,
        "mouth_shift": -turn * ((mouth_mid - p[CHIN]) @ out) / height,
        "lower_face": (p[CHIN] - p[NOSE_BASE]) @ down / height,
    }.items()}


def region_patch_masks(landmarks_crop_px, image_size=224, grid=16):
    """Return float32 (3, grid, grid): the share of each patch covered by each region.

    For flip(image) use masks[..., ::-1]; never run the landmarker again.
    """
    up = 4  # shortcut: 1/4 px polygon edges, area error under 1% of a patch; use exact clipping if that matters
    p = np.asarray(landmarks_crop_px, dtype=np.float64)[:, :2]
    taken = np.zeros((image_size * up,) * 2, np.uint8)
    out = []
    for region in REGION_IDS:
        m = np.zeros_like(taken)
        for polygon in REGION_POLYGONS[region]:
            cv2.fillPoly(m, [cv2.convexHull(np.round(p[list(polygon)] * up).astype(np.int32))], 1)
        m[taken > 0] = 0
        taken |= m
        cell = image_size * up // grid
        out.append(m.reshape(grid, cell, grid, cell).mean((1, 3)))
    return np.stack(out).astype(np.float32)
