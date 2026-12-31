"""Shared pure modules for SelfiePreference v4 (zero web/camera/UI imports).

Stateless submodules:
- artifact:  versioned weights/v4/manifest.json + weights.npz (allow_pickle=False) loader/saver
- pose:      canonical yaw sign (negative_left_face_exposed), atan2 YPR, anatomical & sprite checks
- crop:      blazeface_135 fail-closed cropper with 4-tuple pad & ΔL_cheek luminance monitor
- masks:     3-region + skin_global 16x16 patch masks with deterministic flip equivariance
- geometry:  8 flip-consistent MediaPipe geometric ratios mapped to REGION_IDS
- model:     frozen DINOv2-base patch_mean(768D) wrapper, S_sym, Layer-0 token drop/mask, 4-slot occlusion
- xai:       exact 3-region Shapley, Nadaraya-Watson curve smoothing, 8-row priority state machine
- feedback:  scalar-only append-only feedback_v4.jsonl logger with Windows spillover handling
"""

__all__ = [
    "artifact",
    "pose",
    "crop",
    "masks",
    "geometry",
    "model",
    "xai",
    "feedback",
]
