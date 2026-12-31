"""Shared pure modules for SelfiePreference v4.

Planned stateless submodules (zero web/camera/UI imports):
- artifact:  versioned manifest.json + weights.npz (allow_pickle=False) loader/saver
- geometry:  canonical yaw sign, MediaPipe Tasks wrappers, 16x16 region masks, phi_geom
- backbone:  frozen DINOv2-base (float32 on MPS/CUDA/CPU) with optional Layer-0 token slicing
- model:     flip-symmetrized unified scorer S_sym + Layer-0 3-region contrastive Shapley XAI
- decision:  Nadaraya-Watson curve smoothing, band estimation, sigma_light abstention
"""
