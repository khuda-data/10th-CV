"""Acquire public pretrained assets with revision pinning & SHA-256 verification."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

from huggingface_hub import hf_hub_download

FACE_LANDMARKER_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
DINOV2_REPO_ID = "facebook/dinov2-base"
DINOV2_REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


data = Path(__file__).resolve().parent / "data"
data.mkdir(exist_ok=True)
task = data / "face_landmarker.task"
if not task.exists():
    url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    with urlopen(url, timeout=90) as response:
        blob = response.read()
    if sha256(blob).hexdigest() != FACE_LANDMARKER_SHA256:
        raise ValueError("Unexpected Face Landmarker bundle. Check model version.")
    task.write_bytes(blob)

folder = data / "dinov2-base"
for name in ("config.json", "model.safetensors"):
    if not (folder / name).exists():
        hf_hub_download(DINOV2_REPO_ID, name, revision=DINOV2_REVISION, local_dir=folder)

dino_sha = _sha256_file(folder / "model.safetensors")
print(f"DINOv2 revision={DINOV2_REVISION} model.safetensors sha256={dino_sha}")

if not (data / "open_clip_model.safetensors").exists():
    hf_hub_download(
        "laion/CLIP-ViT-B-16-laion2B-s34B-b88K",
        "open_clip_model.safetensors",
        local_dir=data,
    )
print("Model files ready")
