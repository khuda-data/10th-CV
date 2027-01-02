"""Acquire public pretrained assets pinned to weights/v4/manifest.json with SHA-256 verification."""
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

from huggingface_hub import hf_hub_download

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
FACE_LANDMARKER_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


root = Path(__file__).resolve().parent
manifest_path = root / "weights" / "v4" / "manifest.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
bb = manifest["backbone"]
dino_repo_id = str(bb["backbone_id"])
dino_revision = str(bb["revision"])
dino_expected_sha = str(manifest["dinov2_safetensors_sha256"])

data = root / "data"
data.mkdir(exist_ok=True)

task = data / "face_landmarker.task"
if not task.is_file() or _sha256_file(task) != FACE_LANDMARKER_SHA256:
    with urlopen(FACE_LANDMARKER_URL, timeout=90) as response:
        blob = response.read()
    actual_task_sha = sha256(blob).hexdigest()
    if actual_task_sha != FACE_LANDMARKER_SHA256:
        raise ValueError(
            f"Unexpected Face Landmarker SHA-256: expected {FACE_LANDMARKER_SHA256}, got {actual_task_sha}."
        )
    task.write_bytes(blob)

folder = data / "dinov2-base"
for name in ("config.json", "model.safetensors"):
    target = folder / name
    if not target.is_file():
        hf_hub_download(dino_repo_id, name, revision=dino_revision, local_dir=folder)

st_path = folder / "model.safetensors"
dino_sha = _sha256_file(st_path)
if dino_sha != dino_expected_sha:
    raise ValueError(
        f"DINOv2 model.safetensors SHA-256 mismatch: expected {dino_expected_sha}, got {dino_sha}. "
        f"Delete {st_path} and re-run prepare_models.py."
    )

print(f"Verified face_landmarker.task sha256={FACE_LANDMARKER_SHA256}")
print(f"Verified {dino_repo_id}@{dino_revision} model.safetensors sha256={dino_sha}")
print("Model files ready")
