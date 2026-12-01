"""Download the published model weights from the Hugging Face Hub into models/.

    python scripts/download_model.py
"""
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
REPO_ID = "kritik2430/gridlock-traffic-demand"

path = snapshot_download(repo_id=REPO_ID, local_dir=ROOT / "models", allow_patterns=["*.cbm", "*.json"])
print(f"Model files in {path}")
