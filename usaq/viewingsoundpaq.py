"""The photo AQ model and its scripts, from the Hugging Face repo xiaohaoy/ViewingSoundPAQ.

The repo (code + final model models/final/model_siglip_krr_pe.npz + street-view classifier) is downloaded once to
model.local_dir at one commit, which is written to <local_dir>/.hf_commit; later runs reuse that copy, so every city
and year uses the same code and model. Set model.update = true (or delete the folder) to fetch model.revision again.
A private repo needs a Hugging Face token: `hf auth login` once, or HF_TOKEN in the environment.
"""
from __future__ import annotations

from types import SimpleNamespace

from .common import resolve

MODEL_FILE = "models/final/model_siglip_krr_pe.npz"


def ensure_repo(cfg) -> SimpleNamespace:
    m = cfg["model"]
    local = resolve(m.get("local_dir", "models/ViewingSoundPAQ"))
    marker = local / ".hf_commit"
    if marker.exists() and (local / MODEL_FILE).exists() and not m.get("update", False):
        commit = marker.read_text(encoding="utf-8").strip()
    else:
        try:
            from huggingface_hub import HfApi, snapshot_download
        except ImportError as error:
            raise SystemExit("huggingface_hub is missing: pip install -r requirements.txt") from error
        commit = HfApi().model_info(m["hf_repo"], revision=m.get("revision", "main")).sha
        print(f"Downloading {m['hf_repo']} at {commit[:12]} -> {local}", flush=True)
        snapshot_download(repo_id=m["hf_repo"], revision=commit, local_dir=str(local))
        marker.write_text(commit + "\n", encoding="utf-8")
    return SimpleNamespace(dir=local, commit=commit, model=local / MODEL_FILE, hf_repo=m["hf_repo"])
