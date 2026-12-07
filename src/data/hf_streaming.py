"""Selective Hugging Face remote access and streaming for MAESTRO.

Never hardcodes, prints, logs, or serializes credentials.
"""

from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path
from typing import Any

DEFAULT_REPO_ID = "aspire-osu/maestro-eeg-dataset"
PINNED_REVISION = "534710be3a1132a83774bb6a80b7bf3f69a6d511"


def resolve_hf_token(explicit_token: str | None = None) -> str | None:
    """Resolve Hugging Face token from argument, env var, or Kaggle Secrets.

    Returns None if no token is configured. Never logs or prints the token.
    """
    if explicit_token and explicit_token.strip():
        return explicit_token.strip()

    env_token = os.environ.get("HF_TOKEN", "").strip()
    if env_token:
        return env_token

    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        secret = UserSecretsClient().get_secret("HF_TOKEN")
        if secret and secret.strip():
            return secret.strip()
    except Exception:
        pass

    return None


def get_default_cache_dir(configured_dir: str | None = None) -> Path:
    """Return a cache directory outside the repository."""
    if configured_dir:
        path = Path(configured_dir)
    elif Path("/kaggle/working").exists():
        path = Path("/kaggle/working/maestro_cache")
    else:
        path = Path.home() / ".cache" / "gaze_aad_maestro"
    path.mkdir(parents=True, exist_ok=True)
    return path


def list_repo_files(
    repo_id: str = DEFAULT_REPO_ID,
    token: str | None = None,
) -> tuple[list[str], str | None]:
    """List all file paths and the dataset commit SHA in the HF dataset repo."""
    from huggingface_hub import HfApi

    tok = resolve_hf_token(token)
    api = HfApi(token=tok)
    info = api.dataset_info(repo_id=repo_id, token=tok)
    revision = getattr(info, "sha", None)
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset", token=tok)
    return sorted(files), revision


def download_hf_file(
    relative_path: str,
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | Path | None = None,
    token: str | None = None,
    revision: str | None = PINNED_REVISION,
) -> Path:
    """Selectively download a single file from HF into cache_dir at pinned revision."""
    from huggingface_hub import hf_hub_download

    tok = resolve_hf_token(token)
    cdir = get_default_cache_dir(str(cache_dir) if cache_dir else None)
    local_path = hf_hub_download(
        repo_id=repo_id,
        filename=relative_path,
        repo_type="dataset",
        revision=revision,
        cache_dir=str(cdir),
        token=tok,
    )
    return Path(local_path)


def stream_parquet_hf(
    relative_path: str,
    repo_id: str = DEFAULT_REPO_ID,
    token: str | None = None,
) -> Any:
    """Stream a Parquet file directly from Hugging Face via `datasets`."""
    from datasets import load_dataset

    tok = resolve_hf_token(token)
    uri = f"hf://datasets/{repo_id}/{relative_path}"
    return load_dataset(
        "parquet",
        data_files={"train": uri},
        split="train",
        streaming=True,
        token=tok,
    )


def categorize_hf_files(files: list[str]) -> dict[str, Any]:
    """Categorize HF repository file paths by modality/directory/extension."""
    categories: dict[str, list[str]] = defaultdict(list)
    extensions: dict[str, int] = defaultdict(int)

    for fpath in files:
        ext = Path(fpath).suffix.lower() or "<no_ext>"
        extensions[ext] += 1

        if fpath.startswith("data/eeg/"):
            categories["eeg"].append(fpath)
        elif fpath.startswith("data/gaze/"):
            categories["gaze"].append(fpath)
        elif fpath.startswith("data/imu/"):
            categories["imu"].append(fpath)
        elif fpath.startswith("media/audio/"):
            categories["audio"].append(fpath)
        elif fpath.startswith("media/video/"):
            categories["video"].append(fpath)
        elif fpath.startswith("media/timing/"):
            categories["timing"].append(fpath)
        elif fpath.startswith("metadata/"):
            categories["metadata"].append(fpath)
        elif fpath.startswith("splits/"):
            categories["splits"].append(fpath)
        else:
            categories["other"].append(fpath)

    return {
        "total_files": len(files),
        "category_counts": {k: len(v) for k, v in sorted(categories.items())},
        "extension_counts": dict(sorted(extensions.items())),
        "categories": dict(sorted(categories.items())),
    }
