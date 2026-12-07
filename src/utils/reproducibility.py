"""Reproducibility metadata and deterministic seeding helpers."""

from __future__ import annotations

import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any

import numpy as np


def set_seed(seed: int) -> None:
    """Set Python and NumPy RNG seeds (and PyTorch if available)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_git_commit(repo_dir: str | None = None) -> str:
    """Return current HEAD commit hash or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def collect_environment_metadata(repo_dir: str | None = None) -> dict[str, Any]:
    """Collect non-sensitive runtime metadata for audit reports."""
    meta: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(repo_dir),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for pkg in ("numpy", "pandas", "scipy", "pyarrow", "huggingface_hub", "datasets"):
        try:
            mod = __import__(pkg)
            meta[f"{pkg}_version"] = getattr(mod, "__version__", "installed")
        except ImportError:
            meta[f"{pkg}_version"] = "not_installed"
    return meta
