"""Selective single-trial Tobii gaze and pupillometry loader for MAESTRO Stage 3.8.

Reuses `src.synchronization.timing_parser.parse_timing_json` and
`src.data.hf_streaming.download_hf_file` so there is a single source of truth
for synchronization and pinned HF revision access.

Design guarantees:
- Schema-safe: never assumes every column exists in every Parquet file.
- Keeps `L_pupil` and `R_pupil` strictly separate before any downstream fusion.
- Missing-trial hygiene: missing files (e.g., `S02/eval_077`, `S02/eval_078`)
  return `has_gaze=False` with empty arrays rather than crashing.
- Supports both HuggingFace selective download and local directory roots
  (for offline caches and synthetic unit tests).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.hf_streaming import DEFAULT_REPO_ID, PINNED_REVISION, download_hf_file
from src.data.trial_loader import load_timing_json
from src.synchronization.timing_parser import TrialTimingInfo, parse_timing_json

STANDARD_GAZE_COLS: tuple[str, ...] = (
    "t",
    "gaze2d_x",
    "gaze2d_y",
    "gaze3d_x",
    "gaze3d_y",
    "gaze3d_z",
    "L_pupil",
    "R_pupil",
)


def _resolve_local_or_hf(
    rel_path: str,
    *,
    local_root: str | Path | None = None,
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | Path | None = None,
    token: str | None = None,
    revision: str | None = PINNED_REVISION,
) -> Path | None:
    if local_root is not None:
        p = Path(local_root) / rel_path
        return p if p.exists() else None
    return download_hf_file(
        rel_path,
        repo_id=repo_id,
        cache_dir=cache_dir,
        token=token,
        revision=revision,
    )


def _safe_col(df: pd.DataFrame, col: str, n: int) -> np.ndarray:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
    return np.full(n, np.nan, dtype=np.float64)


def load_gaze_trial(
    subject_id: str,
    trial_id: str,
    *,
    timing: TrialTimingInfo | None = None,
    local_root: str | Path | None = None,
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | Path | None = None,
    token: str | None = None,
    revision: str | None = PINNED_REVISION,
) -> dict[str, Any]:
    """Load a single MAESTRO gaze Parquet trial and align timestamps.

    Returns a dictionary containing:
      - `has_gaze`: bool
      - `subject_id`, `trial_id`, `relative_path`
      - `columns_present`: list[str]
      - `missing_standard_columns`: list[str]
      - `extra_columns`: list[str]
      - `t`: float64 (N,) raw Tobii timestamps
      - `t_rel`: float64 (N,) seconds relative to `anchor_unix` (official `gaze_trim_sec` aligned)
      - `t_rel_unix`: float64 (N,) `(tobii_recording_start_unix + t) - anchor_unix`
      - `gaze2d`: float64 (N, 2) `[gaze2d_x, gaze2d_y]`
      - `gaze3d`: float64 (N, 3) `[gaze3d_x, gaze3d_y, gaze3d_z]`
      - `L_pupil`: float64 (N,)
      - `R_pupil`: float64 (N,)
      - `timing`: TrialTimingInfo | None
      - `error`: str | None
    """
    rel_path = f"data/gaze/subject={subject_id}/trial={trial_id}.parquet"

    if timing is None:
        try:
            if local_root is not None:
                t_path = Path(local_root) / f"media/timing/subject={subject_id}/trial={trial_id}.json"
                if t_path.exists():
                    import json

                    timing = parse_timing_json(json.loads(t_path.read_text(encoding="utf-8")))
            else:
                timing = parse_timing_json(
                    load_timing_json(subject_id, trial_id, repo_id=repo_id, cache_dir=cache_dir)
                )
        except Exception:
            timing = None

    def _empty_result(err: str | None = None) -> dict[str, Any]:
        z0 = np.zeros(0, dtype=np.float64)
        return {
            "has_gaze": False,
            "subject_id": subject_id,
            "trial_id": trial_id,
            "relative_path": rel_path,
            "columns_present": [],
            "missing_standard_columns": list(STANDARD_GAZE_COLS),
            "extra_columns": [],
            "t": z0,
            "t_rel": z0,
            "t_rel_unix": z0,
            "gaze2d": np.zeros((0, 2), dtype=np.float64),
            "gaze3d": np.zeros((0, 3), dtype=np.float64),
            "L_pupil": z0,
            "R_pupil": z0,
            "timing": timing,
            "error": err,
        }

    try:
        local_path = _resolve_local_or_hf(
            rel_path,
            local_root=local_root,
            repo_id=repo_id,
            cache_dir=cache_dir,
            token=token,
            revision=revision,
        )
    except Exception as exc:
        return _empty_result(f"download_error: {type(exc).__name__}: {exc}")

    if local_path is None or not Path(local_path).exists():
        return _empty_result("missing_file")

    try:
        df = pd.read_parquet(local_path)
    except Exception as exc:
        return _empty_result(f"parquet_read_error: {type(exc).__name__}: {exc}")

    cols = list(df.columns)
    n = len(df)
    if n == 0 or "t" not in df.columns:
        return _empty_result("empty_or_missing_t")

    t_raw = pd.to_numeric(df["t"], errors="coerce").to_numpy(dtype=np.float64)
    if timing is not None and timing.gaze_trim_sec is not None:
        t_rel = t_raw - float(timing.gaze_trim_sec)
    else:
        t_rel = t_raw - float(t_raw[0]) if np.isfinite(t_raw[0]) else t_raw.copy()

    if timing is not None and timing.tobii_recording_start_unix is not None:
        t_rel_unix = (float(timing.tobii_recording_start_unix) + t_raw) - float(timing.anchor_unix)
    else:
        t_rel_unix = t_rel.copy()

    gaze2d = np.column_stack([
        _safe_col(df, "gaze2d_x", n),
        _safe_col(df, "gaze2d_y", n),
    ])
    gaze3d = np.column_stack([
        _safe_col(df, "gaze3d_x", n),
        _safe_col(df, "gaze3d_y", n),
        _safe_col(df, "gaze3d_z", n),
    ])
    l_pupil = _safe_col(df, "L_pupil", n)
    r_pupil = _safe_col(df, "R_pupil", n)

    missing_std = [c for c in STANDARD_GAZE_COLS if c not in cols]
    extra_cols = [c for c in cols if c not in STANDARD_GAZE_COLS]

    return {
        "has_gaze": True,
        "subject_id": subject_id,
        "trial_id": trial_id,
        "relative_path": rel_path,
        "columns_present": cols,
        "missing_standard_columns": missing_std,
        "extra_columns": extra_cols,
        "t": t_raw,
        "t_rel": t_rel,
        "t_rel_unix": t_rel_unix,
        "gaze2d": gaze2d,
        "gaze3d": gaze3d,
        "L_pupil": l_pupil,
        "R_pupil": r_pupil,
        "timing": timing,
        "error": None,
    }
