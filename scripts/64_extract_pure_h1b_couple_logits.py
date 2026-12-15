#!/usr/bin/env python
"""Stage 1: pure (spatial-head-free) H1b `couple_logits` extraction + sign/missingness audits.

* Loads frozen 5-fold H1b checkpoints ``<ckpt_root>/h1b_s{seed}/fold_{00..04}.pt`` (external Kaggle
  artifacts) and re-forwards with ``include_spatial_head=False`` through
  ``RefCAADModel.forward_candidate_coupling(eeg, audio)`` so that ``spatial_heads["eeg"]`` contributes
  exactly zero.  Extracts logits for ``calibration_16`` and ``outer_test_20`` of each fold.
* FAIL-CLOSED: if any checkpoint is missing the script writes a diagnostic JSON and exits with code 2.
  It NEVER falls back to ``worker_h1b_s*.npz::te_real`` (those logits are ``couple + spatial`` summed,
  i.e. contaminated by the speaker-position head).
* ``--synthetic-smoke`` exercises the whole path with random-init models on random tensors (local test only;
  outputs are flagged ``synthetic=True`` and carry no scientific meaning).
* Provides ``verify_axis_signs`` (gyro_axis_sign / gaze3d sign verdict) and ``missingness_audit``
  (GEMINI.md §3).  This script does not modify ``src/``; sign fixes are reported for ``@stage2-core``.

Inputs for a real run
---------------------
``--data-npz``  keys: ``eeg (N,T,C)``, ``audio (N,K,T[,F])`` in CANONICAL speaker order, ``att_idxs (N,)``;
                optional: ``subject``, ``trial_ids``, ``win_pos``, ``has_gaze_w``, ``has_imu``.
``--manifest``  JSON of the Stage 3.6 split manifest (``folds[*].calibration_gidx / outer_test_gidx``).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.ref_c_aad import RefCAADModel  # noqa: E402
from src.preprocessing.candidate_relative_geometry import (  # noqa: E402
    MAESTRO_SPEAKER_AZIMUTH_DEG,
    azimuth_deg_to_head_unit_vec,
)

logger = logging.getLogger("stage1_extract")

DEFAULT_SEEDS: tuple[int, ...] = (42, 100, 2026)
N_FOLDS = 5
EXIT_OK = 0
EXIT_MISSING_ARTIFACT = 2
EXIT_BAD_INPUT = 3


# ---------------------------------------------------------------------------------------------
# Checkpoint discovery (fail-closed)
# ---------------------------------------------------------------------------------------------
def expected_checkpoint_paths(
    ckpt_root: Path, seeds: Sequence[int] = DEFAULT_SEEDS, n_folds: int = N_FOLDS
) -> dict[tuple[int, int], Path]:
    return {
        (int(s), f): Path(ckpt_root) / f"h1b_s{int(s)}" / f"fold_{f:02d}.pt"
        for s in seeds
        for f in range(n_folds)
    }


def check_checkpoints(
    ckpt_root: Path | None, seeds: Sequence[int] = DEFAULT_SEEDS, n_folds: int = N_FOLDS
) -> dict[str, Any]:
    """Return a diagnostic report; ``ok`` is True only if every expected checkpoint exists."""
    if ckpt_root is None:
        paths: dict[tuple[int, int], Path] = {}
        missing = [f"h1b_s{s}/fold_{f:02d}.pt" for s in seeds for f in range(n_folds)]
        return {
            "ok": False,
            "ckpt_root": None,
            "n_expected": len(missing),
            "n_missing": len(missing),
            "missing": missing,
            "reason": "no --ckpt-root given",
            "paths": paths,
        }
    paths = expected_checkpoint_paths(ckpt_root, seeds, n_folds)
    missing = [str(p) for p in paths.values() if not p.is_file()]
    return {
        "ok": not missing,
        "ckpt_root": str(ckpt_root),
        "n_expected": len(paths),
        "n_missing": len(missing),
        "missing": missing,
        "reason": "" if not missing else "external Kaggle H1b checkpoints not found",
        "paths": paths,
    }


def write_missing_report(report: dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    body = {k: v for k, v in report.items() if k != "paths"}
    body["status"] = "BLOCKED_MISSING_ARTIFACT"
    body["fallback_policy"] = (
        "worker_h1b_s*.npz te_real is couple+spatial summed logits (contaminated); never used as a substitute."
    )
    p = out_dir / "stage1_missing_artifact_report.json"
    p.write_text(json.dumps(body, indent=2), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------------------------
# Model loading + pure coupling forward
# ---------------------------------------------------------------------------------------------
def build_h1b_model(
    n_eeg_ch: int = 6, n_segments: int = 5, audio_n_bands: int = 8, **kw: Any
) -> RefCAADModel:
    """Architecture used by scripts/54 ``train_eval_h1b_seed`` (group norm, ref_c backbone)."""
    return RefCAADModel(
        n_eeg_ch=n_eeg_ch,
        norm_mode="group",
        eeg_backbone="ref_c",
        n_segments=n_segments,
        audio_n_bands=audio_n_bands,
        **kw,
    )


def load_h1b_state(model: RefCAADModel, ckpt_path: Path, device: torch.device) -> None:
    obj = torch.load(str(ckpt_path), map_location=device)
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in obj and isinstance(obj[key], dict):
                obj = obj[key]
                break
    model.load_state_dict(obj)


@torch.no_grad()
def extract_pure_couple_logits(
    model: RefCAADModel,
    eeg: np.ndarray,
    audio: np.ndarray,
    *,
    batch_size: int = 256,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """Pure EEG-audio coupling logits ``(N, K)`` in the speaker order of ``audio``.

    ``audio`` is ``(N, K, T)`` or ``(N, K, T, F)``.  Uses ``forward_candidate_coupling`` so the
    speaker-position head is never evaluated.
    """
    model.eval()
    n, k = audio.shape[0], audio.shape[1]
    out = np.zeros((n, k), dtype=np.float64)
    for s0 in range(0, n, batch_size):
        s1 = min(s0 + batch_size, n)
        e = torch.from_numpy(np.ascontiguousarray(eeg[s0:s1])).float().to(device)
        cands = [torch.from_numpy(np.ascontiguousarray(audio[s0:s1, j])).float().to(device) for j in range(k)]
        lg = model.forward_candidate_coupling(e, cands)
        out[s0:s1] = lg.detach().cpu().numpy().astype(np.float64)
    return out


# ---------------------------------------------------------------------------------------------
# Missingness audit (GEMINI.md §3: file presence != window validity)
# ---------------------------------------------------------------------------------------------
MISSINGNESS_DIMENSIONS: tuple[str, ...] = ("subject", "trial", "window_index", "attended_speaker", "split")
MISSINGNESS_ROW_FIELDS: tuple[str, ...] = (
    "key", "n_windows", "n_gaze", "n_imu", "n_both", "n_neither",
    "frac_gaze", "frac_imu", "frac_both", "frac_neither",
)


def _rows_for(keys: np.ndarray, gaze: np.ndarray, imu: np.ndarray) -> list[dict[str, Any]]:
    rows = []
    for key in sorted(set(keys.tolist()), key=lambda x: (str(type(x)), x)):
        m = keys == key
        n = int(m.sum())
        g, i = gaze[m], imu[m]
        both, neither = int((g & i).sum()), int((~g & ~i).sum())
        rows.append({
            "key": key if isinstance(key, str) else int(key) if np.issubdtype(type(key), np.integer) else key,
            "n_windows": n,
            "n_gaze": int(g.sum()), "n_imu": int(i.sum()), "n_both": both, "n_neither": neither,
            "frac_gaze": float(g.mean()), "frac_imu": float(i.mean()),
            "frac_both": both / n, "frac_neither": neither / n,
        })
    return rows


def missingness_audit(
    has_gaze_w: np.ndarray,
    has_imu: np.ndarray,
    *,
    subject: np.ndarray,
    trial: np.ndarray,
    window_index: np.ndarray,
    attended_speaker: np.ndarray,
    split: np.ndarray | None = None,
) -> dict[str, Any]:
    """Stratified window-validity audit.  Returns ``{"overall": {...}, "by_<dim>": [rows...]}``.

    ``split`` may contain one label per window (e.g. 'calibration_16' / 'outer_test_20' / 'train').
    """
    g = np.asarray(has_gaze_w).astype(bool)
    i = np.asarray(has_imu).astype(bool)
    n = len(g)
    dims = {
        "subject": subject, "trial": trial, "window_index": window_index,
        "attended_speaker": attended_speaker, "split": split,
    }
    for name, arr in dims.items():
        if arr is not None and len(arr) != n:
            raise ValueError(f"missingness_audit: '{name}' length {len(arr)} != {n}")
    if len(i) != n:
        raise ValueError(f"missingness_audit: has_imu length {len(i)} != {n}")
    res: dict[str, Any] = {
        "overall": _rows_for(np.zeros(n, dtype=np.int64), g, i)[0] if n else {},
        "dimensions": [d for d, a in dims.items() if a is not None],
    }
    res["overall"]["key"] = "all"
    for name, arr in dims.items():
        if arr is not None:
            res[f"by_{name}"] = _rows_for(np.asarray(arr), g, i)
    return res


# ---------------------------------------------------------------------------------------------
# Gyro / gaze axis-sign verification
# ---------------------------------------------------------------------------------------------
def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def verify_axis_signs(
    omega: np.ndarray,
    gaze: np.ndarray,
    att_idx: np.ndarray,
    *,
    valid: np.ndarray | None = None,
    speaker_az_deg: Sequence[float] = MAESTRO_SPEAKER_AZIMUTH_DEG,
    min_rate_rad_s: float = 0.2,
    min_windows: int = 30,
    margin: float = 0.1,
) -> dict[str, Any]:
    """Empirically pick the sign convention for (gyro y axis, gaze3d x, gaze3d z).

    ``omega (N,T,3)`` rad/s as currently fed to ``compute_candidate_relative_features``,
    ``gaze (N,T,3)`` headset-frame gaze3d (x,y,z), ``att_idx (N,)`` attended MAESTRO speaker index.
    For each hypothesis (s_gy, s_gx, s_gz) in {+-1}^3 the statistic is the mean over valid samples of
    ``dot(omega', cross(g', d_att))`` (normalized by |omega'||cross|) restricted to samples with
    ``|omega_y| >= min_rate`` (an active head turn), where ``omega' = (gx, s_gy*gy, gz)`` and
    ``g' = (s_gx*x, y, s_gz*z)``.  Correct convention => attended statistic is positive (rightward turns toward
    a right-side attended speaker, leftward toward left) AND exceeds the statistic for non-attended speakers.
    The reported verdict is advisory: ``inconclusive`` unless the best hypothesis beats the runner-up by
    ``margin`` with at least ``min_windows`` active-turn windows.
    """
    omega = np.asarray(omega, dtype=np.float64)
    gaze = np.asarray(gaze, dtype=np.float64)
    att = np.asarray(att_idx, dtype=np.int64)
    n, t, _ = omega.shape
    valid = np.ones((n, t), dtype=bool) if valid is None else np.asarray(valid).astype(bool)
    d_all = azimuth_deg_to_head_unit_vec(np.asarray(speaker_az_deg, dtype=np.float32)).astype(np.float64)  # (K,3)
    k = d_all.shape[0]
    active = valid & (np.abs(omega[..., 1]) >= min_rate_rad_s)
    n_active_windows = int(active.any(axis=1).sum())

    # Identifiability: the statistic only sees the y-component of cross(g, d), so flipping (gy, gx, gz) jointly
    # is indistinguishable.  Break the tie with a physical prior: gaze3d_z must point forward (> 0 on average).
    mean_gz = float(np.mean(gaze[..., 2][valid])) if valid.any() else 0.0
    results = []
    for s_gy in (1.0, -1.0):
        for s_gx in (1.0, -1.0):
            for s_gz in (1.0, -1.0):
                om = omega * np.array([1.0, s_gy, 1.0])
                g = _unit(gaze * np.array([s_gx, 1.0, s_gz]))
                stats = np.zeros(k)
                for j in range(k):
                    cr = np.cross(g, d_all[j][None, None, :])
                    dot = (om * cr).sum(-1)
                    denom = np.maximum(np.linalg.norm(om, axis=-1) * np.linalg.norm(cr, axis=-1), 1e-9)
                    stats[j] = float(np.mean((dot / denom)[active])) if active.any() else 0.0
                # per-window attended vs non-attended
                att_stat, oth_stat = [], []
                for w in range(n):
                    m = active[w]
                    if not m.any():
                        continue
                    vals = []
                    for j in range(k):
                        cr = np.cross(g[w][m], d_all[j][None, :])
                        dot = (om[w][m] * cr).sum(-1)
                        den = np.maximum(np.linalg.norm(om[w][m], axis=-1) * np.linalg.norm(cr, axis=-1), 1e-9)
                        vals.append(float(np.mean(dot / den)))
                    att_stat.append(vals[att[w]])
                    oth_stat.append(float(np.mean([v for j, v in enumerate(vals) if j != att[w]])))
                a_m = float(np.mean(att_stat)) if att_stat else 0.0
                o_m = float(np.mean(oth_stat)) if oth_stat else 0.0
                results.append({
                    "gyro_y_sign": int(s_gy), "gaze_x_sign": int(s_gx), "gaze_z_sign": int(s_gz),
                    "forward_prior_ok": bool(s_gz * mean_gz > 0),
                    "attended_mean_cos": a_m, "nonattended_mean_cos": o_m,
                    "attended_minus_nonattended": a_m - o_m,
                    "frac_attended_positive": float(np.mean(np.asarray(att_stat) > 0)) if att_stat else 0.0,
                })
    ranked = sorted([r for r in results if r["forward_prior_ok"]], key=lambda r: r["attended_minus_nonattended"], reverse=True)
    best = ranked[0]
    tol = 1e-6
    best_s = best["attended_minus_nonattended"]
    # hypotheses tied with the best one are unidentifiable axes (e.g. gaze x when gaze is frontal)
    tied = [r for r in ranked if best_s - r["attended_minus_nonattended"] <= tol]
    others = [r for r in ranked if best_s - r["attended_minus_nonattended"] > tol]
    gap = best_s - others[0]["attended_minus_nonattended"] if others else 0.0
    conclusive = n_active_windows >= min_windows and gap >= margin
    current = next(r for r in results if r["gyro_y_sign"] == 1 and r["gaze_x_sign"] == 1 and r["gaze_z_sign"] == 1)
    current_tied = any(r is current for r in tied)
    if not conclusive:
        verdict = "inconclusive"
    elif current_tied:
        verdict = "current_convention_confirmed"
    else:
        verdict = "sign_fix_needed"
    return {
        "verdict": verdict,
        "n_active_turn_windows": n_active_windows,
        "mean_gaze_z": mean_gz,
        "gaze_z_forward_prior": "gaze3d_z must be >0 on average when looking at the scene; used to break the joint (gy,gx,gz) sign degeneracy",
        "best_hypothesis": {k_: best[k_] for k_ in ("gyro_y_sign", "gaze_x_sign", "gaze_z_sign")},
        "best_margin_over_runner_up": float(gap),
        "n_tied_with_best": len(tied),
        "current_convention": current,
        "all_hypotheses": ranked,
        "gyro_axis_sign": (
            "+gy" if all(r["gyro_y_sign"] > 0 for r in tied)
            else "-gy" if all(r["gyro_y_sign"] < 0 for r in tied) else "ambiguous"
        ),
        "handoff": (
            "NONE: src/preprocessing/candidate_relative_geometry.py is consistent with the data."
            if verdict == "current_convention_confirmed"
            else "No code change recommended from this run (inconclusive evidence)."
            if verdict == "inconclusive"
            else "@stage2-core: flip sign(s) listed in best_hypothesis (apply to gyro_y before the "
                 "dot(omega, cross(g, d_k)) projection and/or to gaze3d x/z) in "
                 "src/preprocessing/candidate_relative_geometry.py callers."
        ),
        "caveat": "Oracle-DOA geometric proxy (fixed MAESTRO azimuths), not a microphone-array DOA estimate.",
    }


def make_synthetic_turn_data(
    n_win: int = 120, t_len: int = 64, fs: float = 32.0, gyro_y_sign: float = 1.0, seed: int = 0,
    az_deg: Sequence[float] = MAESTRO_SPEAKER_AZIMUTH_DEG,
) -> dict[str, np.ndarray]:
    """Synthetic turn onsets in a x=right, y=down, z=forward headset frame.

    Gaze starts frontal and the head yaws toward the attended speaker; a physically correct gyro has
    omega_y > 0 for a rightward (clockwise from above) turn.  ``gyro_y_sign=-1`` emulates a flipped sensor axis.
    """
    rng = np.random.default_rng(seed)
    az = np.asarray(az_deg, dtype=np.float64)
    att = rng.integers(0, len(az), size=n_win)
    omega = rng.normal(0, 0.02, size=(n_win, t_len, 3))
    gaze = np.zeros((n_win, t_len, 3))
    for w in range(n_win):
        a = np.deg2rad(az[att[w]])
        rate = a / (t_len / fs * 0.5)  # reach target in half the window
        ramp = np.arange(t_len) < t_len // 2
        omega[w, :, 1] += np.where(ramp, rate, 0.0) * gyro_y_sign
        theta = np.minimum(np.arange(t_len) / (t_len // 2), 1.0) * a
        # gaze in head frame is the target direction rotated toward it as the head turns => stays near target
        # gaze lags the head turn (40% of target azimuth), so cross(g, d_att) != 0 during the turn
        ga = 0.4 * a
        gaze[w] = np.stack([np.sin(ga) * np.ones(t_len), np.zeros(t_len), np.cos(ga) * np.ones(t_len)], -1)
        gaze[w] += rng.normal(0, 0.01, size=(t_len, 3))
        del theta
    return {"omega": omega, "gaze": gaze, "att_idx": att, "valid": np.ones((n_win, t_len), dtype=bool)}


# ---------------------------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------------------------
def _fold_indices(manifest: dict[str, Any]) -> list[dict[str, np.ndarray]]:
    out = []
    for mf in manifest["folds"]:
        out.append({
            "fold": int(mf["fold"]),
            "calibration": np.asarray(mf["calibration_gidx"], dtype=np.int64),
            "outer_test": np.asarray(mf["outer_test_gidx"], dtype=np.int64),
        })
    return out


def run_extraction(
    *,
    eeg: np.ndarray,
    audio: np.ndarray,
    folds: list[dict[str, np.ndarray]],
    seeds: Sequence[int],
    model_factory,
    ckpt_loader,
    out_dir: Path,
    device: torch.device | str = "cpu",
    batch_size: int = 256,
    synthetic: bool = False,
) -> dict[str, Path]:
    """For each seed/fold: calibration + outer-test pure couple logits, canonical order ``(N_total, K)``.

    ``te_couple`` is filled only on each fold's outer-test windows; ``cal_couple_f{f}``/``cal_gidx_f{f}``
    mirror the layout of ``worker_h1b_s*.npz`` but contain PURE coupling logits.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    n_total, k = audio.shape[0], audio.shape[1]
    written: dict[str, Path] = {}
    for seed in seeds:
        te = np.full((n_total, k), np.nan, dtype=np.float64)
        save: dict[str, Any] = {"seed": np.array(int(seed)), "synthetic": np.array(bool(synthetic)),
                                "include_spatial_head": np.array(False)}
        for fd in folds:
            f = fd["fold"]
            model = model_factory().to(device)
            ckpt_loader(model, int(seed), f)
            cal_i, te_i = fd["calibration"], fd["outer_test"]
            cal_lg = extract_pure_couple_logits(model, eeg[cal_i], audio[cal_i], batch_size=batch_size, device=device)
            te[te_i] = extract_pure_couple_logits(model, eeg[te_i], audio[te_i], batch_size=batch_size, device=device)
            save[f"cal_couple_f{f}"] = cal_lg
            save[f"cal_gidx_f{f}"] = cal_i
        save["te_couple"] = te
        p = out_dir / f"pure_couple_h1b_s{int(seed)}.npz"
        np.savez_compressed(p, **save)
        written[f"s{int(seed)}"] = p
        logger.info("seed %d -> %s", seed, p)
    return written


def _synthetic_inputs(n: int = 40, t: int = 256, c: int = 6, k: int = 4, f: int = 2, seed: int = 0):
    rng = np.random.default_rng(seed)
    eeg = rng.normal(size=(n, t, c)).astype(np.float32)
    audio = np.abs(rng.normal(size=(n, k, t, f))).astype(np.float32)
    att = rng.integers(0, k, size=n)
    idx = np.arange(n)
    folds = [
        {"fold": fi, "calibration": idx[(idx % N_FOLDS) == (fi + 1) % N_FOLDS],
         "outer_test": idx[(idx % N_FOLDS) == fi]}
        for fi in range(N_FOLDS)
    ]
    return eeg, audio, att, folds


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt-root", type=Path, default=None, help="dir containing h1b_s{seed}/fold_XX.pt")
    ap.add_argument("--data-npz", type=Path, default=None)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "stage1_pure_couple")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n-eeg-ch", type=int, default=6)
    ap.add_argument("--sign-npz", type=Path, default=None,
                    help="npz with omega (N,T,3) rad/s, gaze (N,T,3), att_idx (N,), optional valid (N,T)")
    ap.add_argument("--synthetic-smoke", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.sign_npz is not None:
        z = np.load(args.sign_npz)
        rep = verify_axis_signs(z["omega"], z["gaze"], z["att_idx"], valid=z["valid"] if "valid" in z else None)
        (args.out_dir / "stage1_axis_sign_verdict.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        logger.info("axis-sign verdict: %s (gyro %s)", rep["verdict"], rep["gyro_axis_sign"])

    if args.synthetic_smoke:
        eeg, audio, att, folds = _synthetic_inputs()
        seeds = args.seeds[:1]
        factory = lambda: build_h1b_model(n_eeg_ch=eeg.shape[2], n_segments=1, audio_n_bands=audio.shape[3])  # noqa: E731

        def loader(model, seed, fold):  # random-init stands in for checkpoints in smoke mode
            torch.manual_seed(seed * 100 + fold)
            for p in model.parameters():
                p.data.add_(0.01 * torch.randn_like(p))

        run_extraction(eeg=eeg, audio=audio, folds=folds, seeds=seeds, model_factory=factory,
                       ckpt_loader=loader, out_dir=args.out_dir, device="cpu", synthetic=True)
        return EXIT_OK

    report = check_checkpoints(args.ckpt_root, args.seeds)
    if not report["ok"]:
        p = write_missing_report(report, args.out_dir)
        logger.error("BLOCKED: %d/%d H1b checkpoints missing (root=%s). Report: %s. "
                     "Refusing to fall back to contaminated worker_h1b_s*.npz te_real.",
                     report["n_missing"], report["n_expected"], report["ckpt_root"], p)
        return EXIT_MISSING_ARTIFACT
    if args.data_npz is None or args.manifest is None:
        logger.error("--data-npz and --manifest are required for a real extraction run")
        return EXIT_BAD_INPUT

    z = np.load(args.data_npz)
    folds = _fold_indices(json.loads(args.manifest.read_text(encoding="utf-8")))
    device = torch.device(args.device)
    paths = report["paths"]

    def loader(model, seed, fold):
        load_h1b_state(model, paths[(seed, fold)], device)

    audio = z["audio"]
    if audio.ndim == 3:
        audio = audio[..., None]
    n_bands = int(audio.shape[3])
    run_extraction(
        eeg=z["eeg"], audio=audio, folds=folds, seeds=args.seeds,
        model_factory=lambda: build_h1b_model(n_eeg_ch=args.n_eeg_ch, audio_n_bands=n_bands),
        ckpt_loader=loader, out_dir=args.out_dir, device=device, batch_size=args.batch_size,
    )
    if "has_gaze_w" in z and "has_imu" in z:
        n = len(z["has_gaze_w"])
        zeros = np.zeros(n, dtype=np.int64)
        split = np.full(n, "other", dtype=object)
        for fd in folds:
            split[fd["calibration"]] = "calibration_16"
            split[fd["outer_test"]] = "outer_test_20"
        aud = missingness_audit(
            z["has_gaze_w"], z["has_imu"],
            subject=z["subject"] if "subject" in z else zeros,
            trial=z["trial_ids"] if "trial_ids" in z else zeros,
            window_index=z["win_pos"] if "win_pos" in z else zeros,
            attended_speaker=z["att_idxs"] if "att_idxs" in z else zeros,
            split=split.astype(str),
        )
        (args.out_dir / "stage1_missingness_audit.json").write_text(json.dumps(aud, indent=2), encoding="utf-8")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
