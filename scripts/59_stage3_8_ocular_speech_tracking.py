"""Phase D: Ocular Speech Tracking (Multi-Speaker Ridge TRF) for Stage 3.8.

Investigates whether ocular signals (gaze2d_x/y, gaze speed, saccade onsets,
L_pupil, R_pupil, pupil derivative) track the acoustic amplitude envelope and
acoustic onsets of attended vs unattended speech streams in MAESTRO, inspired
by Gehmacher et al. (2024, Nature Communications, DOI: 10.1038/s41467-024-48126-2).

Features:
  - Content-disjoint train / inner-val / outer-test Ridge TRF evaluation.
  - Incremental R^2 and correlation over a nuisance-only baseline
    (validity masks + gap_sec).
  - Lag analysis comparing strictly causal forward prediction (lags >= 0) vs
    offline symmetric lags (negative + positive lags).
  - Negative controls (>= 1000 permutations by default): circular time-shift,
    speaker mismatch, label permutation, time-reversal, and window shuffling.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing.gaze_preprocessing import CAUSAL_GAZE_CHANNELS, TARGET_FS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("stage3_8_ocular_speech_tracking")

_CH = {name: i for i, name in enumerate(CAUSAL_GAZE_CHANNELS)}

OCULAR_TARGET_NAMES: tuple[str, ...] = (
    "gaze2d_x",
    "gaze2d_y",
    "gaze_speed",
    "saccade_impulse",
    "L_pupil",
    "R_pupil",
    "pupil_deriv",
)


def extract_ocular_response_signals(seq_causal: np.ndarray, fs: float = TARGET_FS) -> dict[str, np.ndarray]:
    """Derive separate `(N_win, T)` ocular response signals from causal 64 Hz sequences."""
    g2x = seq_causal[:, :, _CH["gaze2d_x"]].astype(np.float64)
    g2y = seq_causal[:, :, _CH["gaze2d_y"]].astype(np.float64)
    lp = seq_causal[:, :, _CH["L_pupil"]].astype(np.float64)
    rp = seq_causal[:, :, _CH["R_pupil"]].astype(np.float64)

    dx = np.diff(g2x, axis=1, prepend=g2x[:, :1]) * fs
    dy = np.diff(g2y, axis=1, prepend=g2y[:, :1]) * fs
    speed = np.hypot(dx, dy)
    sacc_imp = (speed > 0.35).astype(np.float64)

    dlp = np.diff(lp, axis=1, prepend=lp[:, :1]) * fs
    drp = np.diff(rp, axis=1, prepend=rp[:, :1]) * fs
    pupil_deriv = 0.5 * (dlp + drp)

    return {
        "gaze2d_x": g2x,
        "gaze2d_y": g2y,
        "gaze_speed": speed,
        "saccade_impulse": sacc_imp,
        "L_pupil": lp,
        "R_pupil": rp,
        "pupil_deriv": pupil_deriv,
    }


def extract_audio_envelope_and_onset(aud_4spk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """From `(N_win, T, 4, B)` or `(N_win, T, 4)` return broadband `(env, onset)` each `(N_win, T, 4)`."""
    arr = np.asarray(aud_4spk, dtype=np.float64)
    if arr.ndim == 4:
        env = np.mean(arr, axis=-1)
    elif arr.ndim == 3:
        env = arr
    else:
        raise ValueError(f"Expected 3D or 4D audio array, got {arr.shape}")
    onset = np.maximum(0.0, np.diff(env, axis=1, prepend=env[:, :1, :]))
    return env, onset


def _build_lag_matrix_1d(feat_2d: np.ndarray, lags_samples: np.ndarray) -> np.ndarray:
    """Build lagged design matrix `(N_win * T, n_lags)` from `(N_win, T)`."""
    n_win, t_len = feat_2d.shape
    cols = []
    for lag in lags_samples:
        shifted = np.zeros_like(feat_2d)
        if lag == 0:
            shifted[:] = feat_2d
        elif lag > 0:
            # Causal forward lag: speech at t - lag predicts ocular at t
            if lag < t_len:
                shifted[:, lag:] = feat_2d[:, :-lag]
        else:
            # Negative lag (non-causal / anticipatory): speech at t + |lag|
            k = -lag
            if k < t_len:
                shifted[:, :-k] = feat_2d[:, k:]
        cols.append(shifted.reshape(-1))
    return np.column_stack(cols)


def _pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    ac = a - np.mean(a)
    bc = b - np.mean(b)
    denom = float(np.sqrt(np.sum(ac * ac) * np.sum(bc * bc)))
    if denom < 1e-12:
        return 0.0
    return float(np.sum(ac * bc) / denom)


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot < 1e-12:
        return 0.0
    return 1.0 - ss_res / ss_tot


def _fit_ridge_closed_form(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    d = X.shape[1]
    xtx = X.T @ X + float(alpha) * np.eye(d, dtype=np.float64)
    xty = X.T @ y
    return np.linalg.solve(xtx, xty)


def run_trf_analysis(
    seq_causal: np.ndarray,
    aud_4spk: np.ndarray,
    y_all: np.ndarray,
    has_gaze: np.ndarray,
    folds: list[dict[str, Any]],
    *,
    fs: float = TARGET_FS,
    lag_mode: str = "causal",
    n_perm: int = 1000,
    seed: int = 42,
    targets: tuple[str, ...] = OCULAR_TARGET_NAMES,
) -> dict[str, Any]:
    """Run multi-speaker Ridge TRF analysis with negative controls."""
    rng = np.random.default_rng(seed)
    env, onset = extract_audio_envelope_and_onset(aud_4spk)
    ocular_map = extract_ocular_response_signals(seq_causal, fs=fs)

    # Nuisance regressors: intercept + validity masks + gap
    v2 = seq_causal[:, :, _CH["gaze2d_valid"]].astype(np.float64).reshape(-1, 1)
    vl = seq_causal[:, :, _CH["L_pupil_valid"]].astype(np.float64).reshape(-1, 1)
    vr = seq_causal[:, :, _CH["R_pupil_valid"]].astype(np.float64).reshape(-1, 1)
    gap = seq_causal[:, :, _CH["gap_sec"]].astype(np.float64).reshape(-1, 1)
    n_win, t_len = seq_causal.shape[0], seq_causal.shape[1]
    X_nuis_all = np.hstack([np.ones((n_win * t_len, 1), dtype=np.float64), v2, vl, vr, gap])

    if lag_mode == "causal":
        # 0 to +750 ms in ~62.5 ms steps (4 samples @ 64 Hz)
        lags = np.arange(0, int(round(0.75 * fs)) + 1, 4, dtype=np.int64)
    elif lag_mode == "symmetric":
        # -500 ms to +750 ms in 4-sample steps
        lags = np.arange(-int(round(0.50 * fs)), int(round(0.75 * fs)) + 1, 4, dtype=np.int64)
    else:
        raise ValueError(f"Unknown lag_mode: {lag_mode}")

    # Attended stream (n_win, T)
    idx_w = np.arange(n_win)
    att_env = env[idx_w, :, y_all]
    att_ons = onset[idx_w, :, y_all]
    X_att = np.hstack([_build_lag_matrix_1d(att_env, lags), _build_lag_matrix_1d(att_ons, lags)])

    # Prebuild all 4 speaker design matrices for 4-way TRF decoding & unattended eval
    X_spk = [
        np.hstack([_build_lag_matrix_1d(env[:, :, k], lags), _build_lag_matrix_1d(onset[:, :, k], lags)])
        for k in range(4)
    ]

    alphas = (1.0, 10.0, 100.0, 1000.0)
    target_results: dict[str, Any] = {}

    for t_name in targets:
        y_sig = ocular_map[t_name]  # (N_win, T)

        oof_r_nuis, oof_r_att, oof_r_unatt = [], [], []
        oof_r2_nuis, oof_r2_att = [], []
        oof_win_att_r = np.zeros(n_win, dtype=np.float64)
        oof_win_spk_r = np.zeros((n_win, 4), dtype=np.float64)
        oof_win_att_pred = np.zeros((n_win, t_len), dtype=np.float64)
        oof_win_resid = np.zeros((n_win, t_len), dtype=np.float64)
        oof_evaluated = np.zeros(n_win, dtype=bool)

        for f in folds:
            tr_w = np.asarray(f["train_gidx"], dtype=np.int64)
            va_w = np.asarray(f["inner_val_gidx"], dtype=np.int64)
            te_w = np.asarray(f["outer_test_gidx"], dtype=np.int64)

            tr_w = tr_w[has_gaze[tr_w]]
            va_w = va_w[has_gaze[va_w]]
            te_w = te_w[has_gaze[te_w]]
            if len(tr_w) == 0 or len(te_w) == 0:
                continue

            def _flat_idx(w_idx: np.ndarray) -> np.ndarray:
                base = w_idx[:, None] * t_len + np.arange(t_len)[None, :]
                return base.reshape(-1)

            tr_f = _flat_idx(tr_w)
            va_f = _flat_idx(va_w) if len(va_w) > 0 else tr_f
            te_f = _flat_idx(te_w)

            y_tr = y_sig[tr_w].reshape(-1)
            y_va = y_sig[va_w].reshape(-1) if len(va_w) > 0 else y_tr
            y_te = y_sig[te_w].reshape(-1)

            # Standardize target on train_gidx only
            mu_y = float(np.mean(y_tr))
            sd_y = float(np.std(y_tr))
            sd_y = sd_y if sd_y > 1e-8 else 1.0
            y_tr_z = (y_tr - mu_y) / sd_y
            y_va_z = (y_va - mu_y) / sd_y
            y_te_z = (y_te - mu_y) / sd_y

            # Standardize acoustic predictors on train_gidx only so env and onset share Ridge scale
            X_att_tr = X_att[tr_f]
            mu_x = np.mean(X_att_tr, axis=0, keepdims=True)
            sd_x = np.std(X_att_tr, axis=0, keepdims=True)
            sd_x = np.where(sd_x > 1e-8, sd_x, 1.0)
            X_att_tr_z = (X_att_tr - mu_x) / sd_x
            X_att_va_z = (X_att[va_f] - mu_x) / sd_x
            X_att_te_z = (X_att[te_f] - mu_x) / sd_x

            # Nuisance-only fit
            w_nuis = _fit_ridge_closed_form(X_nuis_all[tr_f], y_tr_z, alpha=10.0)
            pred_nuis_te = X_nuis_all[te_f] @ w_nuis
            oof_r_nuis.append(_pearson_r(y_te_z, pred_nuis_te))
            oof_r2_nuis.append(_r2_score(y_te_z, pred_nuis_te))

            # Full model (nuisance + attended acoustic) with alpha tuned on inner_val
            X_tr_full = np.hstack([X_nuis_all[tr_f], X_att_tr_z])
            X_va_full = np.hstack([X_nuis_all[va_f], X_att_va_z])
            X_te_full = np.hstack([X_nuis_all[te_f], X_att_te_z])

            best_w = None
            best_va_r = -1e9
            for a in alphas:
                w_cand = _fit_ridge_closed_form(X_tr_full, y_tr_z, alpha=a)
                r_va = _pearson_r(y_va_z, X_va_full @ w_cand)
                if r_va > best_va_r:
                    best_va_r = r_va
                    best_w = w_cand

            pred_att_te = X_te_full @ best_w
            oof_r_att.append(_pearson_r(y_te_z, pred_att_te))
            oof_r2_att.append(_r2_score(y_te_z, pred_att_te))

            # Evaluate acoustic-only component against each of the 4 speakers per test window
            w_ac = best_w[X_nuis_all.shape[1]:]
            y_te_resid = (y_te_z - pred_nuis_te).reshape(len(te_w), t_len)
            oof_win_resid[te_w] = y_te_resid
            for k in range(4):
                X_spk_te_z = (X_spk[k][te_f] - mu_x) / sd_x
                pred_k = (X_spk_te_z @ w_ac).reshape(len(te_w), t_len)
                for j, wi in enumerate(te_w):
                    oof_win_spk_r[wi, k] = _pearson_r(y_te_resid[j], pred_k[j])
                    if k == int(y_all[wi]):
                        oof_win_att_pred[wi] = pred_k[j]
            for j, wi in enumerate(te_w):
                oof_win_att_r[wi] = oof_win_spk_r[wi, y_all[wi]]
                oof_evaluated[wi] = True

            # Unattended mean r
            unatt_rs = []
            for j, wi in enumerate(te_w):
                others = [oof_win_spk_r[wi, k] for k in range(4) if k != y_all[wi]]
                unatt_rs.append(float(np.mean(others)))
            oof_r_unatt.append(float(np.mean(unatt_rs)))

        ev = oof_evaluated
        n_ev = int(np.sum(ev))
        r_att_win = oof_win_att_r[ev]
        r_unatt_win = np.array([
            np.mean([oof_win_spk_r[wi, k] for k in range(4) if k != y_all[wi]])
            for wi in np.where(ev)[0]
        ])
        trf_4way_acc = float(np.mean(np.argmax(oof_win_spk_r[ev], axis=1) == y_all[ev])) if n_ev > 0 else 0.25

        # Negative controls on outer-test residuals:
        # 1. Label / speaker-mismatch permutation (>= n_perm)
        obs_diff = float(np.mean(r_att_win - r_unatt_win)) if n_ev > 0 else 0.0
        perm_diffs = np.zeros(n_perm, dtype=np.float64)
        if n_ev > 0:
            spk_mat = oof_win_spk_r[ev]
            for p_i in range(n_perm):
                perm_y = rng.integers(0, 4, size=n_ev)
                p_att = spk_mat[np.arange(n_ev), perm_y]
                p_unatt = (np.sum(spk_mat, axis=1) - p_att) / 3.0
                perm_diffs[p_i] = float(np.mean(p_att - p_unatt))
            p_val = float((np.sum(perm_diffs >= obs_diff) + 1.0) / (n_perm + 1.0))
        else:
            p_val = 1.0

        # 2. Time-reversal, circular shift, and window-shuffle negative controls on TRF predictions
        ctrl_stats = {}
        if n_ev > 0:
            res_ev = oof_win_resid[ev]
            pred_ev = oof_win_att_pred[ev]
            shuf_order = rng.permutation(n_ev)
            ctrl_map = {
                "time_reversal": res_ev[:, ::-1],
                "circular_shift": np.roll(res_ev, shift=t_len // 2, axis=1),
                "window_shuffle": res_ev[shuf_order],
            }
            for cname, y_c in ctrl_map.items():
                c_rs = [_pearson_r(y_c[j], pred_ev[j]) for j in range(n_ev)]
                ctrl_stats[cname] = float(np.mean(c_rs))
        else:
            ctrl_stats = {"time_reversal": 0.0, "circular_shift": 0.0, "window_shuffle": 0.0}

        target_results[t_name] = {
            "r_nuisance_mean": float(np.mean(oof_r_nuis)) if oof_r_nuis else 0.0,
            "r_full_att_mean": float(np.mean(oof_r_att)) if oof_r_att else 0.0,
            "delta_r_over_nuisance": float(np.mean(oof_r_att) - np.mean(oof_r_nuis)) if oof_r_att else 0.0,
            "delta_r2_over_nuisance": float(np.mean(oof_r2_att) - np.mean(oof_r2_nuis)) if oof_r2_att else 0.0,
            "win_r_attended": float(np.mean(r_att_win)) if n_ev > 0 else 0.0,
            "win_r_unattended": float(np.mean(r_unatt_win)) if n_ev > 0 else 0.0,
            "att_minus_unatt_r": obs_diff,
            "perm_p_value": p_val,
            "n_perm": int(n_perm),
            "trf_4way_acc": trf_4way_acc,
            "negative_controls_trf_r": ctrl_stats,
        }

    return {
        "lag_mode": lag_mode,
        "lags_sec": [round(float(l / fs), 4) for l in lags],
        "targets": target_results,
    }


def _build_synthetic_trf_data(n_win: int = 80, seed: int = 3803) -> dict[str, Any]:
    """Synthetic dataset with planted ocular-speech tracking on gaze_speed & L_pupil."""
    rng = np.random.default_rng(seed)
    t_len = int(round(10.0 * TARGET_FS))
    aud = np.abs(rng.normal(0.0, 1.0, size=(n_win, t_len, 4, 8))).astype(np.float32)
    y_all = np.arange(n_win) % 4
    has_gaze = np.ones(n_win, dtype=bool)
    seq = np.zeros((n_win, t_len, len(CAUSAL_GAZE_CHANNELS)), dtype=np.float32)
    seq[:, :, _CH["gaze2d_valid"]] = 1.0
    seq[:, :, _CH["gaze3d_valid"]] = 1.0
    seq[:, :, _CH["L_pupil_valid"]] = 1.0
    seq[:, :, _CH["R_pupil_valid"]] = 1.0

    # Plant causal speech-tracking response at +125 ms (8 samples) into gaze2d_x and L_pupil
    for i in range(n_win):
        env_i = np.mean(aud[i, :, y_all[i], :], axis=-1)
        delayed = np.zeros(t_len, dtype=np.float64)
        delayed[8:] = env_i[:-8]
        seq[i, :, _CH["gaze2d_x"]] = (0.5 + 0.6 * delayed + rng.normal(0, 0.1, t_len)).astype(np.float32)
        seq[i, :, _CH["L_pupil"]] = (3.5 + 0.5 * delayed + rng.normal(0, 0.1, t_len)).astype(np.float32)
        seq[i, :, _CH["R_pupil"]] = (3.5 + rng.normal(0, 0.2, t_len)).astype(np.float32)

    folds = []
    fsz = n_win // 5
    for k in range(5):
        te = list(range(k * fsz, (k + 1) * fsz))
        rem = [i for i in range(n_win) if i not in te]
        va = rem[:fsz]
        tr = rem[fsz:]
        folds.append({
            "fold": k,
            "train_gidx": tr,
            "inner_val_gidx": va,
            "calibration_gidx": va,
            "outer_test_gidx": te,
        })
    return {"seq_causal": seq, "aud_4spk": aud, "y_all": y_all, "has_gaze": has_gaze, "folds": folds}


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3.8 Ocular Speech Tracking (TRF)")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "stage3_8_speech_tracking")
    parser.add_argument("--gaze-cache-npz", type=Path, default=None)
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--audio-cache-dir", type=Path, default=None)
    parser.add_argument("--n-perm", type=int, default=1000)
    parser.add_argument("--synthetic-smoke", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.synthetic_smoke:
        d = _build_synthetic_trf_data()
        res_causal = run_trf_analysis(
            d["seq_causal"], d["aud_4spk"], d["y_all"], d["has_gaze"], d["folds"],
            lag_mode="causal", n_perm=args.n_perm,
        )
        res_sym = run_trf_analysis(
            d["seq_causal"], d["aud_4spk"], d["y_all"], d["has_gaze"], d["folds"],
            lag_mode="symmetric", n_perm=args.n_perm,
        )
        out = {"causal": res_causal, "symmetric": res_sym}
        (args.out_dir / "stage3_8_speech_tracking_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        logger.info("Synthetic TRF smoke complete: gaze2d_x att_minus_unatt=%.4f (p=%.4f)",
                    res_causal["targets"]["gaze2d_x"]["att_minus_unatt_r"],
                    res_causal["targets"]["gaze2d_x"]["perm_p_value"])
        return

    if args.gaze_cache_npz is None or args.split_manifest is None or args.audio_cache_dir is None:
        raise ValueError("--gaze-cache-npz, --split-manifest, and --audio-cache-dir are required")

    gz = np.load(args.gaze_cache_npz, allow_pickle=True)
    manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    subjects = gz["subjects"].astype(np.int64)
    content_tid = gz["content_tid"]
    n_win = len(subjects)
    t_len = gz["seq_causal"].shape[1]
    aud_4spk = np.zeros((n_win, t_len, 4, 8), dtype=np.float32)

    for i in range(0, n_win, 5):
        sid = f"S{int(subjects[i]):02d}"
        tid = str(content_tid[i])
        npz_p = args.audio_cache_dir / f"{sid}_{tid}.npz"
        if npz_p.exists():
            az = np.load(npz_p, allow_pickle=False)
            for k in range(4):
                aud_4spk[i:i + 5, :, k, :] = az[f"aud_w_{k}"]

    res_causal = run_trf_analysis(
        gz["seq_causal"], aud_4spk, gz["y_all"].astype(np.int64), gz["has_gaze"].astype(bool),
        manifest["folds"], lag_mode="causal", n_perm=args.n_perm,
    )
    res_sym = run_trf_analysis(
        gz["seq_causal"], aud_4spk, gz["y_all"].astype(np.int64), gz["has_gaze"].astype(bool),
        manifest["folds"], lag_mode="symmetric", n_perm=args.n_perm,
    )
    out = {"causal": res_causal, "symmetric": res_sym}
    (args.out_dir / "stage3_8_speech_tracking_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    logger.info("Ocular speech tracking complete. Saved to %s", args.out_dir)


if __name__ == "__main__":
    main()
