"""Stage 3.8 O10 Strict Non-Spatial Pupil TCN & Shortcut-Resistant Evaluation.

Runs the primary strict_nonspatial_pupil_model (O10) and secondary exploratory
non-spatial event model (O11) on the locked Stage 3.6 52/12/16/20 split, plus:
  - Separate `has_pupil` eligibility & missingness audit
  - Feature contract & provenance export
  - Controls A-F (G1/O6 spatial refs, G6 quality-only, whole-trial within-subject
    label permutation, metadata-only predictors, window-shuffle, and within-hemifield
    spatial decomposition)
  - Separate 16-fold LOSO generalization assessment
  - Phase F multimodal fusion (M0, M1-O10, M2-O10, M4-O10) with clustered CIs
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import importlib.util
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.o10_nonspatial_pupil import (
    O10_DERIVED_CHANNELS,
    StrictNonSpatialPupilTCN,
    apply_o10_norm,
    audit_pupil_missingness,
    compute_o10_norm_stats,
    compute_pupil_eligibility,
    extract_o10_pupil_tensor,
    select_o11_event_features,
    verify_o10_contract,
)
from src.preprocessing.gaze_features import select_feature_groups
from src.preprocessing.gaze_preprocessing import CAUSAL_GAZE_CHANNELS, TARGET_FS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("stage3_8_o10_pupil")

HEMI_OF_SPK = np.array([0, 0, 1, 1], dtype=np.int64)
ECC_OF_SPK = np.array([1, 0, 0, 1], dtype=np.int64)
DILATION_CANDIDATES: tuple[tuple[int, ...], ...] = (
    (1, 2, 4),
    (1, 2, 4, 8),
    (1, 2, 4, 8, 16),
)


def _load_script_module(name: str, rel_path: str) -> Any:
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _git_commit_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def _acc(y_true: np.ndarray, probs: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is not None:
        y_true = y_true[mask]
        probs = probs[mask]
    if len(y_true) == 0:
        return 0.0
    return float(np.mean(np.argmax(probs, axis=1) == y_true))


def _spatial_decomposition(
    y_true: np.ndarray,
    probs: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float]:
    """Compute hemisphere, eccentricity, and within-hemifield accuracy diagnostics."""
    yt = y_true[mask]
    pr = probs[mask]
    if len(yt) == 0:
        return {
            "hemi_acc": 0.0,
            "ecc_acc": 0.0,
            "left_inner_vs_outer_acc": 0.0,
            "right_inner_vs_outer_acc": 0.0,
            "n_left": 0,
            "n_right": 0,
        }
    p_left = pr[:, 0] + pr[:, 1]
    p_right = pr[:, 2] + pr[:, 3]
    hemi_acc = float(np.mean((p_right > p_left).astype(np.int64) == HEMI_OF_SPK[yt]))

    p_inner = pr[:, 1] + pr[:, 2]
    p_outer = pr[:, 0] + pr[:, 3]
    ecc_acc = float(np.mean((p_outer > p_inner).astype(np.int64) == ECC_OF_SPK[yt]))

    m_l = (yt == 0) | (yt == 1)
    if np.any(m_l):
        pred_l = (pr[m_l, 1] >= pr[m_l, 0]).astype(np.int64)
        l_acc = float(np.mean(pred_l == yt[m_l]))
    else:
        l_acc = 0.0

    m_r = (yt == 2) | (yt == 3)
    if np.any(m_r):
        pred_r = np.where(pr[m_r, 3] >= pr[m_r, 2], 3, 2)
        r_acc = float(np.mean(pred_r == yt[m_r]))
    else:
        r_acc = 0.0

    return {
        "hemi_acc": hemi_acc,
        "ecc_acc": ecc_acc,
        "left_inner_vs_outer_acc": l_acc,
        "right_inner_vs_outer_acc": r_acc,
        "n_left": int(np.sum(m_l)),
        "n_right": int(np.sum(m_r)),
    }


def _train_o10_single_fold(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
    x_cal: np.ndarray | None,
    *,
    dilations: tuple[int, ...],
    epochs: int,
    seed: int,
    device: torch.device,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray | None, float, float, int]:
    """Train one StrictNonSpatialPupilTCN using VRAM-resident tensors + FP16 autocast."""
    torch.manual_seed(int(seed))
    use_cuda = device.type == "cuda"
    if use_cuda:
        with torch.cuda.device(device):
            torch.cuda.manual_seed_all(int(seed))

    model = StrictNonSpatialPupilTCN(
        in_channels=len(O10_DERIVED_CHANNELS),
        hidden=48,
        dilations=dilations,
        n_classes=4,
        dropout=0.2,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    # Keep entire fold training/val tensors resident in VRAM (zero CPU DataLoader overhead)
    x_tr_t = torch.from_numpy(x_tr).to(device, non_blocking=use_cuda)
    y_tr_t = torch.from_numpy(y_tr).to(device, non_blocking=use_cuda)
    xv = torch.from_numpy(x_va).to(device, non_blocking=use_cuda)
    yv = torch.from_numpy(y_va).to(device, non_blocking=use_cuda)
    n_tr = len(x_tr_t)
    bs = min(int(batch_size), max(n_tr, 1))

    best_score = (-1.0, -1e9)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_ep = 1
    best_val_acc = 0.0
    best_val_ce = 0.0

    for ep in range(1, int(epochs) + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, bs):
            idx = perm[s:s + bs]
            xb = x_tr_t[idx]
            yb = y_tr_t[idx]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                lg = model(xb)
                loss = F.cross_entropy(lg, yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            if len(xv) > 0:
                v_lg = model(xv).float()
                v_acc = float((torch.argmax(v_lg, dim=1) == yv).float().mean().item())
                v_ce = float(F.cross_entropy(v_lg, yv).item())
            else:
                v_acc, v_ce = 0.25, 1.3863
        score = (round(v_acc, 6), -v_ce)
        if score > best_score:
            best_score = score
            best_val_acc = v_acc
            best_val_ce = v_ce
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    def _infer(arr: np.ndarray) -> np.ndarray:
        if len(arr) == 0:
            return np.zeros((0, 4), dtype=np.float64)
        outs = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            for s in range(0, len(arr), 1024):
                xb = torch.from_numpy(arr[s:s + 1024]).to(device)
                outs.append(model(xb).float().cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float64)

    te_lg = _infer(x_te)
    cal_lg = _infer(x_cal) if x_cal is not None else None
    return te_lg, cal_lg, best_val_acc, best_val_ce, best_ep


def fit_o10_oof(
    x_raw: np.ndarray,
    valid_mask: np.ndarray,
    y_all: np.ndarray,
    has_pupil: np.ndarray,
    folds: list[dict[str, Any]],
    *,
    epochs: int = 15,
    seed: int = 42,
    dilation_candidates: tuple[tuple[int, ...], ...] = DILATION_CANDIDATES,
    device: torch.device | None = None,
    multi_gpu: bool = True,
) -> dict[str, Any]:
    """Strictly zero-leakage OOF fit for O10 with multi-GPU fold parallelism."""
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    n = len(y_all)
    oof_logits = np.zeros((n, 4), dtype=np.float64)
    oof_probs = np.full((n, 4), 0.25, dtype=np.float64)
    cal_logits_by_fold: dict[str, np.ndarray] = {}

    n_gpus = torch.cuda.device_count() if (multi_gpu and device.type == "cuda") else 0

    def _run_fold(fi_f: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        fi, f = fi_f
        fold_dev = torch.device(f"cuda:{fi % n_gpus}") if n_gpus > 1 else device
        fnum = int(f.get("fold", fi))
        tr = np.asarray(f["train_gidx"], dtype=np.int64)
        va = np.asarray(f["inner_val_gidx"], dtype=np.int64)
        te = np.asarray(f["outer_test_gidx"], dtype=np.int64)
        cal = np.asarray(f.get("calibration_gidx", []), dtype=np.int64)

        tr_m = tr[has_pupil[tr]]
        va_m = va[has_pupil[va]]
        te_m = te[has_pupil[te]]
        if len(tr_m) == 0:
            tr_m = tr
        if len(va_m) == 0:
            va_m = tr_m

        mu, sd = compute_o10_norm_stats(x_raw[tr_m], valid_mask[tr_m])
        x_tr = apply_o10_norm(x_raw[tr_m], valid_mask[tr_m], mu, sd)
        x_va = apply_o10_norm(x_raw[va_m], valid_mask[va_m], mu, sd)
        x_te = apply_o10_norm(x_raw[te_m], valid_mask[te_m], mu, sd)
        x_cal = (
            apply_o10_norm(x_raw[cal], valid_mask[cal], mu, sd)
            if len(cal) > 0
            else np.zeros((0, x_raw.shape[1], x_raw.shape[2]), dtype=np.float32)
        )

        best_cand: tuple[Any, ...] | None = None
        for d_idx, dilations in enumerate(dilation_candidates):
            te_lg, cal_lg, v_acc, v_ce, best_ep = _train_o10_single_fold(
                x_tr,
                y_all[tr_m],
                x_va,
                y_all[va_m],
                x_te,
                x_cal if len(cal) > 0 else None,
                dilations=dilations,
                epochs=epochs,
                seed=seed + fnum * 100 + d_idx,
                device=fold_dev,
            )
            key = (round(v_acc, 6), -v_ce)
            if best_cand is None or key > best_cand[0]:
                best_cand = (key, dilations, te_lg, cal_lg, v_acc, v_ce, best_ep)

        assert best_cand is not None
        _, sel_dilations, te_lg, cal_lg, v_acc, v_ce, best_ep = best_cand
        return {
            "fnum": fnum,
            "te": te,
            "te_m": te_m,
            "cal": cal,
            "te_lg": te_lg,
            "cal_lg": cal_lg,
            "n_train_eligible": int(len(tr_m)),
            "n_val_eligible": int(len(va_m)),
            "sel_dilations": sel_dilations,
            "best_ep": int(best_ep),
            "v_acc": float(v_acc),
            "v_ce": float(v_ce),
            "mu": mu,
            "sd": sd,
        }

    if n_gpus > 1 and len(folds) > 1:
        with ThreadPoolExecutor(max_workers=n_gpus) as ex:
            fold_outputs = list(ex.map(_run_fold, enumerate(folds)))
    else:
        fold_outputs = [_run_fold(item) for item in enumerate(folds)]

    fold_rows: list[dict[str, Any]] = []
    norm_provenance: list[dict[str, Any]] = []
    for out in fold_outputs:
        fnum = out["fnum"]
        te = out["te"]
        te_m = out["te_m"]
        cal = out["cal"]
        if len(te_m) > 0:
            oof_logits[te_m] = out["te_lg"]
            oof_probs[te_m] = _softmax_np(out["te_lg"])
        if len(cal) > 0 and out["cal_lg"] is not None:
            cal_safe = out["cal_lg"].copy()
            cal_safe[~has_pupil[cal]] = 0.0
            cal_logits_by_fold[f"f{fnum}"] = cal_safe

        fold_rows.append(
            {
                "fold": fnum,
                "n_train_eligible": out["n_train_eligible"],
                "n_val_eligible": out["n_val_eligible"],
                "n_test_total": int(len(te)),
                "n_test_eligible": int(len(te_m)),
                "selected_dilations": str(list(out["sel_dilations"])),
                "best_epoch": out["best_ep"],
                "inner_val_acc": out["v_acc"],
                "inner_val_ce": out["v_ce"],
                "outer_test_acc_eligible": _acc(y_all, oof_probs, te_m),
                "outer_test_acc_all": _acc(y_all, oof_probs, te),
            }
        )
        norm_provenance.append(
            {
                "fold": fnum,
                "n_train_eligible": out["n_train_eligible"],
                "mu": [float(v) for v in out["mu"].reshape(-1)],
                "sd": [float(v) for v in out["sd"].reshape(-1)],
                "selected_dilations": list(out["sel_dilations"]),
                "best_epoch": out["best_ep"],
            }
        )

    return {
        "logits": oof_logits,
        "probs": oof_probs,
        "cal_logits_by_fold": cal_logits_by_fold,
        "fold_rows": fold_rows,
        "norm_provenance": norm_provenance,
    }


def _fit_metadata_control(
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    win_pos: np.ndarray,
    content_tid: np.ndarray,
    y_all: np.ndarray,
    has_pupil: np.ndarray,
    folds: list[dict[str, Any]],
    seed: int,
) -> dict[str, Any]:
    """Control D: Verify metadata variables alone cannot predict speaker labels."""
    # Build within-subject trial order
    trial_order = np.zeros(len(trial_ids), dtype=np.int64)
    for s in np.unique(subjects):
        m = subjects == s
        _, inv = np.unique(trial_ids[m], return_inverse=True)
        trial_order[m] = inv

    meta_specs = {
        "meta_subject_only": subjects[:, None].astype(str),
        "meta_win_pos_only": win_pos[:, None].astype(str),
        "meta_trial_order_only": trial_order[:, None].astype(str),
        "meta_content_tid_only": content_tid[:, None].astype(str),
        "meta_all_combined": np.column_stack(
            [subjects.astype(str), win_pos.astype(str), trial_order.astype(str), content_tid.astype(str)]
        ),
    }

    out: dict[str, Any] = {}
    for name, raw_mat in meta_specs.items():
        oof_p = np.full((len(y_all), 4), 0.25, dtype=np.float64)
        for f in folds:
            tr = np.asarray(f["train_gidx"], dtype=np.int64)
            te = np.asarray(f["outer_test_gidx"], dtype=np.int64)
            tr_m = tr[has_pupil[tr]]
            te_m = te[has_pupil[te]]
            if len(tr_m) == 0 or len(te_m) == 0:
                continue
            enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            X_tr = enc.fit_transform(raw_mat[tr_m])
            X_te = enc.transform(raw_mat[te_m])
            if len(np.unique(y_all[tr_m])) < 2:
                continue
            clf = LogisticRegression(C=0.1, max_iter=300, random_state=seed)
            clf.fit(X_tr, y_all[tr_m])
            oof_p[te_m] = clf.predict_proba(X_te)
        out[name] = {
            "acc_10s_eligible": _acc(y_all, oof_p, has_pupil),
            "acc_10s_all": _acc(y_all, oof_p, None),
        }
    return out


def _whole_trial_permutation_test(
    x_raw: np.ndarray,
    valid_mask: np.ndarray,
    y_all: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    has_pupil: np.ndarray,
    folds: list[dict[str, Any]],
    obs_acc_eligible: float,
    *,
    n_perm: int,
    epochs: int,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Control C: Shuffle labels at the whole-trial unit within each subject."""
    rng = np.random.default_rng(int(seed) + 777)
    # Pre-map each subject's trials and their window indices
    subj_trials: list[tuple[list[np.ndarray], np.ndarray]] = []
    for s in sorted(np.unique(subjects)):
        ms = subjects == s
        tids = np.unique(trial_ids[ms])
        win_groups = [np.where((subjects == s) & (trial_ids == t))[0] for t in tids]
        orig_labels = np.array([int(y_all[g[0]]) for g in win_groups], dtype=np.int64)
        subj_trials.append((win_groups, orig_labels))

    # Pre-generate all permutations deterministically, then run across all GPUs in parallel
    y_perms: list[np.ndarray] = []
    for _ in range(int(n_perm)):
        y_perm = y_all.copy()
        for win_groups, orig_labels in subj_trials:
            shuf_labels = rng.permutation(orig_labels)
            for g, nl in zip(win_groups, shuf_labels):
                y_perm[g] = nl
        y_perms.append(y_perm)

    n_gpus = torch.cuda.device_count() if device.type == "cuda" else 0

    def _run_perm(p_item: tuple[int, np.ndarray]) -> float:
        p, y_perm = p_item
        perm_dev = torch.device(f"cuda:{p % n_gpus}") if n_gpus > 1 else device
        res_p = fit_o10_oof(
            x_raw,
            valid_mask,
            y_perm,
            has_pupil,
            folds,
            epochs=max(6, epochs // 2),
            seed=seed + 1000 + p,
            dilation_candidates=((1, 2, 4, 8),),
            device=perm_dev,
            multi_gpu=False,
        )
        return _acc(y_perm, res_p["probs"], has_pupil)

    if n_gpus > 1 and int(n_perm) > 1:
        with ThreadPoolExecutor(max_workers=n_gpus) as ex:
            perm_accs = list(ex.map(_run_perm, enumerate(y_perms)))
    else:
        perm_accs = [_run_perm(item) for item in enumerate(y_perms)]

    arr = np.asarray(perm_accs, dtype=np.float64)
    p_emp = float((1 + np.sum(arr >= obs_acc_eligible)) / (len(arr) + 1))
    return {
        "n_permutations": int(n_perm),
        "unit": "whole_trial_within_subject",
        "observed_acc_eligible": float(obs_acc_eligible),
        "perm_mean": float(np.mean(arr)) if len(arr) else 0.0,
        "perm_std": float(np.std(arr)) if len(arr) else 0.0,
        "empirical_p_value": p_emp,
        "perm_accs": [round(float(v), 4) for v in perm_accs],
    }


def run_o10_study(
    data: dict[str, Any],
    out_dir: Path,
    *,
    stage3_6_oof: dict[str, np.ndarray] | None = None,
    stage3_6_freeze_dir: Path | None = None,
    b2_cache_dir: Path | None = None,
    manifest: dict[str, Any] | None = None,
    ocular_oof: dict[str, np.ndarray] | None = None,
    tcn_epochs: int = 15,
    n_perm: int = 20,
    run_loso: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() or 4))
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    logger.info(
        "Running O10 Strict Non-Spatial Pupil Study on device=%s (n_gpus=%d, cpu_threads=%d)",
        device,
        n_gpus,
        torch.get_num_threads(),
    )

    m58 = _load_script_module("stage3_8_b58", "scripts/58_stage3_8_ocular_baselines.py")
    m60 = _load_script_module("stage3_8_f60", "scripts/60_stage3_8_ocular_fusion.py")

    contract = verify_o10_contract()
    (out_dir / "stage3_8_o10_feature_contract.json").write_text(
        json.dumps(contract, indent=2), encoding="utf-8"
    )

    y_all = np.asarray(data["y_all"], dtype=np.int64)
    subjects = np.asarray(data["subjects"], dtype=np.int64)
    trial_ids = np.asarray(data["trial_ids"], dtype=np.int64)
    win_pos = np.asarray(data.get("win_pos", np.arange(len(y_all)) % 5), dtype=np.int64)
    content_tid = np.asarray(data.get("content_tid", trial_ids))
    folds = data["folds"]
    seq_causal = np.asarray(data["seq_causal"], dtype=np.float32)
    X_all_raw = np.asarray(data["features"], dtype=np.float32)
    X_all = m58._mask_missing_modality_features(X_all_raw)

    # 1. Separate pupil eligibility & missingness audit
    elig = compute_pupil_eligibility(seq_causal)
    has_pupil = elig["has_pupil"]
    miss_rows, miss_summary = audit_pupil_missingness(
        elig=elig,
        y_all=y_all,
        subjects=subjects,
        win_pos=win_pos,
        folds=folds,
    )
    with (out_dir / "stage3_8_o10_missingness_audit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(miss_rows[0].keys()))
        w.writeheader()
        w.writerows(miss_rows)

    # 2. Extract strictly non-spatial 4-ch pupil tensor
    x_o10_raw, o10_valid = extract_o10_pupil_tensor(seq_causal, fs=TARGET_FS)

    # 3. Primary Model: O10 Strict Non-Spatial Pupil TCN
    o10_res = fit_o10_oof(
        x_o10_raw,
        o10_valid,
        y_all,
        has_pupil,
        folds,
        epochs=tcn_epochs,
        seed=seed,
        device=device,
    )
    pr_o10 = o10_res["probs"]
    lg_o10 = o10_res["logits"]
    o10_sum = m58._summarize_model(
        "O10_strict_nonspatial_pupil_tcn",
        y_all,
        pr_o10,
        trial_ids,
        has_pupil,
        [r["outer_test_acc_eligible"] for r in o10_res["fold_rows"]],
        content_tid,
        subjects,
    )
    o10_decomp = _spatial_decomposition(y_all, pr_o10, has_pupil)
    o10_sum.update(o10_decomp)

    with (out_dir / "stage3_8_o10_fold_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(o10_res["fold_rows"][0].keys()))
        w.writeheader()
        w.writerows(o10_res["fold_rows"])

    # 4. Secondary Exploratory Model: O11 Non-Spatial Event Model
    X_o11, o11_names = select_o11_event_features(X_all)
    o11_results = []
    saved_o11: dict[str, np.ndarray] = {}
    for mk in ("logreg", "hgb"):
        lg_11, pr_11, fa_11, cal_11 = m58._fit_classical_oof(
            X_o11, y_all, has_pupil, folds, model_kind=mk, seed=seed
        )
        s11 = m58._summarize_model(
            f"O11_nonspatial_event__{mk}",
            y_all,
            pr_11,
            trial_ids,
            has_pupil,
            fa_11,
            content_tid,
            subjects,
        )
        s11["exploratory"] = True
        s11["n_features"] = len(o11_names)
        s11.update(_spatial_decomposition(y_all, pr_11, has_pupil))
        o11_results.append(s11)
        saved_o11[f"logits_O11_{mk}"] = lg_11
        saved_o11[f"probs_O11_{mk}"] = pr_11

    # 5. Controls A-F
    # A. Spatial reference models (O1_G1_spatial, O6_causal_G1_G5)
    spatial_refs = {}
    for ref_name, grps in (
        ("O1_G1_spatial__logreg", ["G1_spatial"]),
        ("O6_causal_G1_G5__logreg", ["G1_spatial", "G2_dynamics", "G3_fixation", "G4_saccade", "G5_pupillometry"]),
    ):
        key_p = f"probs_{ref_name}"
        if ocular_oof is not None and key_p in ocular_oof:
            pr_ref = np.asarray(ocular_oof[key_p], dtype=np.float64)
            hg_ref = np.asarray(ocular_oof.get("has_gaze", has_pupil), dtype=bool)
        else:
            X_ref, _ = select_feature_groups(X_all, grps)
            _, pr_ref, _, _ = m58._fit_classical_oof(X_ref, y_all, has_pupil, folds, model_kind="logreg", seed=seed)
            hg_ref = has_pupil
        spatial_refs[ref_name] = {
            "acc_10s_eligible": _acc(y_all, pr_ref, hg_ref),
            "acc_10s_all": _acc(y_all, pr_ref, None),
            **_spatial_decomposition(y_all, pr_ref, hg_ref),
        }

    # B. Quality-only negative control (G6)
    X_g6, _ = select_feature_groups(X_all, ["G6_quality"])
    _, pr_g6, fa_g6, _ = m58._fit_classical_oof(X_g6, y_all, has_pupil, folds, model_kind="logreg", seed=seed)
    g6_ctrl = m58._summarize_model(
        "ctrl_B_G6_quality_only__logreg", y_all, pr_g6, trial_ids, has_pupil, fa_g6, content_tid, subjects
    )

    # C. Whole-trial within-subject label permutation
    perm_ctrl = _whole_trial_permutation_test(
        x_o10_raw,
        o10_valid,
        y_all,
        subjects,
        trial_ids,
        has_pupil,
        folds,
        o10_sum["acc_10s_valid"],
        n_perm=n_perm,
        epochs=tcn_epochs,
        seed=seed,
        device=device,
    )

    # D. Metadata controls
    meta_ctrl = _fit_metadata_control(subjects, trial_ids, win_pos, content_tid, y_all, has_pupil, folds, seed)

    # E. Window-alignment shuffle control on O10 tensor
    rng_w = np.random.default_rng(seed + 505)
    w_perm = rng_w.permutation(len(x_o10_raw))
    res_wshuf = fit_o10_oof(
        x_o10_raw[w_perm],
        o10_valid[w_perm],
        y_all,
        has_pupil[w_perm],
        folds,
        epochs=max(6, tcn_epochs // 2),
        seed=seed + 505,
        dilation_candidates=((1, 2, 4, 8),),
        device=device,
    )
    win_shuf_ctrl = {
        "acc_10s_eligible": _acc(y_all, res_wshuf["probs"], has_pupil[w_perm]),
        "tests_what": "Window-to-label alignment integrity",
        "cannot_establish": "Does not establish spatial independence on fixed-location classes",
    }

    control_results = {
        "A_spatially_exposed_references": spatial_refs,
        "B_quality_only_negative_control": g6_ctrl,
        "C_whole_trial_label_permutation": perm_ctrl,
        "D_metadata_only_controls": meta_ctrl,
        "E_window_alignment_shuffle_control": win_shuf_ctrl,
        "F_o10_spatial_decomposition": o10_decomp,
    }
    (out_dir / "stage3_8_o10_control_results.json").write_text(
        json.dumps(control_results, indent=2), encoding="utf-8"
    )

    # 6. Per-subject breakdown
    subj_rows = []
    for s in sorted(np.unique(subjects)):
        ms = (subjects == s) & has_pupil
        subj_rows.append(
            {
                "subject_id": f"S{int(s):02d}",
                "n_eligible_windows": int(np.sum(ms)),
                "n_total_windows": int(np.sum(subjects == s)),
                "L_fresh_mean": float(np.mean(elig["L_fresh_frac"][subjects == s])),
                "R_fresh_mean": float(np.mean(elig["R_fresh_frac"][subjects == s])),
                "acc_O10_eligible": _acc(y_all, pr_o10, ms),
                "acc_O10_all": _acc(y_all, pr_o10, subjects == s),
                "acc_O11_logreg_eligible": _acc(y_all, saved_o11["probs_O11_logreg"], ms),
            }
        )
    with (out_dir / "stage3_8_o10_per_subject.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(subj_rows[0].keys()))
        w.writeheader()
        w.writerows(subj_rows)

    # 7. Secondary 16-fold LOSO (strictly separate from within-subject 52/12/16/20)
    loso_secondary = None
    if run_loso:
        uniq_s = sorted(np.unique(subjects))
        if len(uniq_s) >= 4:
            loso_folds = []
            for k, test_s in enumerate(uniq_s):
                te_m = np.where(subjects == test_s)[0]
                other_s = [s for s in uniq_s if s != test_s]
                n_other = len(other_s)
                va_s = [other_s[k % n_other], other_s[(k + 1) % n_other]]
                va_m = np.where(np.isin(subjects, va_s))[0]
                tr_m = np.where((subjects != test_s) & (~np.isin(subjects, va_s)))[0]
                loso_folds.append(
                    {
                        "fold": k,
                        "train_gidx": tr_m.tolist(),
                        "inner_val_gidx": va_m.tolist(),
                        "outer_test_gidx": te_m.tolist(),
                    }
                )
            loso_res = fit_o10_oof(
                x_o10_raw,
                o10_valid,
                y_all,
                has_pupil,
                loso_folds,
                epochs=tcn_epochs,
                seed=seed + 900,
                device=device,
            )
            loso_sum = m58._summarize_model(
                "O10_strict_nonspatial_pupil_tcn_loso",
                y_all,
                loso_res["probs"],
                trial_ids,
                has_pupil,
                [r["outer_test_acc_eligible"] for r in loso_res["fold_rows"]],
                content_tid,
                subjects,
            )
            loso_sum.update(_spatial_decomposition(y_all, loso_res["probs"], has_pupil))
            loso_secondary = loso_sum

    # 8. Save OOF NPZ (including fold-specific cal_logits)
    saved_npz: dict[str, np.ndarray] = {
        "y_all": y_all,
        "subjects": subjects,
        "trial_ids": trial_ids,
        "has_pupil": has_pupil,
        "logits_O10_strict_nonspatial_pupil_tcn": lg_o10,
        "probs_O10_strict_nonspatial_pupil_tcn": pr_o10,
        **saved_o11,
    }
    for fi, f in enumerate(folds):
        fnum = int(f.get("fold", fi))
        saved_npz[f"cal_gidx_f{fnum}"] = np.asarray(f.get("calibration_gidx", []), dtype=np.int64)
    for fk, cal_lg in o10_res["cal_logits_by_fold"].items():
        saved_npz[f"cal_logits_O10_strict_nonspatial_pupil_tcn_{fk}"] = cal_lg

    np.savez_compressed(out_dir / "stage3_8_o10_pupil_tcn_oof.npz", **saved_npz)

    # 9. Phase F integration (M0, M1-O10, M2-O10, M4-O10)
    fusion_summary = None
    if stage3_6_oof is not None:
        oc_for_fusion: dict[str, np.ndarray] = {
            "has_gaze": has_pupil,
            "logits_O10_strict_nonspatial_pupil_tcn": lg_o10,
            "probs_O10_strict_nonspatial_pupil_tcn": pr_o10,
        }
        for fi, f in enumerate(folds):
            fnum = int(f.get("fold", fi))
            oc_for_fusion[f"cal_gidx_f{fnum}"] = saved_npz[f"cal_gidx_f{fnum}"]
            fk = f"f{fnum}"
            if fk in o10_res["cal_logits_by_fold"]:
                oc_for_fusion[f"cal_logits_O10_strict_nonspatial_pupil_tcn_{fk}"] = o10_res["cal_logits_by_fold"][fk]

        fusion_dir = out_dir / "phase_f_o10"
        fusion_summary = m60.run_ocular_fusion(
            stage3_6_oof,
            oc_for_fusion,
            folds,
            fusion_dir,
            ocular_key="probs_O10_strict_nonspatial_pupil_tcn",
            stage3_6_freeze_dir=stage3_6_freeze_dir,
            b2_cache_dir=b2_cache_dir,
            manifest=manifest,
        )
        # Rename metric labels cleanly to M1-O10, M2-O10, M3-O10, M3b-O10, M4-O10
        rename_map = {
            "M1_ocular_only": "M1-O10_pupil_only",
            "M2_eeg_plus_ocular": "M2-O10_eeg_plus_pupil",
            "M3_imu_only_plus_ocular": "M3-O10_imu_plus_pupil",
            "M3b_warmjoint_plus_ocular": "M3b-O10_warmjoint_plus_pupil",
            "M4_eeg_imu_plus_ocular": "M4-O10_eeg_imu_plus_pupil",
        }
        for row in fusion_summary["metrics"]:
            row["model"] = rename_map.get(row["model"], row["model"])
        (out_dir / "stage3_8_o10_fusion_summary.json").write_text(
            json.dumps(fusion_summary, indent=2), encoding="utf-8"
        )

    summary = {
        "protocol": "Stage3_8_O10_Strict_NonSpatial_Pupil_52_12_16_20",
        "git_commit": _git_commit_sha(),
        "seed": int(seed),
        "tcn_epochs": int(tcn_epochs),
        "causal_gaze_channels_count": len(CAUSAL_GAZE_CHANNELS),
        "o10_input_channels": list(O10_DERIVED_CHANNELS),
        "missingness_summary": miss_summary,
        "O10_primary": o10_sum,
        "O11_exploratory": o11_results,
        "loso_secondary": loso_secondary,
        "norm_provenance": o10_res["norm_provenance"],
        "scientific_scope_note": (
            "MAESTRO assigns speaker classes 1..4 to fixed physical azimuths (-67.5, -22.5, +22.5, +67.5 deg). "
            "O10 is a shortcut-resistant non-positional pupil model; above-chance decoding demonstrates predictive "
            "non-positional ocular information under this fixed-location task, not location-independent auditory "
            "attention without target-to-location counterbalancing."
        ),
        "fusion_o10_summary": fusion_summary,
    }
    (out_dir / "stage3_8_o10_pupil_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    logger.info(
        "O10 complete: acc_10s_eligible=%.4f | acc_10s_all=%.4f | n_eligible=%d/%d | perm_p=%.4f",
        o10_sum["acc_10s_valid"],
        o10_sum["acc_10s_all"],
        miss_summary["n_eligible"],
        miss_summary["n_windows_total"],
        perm_ctrl["empirical_p_value"],
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3.8 O10 Strict Non-Spatial Pupil TCN")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "stage3_8_o10")
    parser.add_argument("--cache-npz", type=Path, default=None)
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--stage3-6-oof", type=Path, default=None)
    parser.add_argument("--stage3-6-freeze-dir", type=Path, default=None)
    parser.add_argument("--b2-cache-dir", type=Path, default=None)
    parser.add_argument("--ocular-oof", type=Path, default=None)
    parser.add_argument("--tcn-epochs", type=int, default=15)
    parser.add_argument("--n-perm", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-loso", action="store_true")
    parser.add_argument("--synthetic-smoke", action="store_true")
    args = parser.parse_args()

    m58 = _load_script_module("stage3_8_b58", "scripts/58_stage3_8_ocular_baselines.py")
    m60 = _load_script_module("stage3_8_f60", "scripts/60_stage3_8_ocular_fusion.py")

    if args.synthetic_smoke:
        data = m58._build_synthetic_gaze_dataset(n_subjects=4, n_contents=20)
        s36, _, _ = m60._build_synthetic_fusion_inputs(n_subjects=4, n_contents=20)
        run_o10_study(
            data,
            args.out_dir,
            stage3_6_oof=s36,
            tcn_epochs=3,
            n_perm=3,
            run_loso=not args.skip_loso,
            seed=args.seed,
        )
        return

    if args.cache_npz is None or args.split_manifest is None:
        raise ValueError("--cache-npz and --split-manifest are required for non-synthetic runs")

    manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    with np.load(args.cache_npz, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    data["folds"] = manifest["folds"]

    s36 = None
    if args.stage3_6_oof is not None and args.stage3_6_oof.exists():
        with np.load(args.stage3_6_oof, allow_pickle=False) as z36:
            s36 = {k: z36[k] for k in z36.files}

    oc_oof = None
    if args.ocular_oof is not None and args.ocular_oof.exists():
        with np.load(args.ocular_oof, allow_pickle=False) as zoc:
            oc_oof = {k: zoc[k] for k in zoc.files}

    freeze_dir = args.stage3_6_freeze_dir
    if freeze_dir is None and args.stage3_6_oof is not None:
        freeze_dir = args.stage3_6_oof.parent

    run_o10_study(
        data,
        args.out_dir,
        stage3_6_oof=s36,
        stage3_6_freeze_dir=freeze_dir,
        b2_cache_dir=args.b2_cache_dir,
        manifest=manifest,
        ocular_oof=oc_oof,
        tcn_epochs=args.tcn_epochs,
        n_perm=args.n_perm,
        run_loso=not args.skip_loso,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
