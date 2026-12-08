"""Trial-clustered within-trial temporal position diagnostic for MAESTRO AAD.

Analyzes why within-trial window position 0 (first 10s of a 30s trial) differs from
later overlapping windows (positions 1..4), without treating overlapping windows as
independent samples.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import kurtosis

from src.evaluation.temporal_artifact_analysis import paired_delta_group_bootstrap


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(shifted)
    return ex / (np.sum(ex, axis=1, keepdims=True) + 1e-12)


def _top1_top2_margin(logits: np.ndarray) -> np.ndarray:
    if logits.shape[1] < 2:
        return np.zeros(len(logits), dtype=np.float64)
    part = np.partition(logits, -2, axis=1)
    return (part[:, -1] - part[:, -2]).astype(np.float64)


def _cluster_bootstrap_mean(
    values: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, float]:
    """Bootstrap mean and 95% CI by resampling unique stimulus-content / trial clusters."""
    vals = np.asarray(values, dtype=np.float64)
    grps = np.asarray(groups)
    if len(vals) == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_groups": 0}
    uniq_g, inv = np.unique(grps, return_inverse=True)
    n_g = len(uniq_g)
    g_sums = np.bincount(inv, weights=vals, minlength=n_g)
    g_cnts = np.bincount(inv, minlength=n_g).astype(np.float64)
    obs_mean = float(np.mean(vals))
    if n_g < 2 or n_boot <= 0:
        return {"mean": obs_mean, "ci_low": obs_mean, "ci_high": obs_mean, "n_groups": int(n_g)}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_g, size=(n_boot, n_g))
    boot_means = np.sum(g_sums[idx], axis=1) / np.maximum(np.sum(g_cnts[idx], axis=1), 1.0)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean": obs_mean,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_groups": int(n_g),
    }


def build_temporal_position_analysis(
    folds: np.ndarray,
    window_idx: np.ndarray,
    trial_ids: np.ndarray,
    subjects: np.ndarray,
    content_tids: np.ndarray,
    win_pos_in_trial: np.ndarray,
    spk_of_slot: np.ndarray,
    true_slots: np.ndarray,
    fused_logits: np.ndarray,
    couple_logits: np.ndarray,
    pred_slots_zero: np.ndarray,
    eeg_windows: np.ndarray | None = None,
    raw_audio_list: list[np.ndarray] | None = None,
    qmatch_audio_bank: np.ndarray | None = None,
    n_classes: int = 4,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Build trial-clustered temporal-position accuracy, confidence, paired, and signal tables.

    Args:
        folds: `(N,)` fold index per evaluated test window.
        window_idx: `(N,)` global dataset window index into `eeg_windows` / `qmatch_audio_bank`.
        trial_ids: `(N,)` unique trial ID per evaluated window (`subject x content` trial).
        subjects: `(N,)` integer subject ID (`1..16`).
        content_tids: `(N,)` content trial string (`eval_001`..`eval_100`).
        win_pos_in_trial: `(N,)` 0-based window index within its 30s trial (`0..4`).
        spk_of_slot: `(N, K)` canonical speaker ID for each candidate slot.
        true_slots: `(N,)` true attended slot index.
        fused_logits: `(N, K)` fused prediction logits.
        couple_logits: `(N, K)` coupling-only prediction logits.
        pred_slots_zero: `(N,)` predicted slots under `zero_eeg`.
        eeg_windows: optional `(N_all, T, C)` dataset EEG array indexed by `window_idx`.
        raw_audio_list: optional list of `K` `(N_all, T, 1)` pre-qmatch audio envelope arrays.
        qmatch_audio_bank: optional `(N_all, K, T)` or `(N_all, K, T, F)` candidate bank array.
    """
    n_tot = len(true_slots)
    rows = np.arange(n_tot)
    pred_slots_fused = np.argmax(fused_logits, axis=1)
    pred_slots_couple = np.argmax(couple_logits, axis=1)

    true_spk = spk_of_slot[rows, true_slots]
    pred_spk_fused = spk_of_slot[rows, pred_slots_fused]
    pred_spk_couple = spk_of_slot[rows, pred_slots_couple]

    corr_fused = (pred_slots_fused == true_slots).astype(np.float64)
    corr_couple = (pred_slots_couple == true_slots).astype(np.float64)
    corr_zero = (pred_slots_zero == true_slots).astype(np.float64)

    probs_fused = _softmax_np(fused_logits)
    msp_fused = np.max(probs_fused, axis=1)
    ent_fused = -np.sum(probs_fused * np.log(np.clip(probs_fused, 1e-12, 1.0)), axis=1)
    margin_fused = _top1_top2_margin(fused_logits)
    margin_couple = _top1_top2_margin(couple_logits)

    uniq_pos = sorted(np.unique(win_pos_in_trial).tolist())
    uniq_folds = sorted(np.unique(folds).tolist())
    uniq_subjs = sorted(np.unique(subjects).tolist())

    # 1. Position summary + confidence/margin + error entropy
    pos_summary_rows: list[dict[str, Any]] = []
    for wp in uniq_pos:
        m = win_pos_in_trial == wp
        b_f = _cluster_bootstrap_mean(corr_fused[m], content_tids[m], n_boot=n_boot, seed=seed + int(wp))
        b_c = _cluster_bootstrap_mean(corr_couple[m], content_tids[m], n_boot=n_boot, seed=seed + 100 + int(wp))

        # Off-diagonal error distribution entropy across wrong canonical predictions
        wrong_m = m & (corr_fused == 0)
        if np.any(wrong_m):
            wrong_cnts = np.bincount(pred_spk_fused[wrong_m], minlength=n_classes).astype(np.float64)
            wrong_p = wrong_cnts / np.maximum(np.sum(wrong_cnts), 1.0)
            err_ent = float(-np.sum(wrong_p * np.log(np.clip(wrong_p, 1e-12, 1.0))))
        else:
            err_ent = float("nan")

        pos_summary_rows.append({
            "win_pos": int(wp),
            "n_windows": int(np.sum(m)),
            "fused_acc": b_f["mean"],
            "fused_ci_low": b_f["ci_low"],
            "fused_ci_high": b_f["ci_high"],
            "couple_acc": b_c["mean"],
            "couple_ci_low": b_c["ci_low"],
            "couple_ci_high": b_c["ci_high"],
            "zero_acc": float(np.mean(corr_zero[m])),
            "msp_mean": float(np.mean(msp_fused[m])),
            "entropy_mean": float(np.mean(ent_fused[m])),
            "fused_margin_mean": float(np.mean(margin_fused[m])),
            "couple_margin_mean": float(np.mean(margin_couple[m])),
            "wrong_pred_entropy": err_ent,
        })

    # 2. Trial-level paired comparisons (pos_k vs pos_0 within exact same trial_id)
    # Build per-trial dictionary mapping trial_id -> {pos: (corr_fused, corr_couple, pred_spk_fused, content_tid)}
    trial_pos_map: dict[int, dict[int, tuple[float, float, int, str]]] = {}
    for i in range(n_tot):
        tid_i = int(trial_ids[i])
        wp_i = int(win_pos_in_trial[i])
        if tid_i not in trial_pos_map:
            trial_pos_map[tid_i] = {}
        trial_pos_map[tid_i][wp_i] = (
            float(corr_fused[i]),
            float(corr_couple[i]),
            int(pred_spk_fused[i]),
            str(content_tids[i]),
        )

    paired_rows: list[dict[str, Any]] = []
    if 0 in uniq_pos:
        for wp in [p for p in uniq_pos if p != 0]:
            f_p, f_0, c_p, c_0, g_p = [], [], [], [], []
            agree_adj = []
            for t_dict in trial_pos_map.values():
                if 0 in t_dict and wp in t_dict:
                    f_0.append(t_dict[0][0])
                    f_p.append(t_dict[wp][0])
                    c_0.append(t_dict[0][1])
                    c_p.append(t_dict[wp][1])
                    g_p.append(t_dict[0][3])
                if (wp - 1) in t_dict and wp in t_dict:
                    agree_adj.append(float(t_dict[wp - 1][2] == t_dict[wp][2]))
            if f_p:
                bf = paired_delta_group_bootstrap(
                    np.asarray(f_p), np.asarray(f_0), np.asarray(g_p), n_boot=n_boot, seed=seed + 200 + int(wp)
                )
                bc = paired_delta_group_bootstrap(
                    np.asarray(c_p), np.asarray(c_0), np.asarray(g_p), n_boot=n_boot, seed=seed + 300 + int(wp)
                )
                paired_rows.append({
                    "comparison": f"pos_{wp}_minus_pos_0",
                    "n_paired_trials": len(f_p),
                    "fused_delta": bf["delta"],
                    "fused_ci_low": bf["ci_low"],
                    "fused_ci_high": bf["ci_high"],
                    "couple_delta": bc["delta"],
                    "couple_ci_low": bc["ci_low"],
                    "couple_ci_high": bc["ci_high"],
                    "adj_prev_pred_agreement": float(np.mean(agree_adj)) if agree_adj else float("nan"),
                })

        # Also compute mean(pos >= 1) minus pos_0 per trial
        f_rest, f_zero_t, c_rest, c_zero_t, g_rest = [], [], [], [], []
        for t_dict in trial_pos_map.values():
            later = [v for k_p, v in t_dict.items() if k_p >= 1]
            if 0 in t_dict and later:
                f_zero_t.append(t_dict[0][0])
                f_rest.append(float(np.mean([x[0] for x in later])))
                c_zero_t.append(t_dict[0][1])
                c_rest.append(float(np.mean([x[1] for x in later])))
                g_rest.append(t_dict[0][3])
        if f_rest:
            bf_all = paired_delta_group_bootstrap(
                np.asarray(f_rest), np.asarray(f_zero_t), np.asarray(g_rest), n_boot=n_boot, seed=seed + 299
            )
            bc_all = paired_delta_group_bootstrap(
                np.asarray(c_rest), np.asarray(c_zero_t), np.asarray(g_rest), n_boot=n_boot, seed=seed + 399
            )
            paired_rows.append({
                "comparison": "pos_1to4_mean_minus_pos_0",
                "n_paired_trials": len(f_rest),
                "fused_delta": bf_all["delta"],
                "fused_ci_low": bf_all["ci_low"],
                "fused_ci_high": bf_all["ci_high"],
                "couple_delta": bc_all["delta"],
                "couple_ci_low": bc_all["ci_low"],
                "couple_ci_high": bc_all["ci_high"],
                "adj_prev_pred_agreement": float("nan"),
            })

    # 3. Position x Listener
    pos_listener_rows: list[dict[str, Any]] = []
    n_listeners_pos0_weaker = 0
    for sid in uniq_subjs:
        ms = subjects == sid
        row_l: dict[str, Any] = {"subject": int(sid), "n_windows": int(np.sum(ms))}
        for wp in uniq_pos:
            m = ms & (win_pos_in_trial == wp)
            row_l[f"pos_{wp}_fused_acc"] = float(np.mean(corr_fused[m])) if np.any(m) else float("nan")
            row_l[f"pos_{wp}_couple_acc"] = float(np.mean(corr_couple[m])) if np.any(m) else float("nan")
        m0 = ms & (win_pos_in_trial == 0)
        m_later = ms & (win_pos_in_trial >= 1)
        if np.any(m0) and np.any(m_later):
            delta_l = float(np.mean(corr_fused[m_later]) - np.mean(corr_fused[m0]))
            row_l["delta_later_minus_pos0_fused"] = delta_l
            if delta_l > 0.0:
                n_listeners_pos0_weaker += 1
        else:
            row_l["delta_later_minus_pos0_fused"] = float("nan")
        pos_listener_rows.append(row_l)

    # 4. Position x Canonical Target Speaker
    pos_speaker_rows: list[dict[str, Any]] = []
    for spk in range(n_classes):
        mspk = true_spk == spk
        row_s: dict[str, Any] = {"target_speaker": int(spk), "n_windows": int(np.sum(mspk))}
        for wp in uniq_pos:
            m = mspk & (win_pos_in_trial == wp)
            row_s[f"pos_{wp}_fused_acc"] = float(np.mean(corr_fused[m])) if np.any(m) else float("nan")
            row_s[f"pos_{wp}_couple_acc"] = float(np.mean(corr_couple[m])) if np.any(m) else float("nan")
        m0 = mspk & (win_pos_in_trial == 0)
        m_later = mspk & (win_pos_in_trial >= 1)
        row_s["delta_later_minus_pos0_fused"] = (
            float(np.mean(corr_fused[m_later]) - np.mean(corr_fused[m0]))
            if (np.any(m0) and np.any(m_later))
            else float("nan")
        )
        pos_speaker_rows.append(row_s)

    # 5. Position x Fold
    pos_fold_rows: list[dict[str, Any]] = []
    for f_id in uniq_folds:
        mf = folds == f_id
        row_f: dict[str, Any] = {"fold": int(f_id), "n_windows": int(np.sum(mf))}
        for wp in uniq_pos:
            m = mf & (win_pos_in_trial == wp)
            row_f[f"pos_{wp}_fused_acc"] = float(np.mean(corr_fused[m])) if np.any(m) else float("nan")
            row_f[f"pos_{wp}_couple_acc"] = float(np.mean(corr_couple[m])) if np.any(m) else float("nan")
        m0 = mf & (win_pos_in_trial == 0)
        m_later = mf & (win_pos_in_trial >= 1)
        row_f["delta_later_minus_pos0_fused"] = (
            float(np.mean(corr_fused[m_later]) - np.mean(corr_fused[m0]))
            if (np.any(m0) and np.any(m_later))
            else float("nan")
        )
        pos_fold_rows.append(row_f)

    # 6 & 7. EEG and Audio Envelope Signal Statistics by Position
    signal_rows: list[dict[str, Any]] = []
    for wp in uniq_pos:
        m = win_pos_in_trial == wp
        widx = window_idx[m]
        s_row: dict[str, Any] = {"win_pos": int(wp), "n_windows": int(len(widx))}

        if eeg_windows is not None and len(widx) > 0:
            # Slice base EEG channels (up to 6 if packed multiband)
            eeg_w = np.asarray(eeg_windows[widx], dtype=np.float64)
            n_t_w = eeg_w.shape[1]
            first2s = min(128, max(1, n_t_w // 5))
            eeg_rms = np.sqrt(np.mean(eeg_w ** 2, axis=(1, 2)))
            eeg_first2s_rms = np.sqrt(np.mean(eeg_w[:, :first2s, :] ** 2, axis=(1, 2)))
            eeg_last8s_rms = np.sqrt(np.mean(eeg_w[:, first2s:, :] ** 2, axis=(1, 2)))
            eeg_max_abs = np.max(np.abs(eeg_w), axis=(1, 2))
            eeg_kurt = np.mean(kurtosis(eeg_w, axis=1, nan_policy="omit"), axis=1)
            s_row.update({
                "eeg_rms_mean": float(np.mean(eeg_rms)),
                "eeg_first2s_to_rest_rms_ratio": float(np.mean(eeg_first2s_rms / (eeg_last8s_rms + 1e-8))),
                "eeg_max_abs_mean": float(np.mean(eeg_max_abs)),
                "eeg_kurtosis_mean": float(np.nanmean(eeg_kurt)),
            })

        if raw_audio_list is not None and len(widx) > 0:
            # Stack (M, K, T)
            raw_a = np.stack([np.asarray(a[widx, :, 0], dtype=np.float64) for a in raw_audio_list], axis=1)
            n_t_a = raw_a.shape[2]
            first2s = min(128, max(1, n_t_a // 5))
            raw_rms = np.sqrt(np.mean(raw_a ** 2, axis=(1, 2)))
            raw_first2s_rms = np.sqrt(np.mean(raw_a[:, :, :first2s] ** 2, axis=(1, 2)))
            raw_rest_rms = np.sqrt(np.mean(raw_a[:, :, first2s:] ** 2, axis=(1, 2)))
            raw_active_frac = np.mean(raw_a > -0.5, axis=(1, 2))
            raw_first2s_active = np.mean(raw_a[:, :, :first2s] > -0.5, axis=(1, 2))
            s_row.update({
                "raw_aud_rms_mean": float(np.mean(raw_rms)),
                "raw_aud_first2s_to_rest_rms_ratio": float(np.mean(raw_first2s_rms / (raw_rest_rms + 1e-8))),
                "raw_aud_active_frac": float(np.mean(raw_active_frac)),
                "raw_aud_first2s_active_frac": float(np.mean(raw_first2s_active)),
            })

        if qmatch_audio_bank is not None and len(widx) > 0:
            qm = np.asarray(qmatch_audio_bank[widx], dtype=np.float64)
            if qm.ndim == 4:
                qm = qm[..., 0]
            # Mean pairwise absolute Pearson correlation among the K=4 simultaneous talkers
            qm_c = qm - np.mean(qm, axis=2, keepdims=True)
            qm_n = qm_c / (np.linalg.norm(qm_c, axis=2, keepdims=True) + 1e-8)
            gram = np.einsum("mkt,mnt->mkn", qm_n, qm_n)
            k_c = qm.shape[1]
            off_mask = ~np.eye(k_c, dtype=bool)
            inter_cand_abs_corr = np.mean(np.abs(gram[:, off_mask]), axis=1)
            qm_kurt = np.mean(kurtosis(qm, axis=2, nan_policy="omit"), axis=1)
            s_row.update({
                "qmatch_inter_cand_abs_corr": float(np.mean(inter_cand_abs_corr)),
                "qmatch_kurtosis_mean": float(np.nanmean(qm_kurt)),
            })

        signal_rows.append(s_row)

    return {
        "summary": {
            "n_windows": int(n_tot),
            "n_positions": len(uniq_pos),
            "n_listeners_pos0_weaker_than_later": int(n_listeners_pos0_weaker),
            "n_listeners_total": len(uniq_subjs),
        },
        "by_position": pos_summary_rows,
        "paired_deltas": paired_rows,
        "by_listener": pos_listener_rows,
        "by_speaker": pos_speaker_rows,
        "by_fold": pos_fold_rows,
        "signal_stats": signal_rows,
    }


def format_temporal_position_markdown(
    pos_analysis: dict[str, Any],
    title: str = "Within-Trial Temporal Position Diagnostic",
) -> str:
    """Format trial-clustered temporal position diagnostic into Markdown."""
    st = pos_analysis["summary"]
    lines = [
        f"# {title}",
        "",
        "## 1. Position Summary & Confidence / Margin Statistics (Trial-Clustered 95% CIs)",
        f"- Total evaluated windows: `{st['n_windows']}` across `{st['n_positions']}` within-trial positions.",
        f"- Listeners with `mean(pos 1..4) > pos 0` (fused): **`{st['n_listeners_pos0_weaker_than_later']}/{st['n_listeners_total']}`**.",
        "",
        "| Win Pos | Windows | Fused Acc (95% CI) | Coupling Acc (95% CI) | Zero Acc | MSP | Fused Margin | Couple Margin | Error Entropy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in pos_analysis["by_position"]:
        lines.append(
            f"| `{r['win_pos']}` | {r['n_windows']} | "
            f"`{r['fused_acc']:.4f}` (`[{r['fused_ci_low']:.4f}, {r['fused_ci_high']:.4f}]`) | "
            f"`{r['couple_acc']:.4f}` (`[{r['couple_ci_low']:.4f}, {r['couple_ci_high']:.4f}]`) | "
            f"`{r['zero_acc']:.4f}` | `{r['msp_mean']:.4f}` | `{r['fused_margin_mean']:.4f}` | "
            f"`{r['couple_margin_mean']:.4f}` | `{r['wrong_pred_entropy']:.4f}` |"
        )

    if pos_analysis["paired_deltas"]:
        lines.extend([
            "",
            "## 2. Within-Trial Paired Comparisons vs Position 0 (Clustered by `content_tid`)",
            "| Comparison | Paired Trials | Fused Delta (95% CI) | Coupling Delta (95% CI) | Prev-Window Pred Agreement |",
            "|---|---:|---:|---:|---:|",
        ])
        for r in pos_analysis["paired_deltas"]:
            ag = f"`{r['adj_prev_pred_agreement']:.4f}`" if not np.isnan(r["adj_prev_pred_agreement"]) else "—"
            lines.append(
                f"| `{r['comparison']}` | {r['n_paired_trials']} | "
                f"`{r['fused_delta']:+.4f}` (`[{r['fused_ci_low']:+.4f}, {r['fused_ci_high']:+.4f}]`) | "
                f"`{r['couple_delta']:+.4f}` (`[{r['couple_ci_low']:+.4f}, {r['couple_ci_high']:+.4f}]`) | {ag} |"
            )

    if pos_analysis["by_fold"]:
        uniq_p = [r["win_pos"] for r in pos_analysis["by_position"]]
        hdr_p = " | ".join([f"Pos `{p}`" for p in uniq_p])
        sep_p = "|".join(["---:" for _ in uniq_p])
        lines.extend([
            "",
            "## 3. Fused Accuracy by Fold × Within-Trial Position",
            f"| Fold | {hdr_p} | Later − Pos0 |",
            f"|---|{sep_p}|---:|",
        ])
        for r in pos_analysis["by_fold"]:
            vals = " | ".join([f"`{r[f'pos_{p}_fused_acc']:.4f}`" for p in uniq_p])
            lines.append(f"| `{r['fold']:02d}` | {vals} | `{r['delta_later_minus_pos0_fused']:+.4f}` |")

    if pos_analysis["by_speaker"]:
        uniq_p = [r["win_pos"] for r in pos_analysis["by_position"]]
        hdr_p = " | ".join([f"Pos `{p}`" for p in uniq_p])
        sep_p = "|".join(["---:" for _ in uniq_p])
        lines.extend([
            "",
            "## 4. Fused Accuracy by Canonical Speaker × Within-Trial Position",
            f"| Speaker | {hdr_p} | Later − Pos0 |",
            f"|---|{sep_p}|---:|",
        ])
        for r in pos_analysis["by_speaker"]:
            vals = " | ".join([f"`{r[f'pos_{p}_fused_acc']:.4f}`" for p in uniq_p])
            lines.append(f"| `{r['target_speaker']}` | {vals} | `{r['delta_later_minus_pos0_fused']:+.4f}` |")

    if pos_analysis["by_listener"]:
        uniq_p = [r["win_pos"] for r in pos_analysis["by_position"]]
        hdr_p = " | ".join([f"Pos `{p}`" for p in uniq_p])
        sep_p = "|".join(["---:" for _ in uniq_p])
        lines.extend([
            "",
            "## 5. Fused Accuracy by Listener × Within-Trial Position",
            f"| Listener | {hdr_p} | Later − Pos0 |",
            f"|---|{sep_p}|---:|",
        ])
        for r in pos_analysis["by_listener"]:
            vals = " | ".join([f"`{r[f'pos_{p}_fused_acc']:.4f}`" for p in uniq_p])
            lines.append(f"| `S{r['subject']:02d}` | {vals} | `{r['delta_later_minus_pos0_fused']:+.4f}` |")

    if pos_analysis["signal_stats"] and len(pos_analysis["signal_stats"][0]) > 2:
        lines.extend([
            "",
            "## 6. EEG & Candidate Audio Envelope Signal Statistics by Position",
            "| Win Pos | EEG RMS | EEG First-2s/Rest RMS | EEG Kurtosis | Raw Aud RMS | Raw Aud First-2s/Rest RMS | Raw Aud First-2s Active | QMatch Inter-Cand |r| |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in pos_analysis["signal_stats"]:
            lines.append(
                f"| `{r['win_pos']}` | "
                f"`{r.get('eeg_rms_mean', float('nan')):.4f}` | "
                f"`{r.get('eeg_first2s_to_rest_rms_ratio', float('nan')):.4f}` | "
                f"`{r.get('eeg_kurtosis_mean', float('nan')):.4f}` | "
                f"`{r.get('raw_aud_rms_mean', float('nan')):.4f}` | "
                f"`{r.get('raw_aud_first2s_to_rest_rms_ratio', float('nan')):.4f}` | "
                f"`{r.get('raw_aud_first2s_active_frac', float('nan')):.4f}` | "
                f"`{r.get('qmatch_inter_cand_abs_corr', float('nan')):.4f}` |"
            )

    return "\n".join(lines)
