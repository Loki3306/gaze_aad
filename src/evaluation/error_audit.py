"""Error-distribution audit utilities for Ref-C AAD (listener, speaker, confusion, window pos)."""
from __future__ import annotations

from typing import Any

import numpy as np


def compute_within_trial_window_positions(
    all_trial_ids: np.ndarray,
    te_idx: np.ndarray,
) -> np.ndarray:
    """Compute 0-based within-trial window index for each window in `te_idx`."""
    pos = np.empty(len(te_idx), dtype=np.int64)
    for k, g_i in enumerate(te_idx):
        tid = all_trial_ids[g_i]
        # Windows for a trial are contiguous in `data["trial_ids"]`
        first_idx = int(np.searchsorted(all_trial_ids, tid, side="left"))
        # Fallback if trial_ids are not sorted globally
        if all_trial_ids[first_idx] != tid:
            matches = np.where(all_trial_ids == tid)[0]
            pos[k] = int(np.where(matches == g_i)[0][0])
        else:
            pos[k] = int(g_i - first_idx)
    return pos


def build_error_audit_tables(
    folds: np.ndarray,
    window_idx: np.ndarray,
    subjects: np.ndarray,
    content_tids: np.ndarray,
    win_pos_in_trial: np.ndarray,
    spk_of_slot: np.ndarray,
    true_slots: np.ndarray,
    pred_slots_fused: np.ndarray,
    pred_slots_couple: np.ndarray,
    pred_slots_zero: np.ndarray,
    n_classes: int = 4,
) -> dict[str, Any]:
    """Build per-window, listener, speaker, 4x4 confusion, trial, and window-position tables."""
    n_tot = len(true_slots)
    row_i = np.arange(n_tot)
    true_spk = spk_of_slot[row_i, true_slots]
    pred_spk_fused = spk_of_slot[row_i, pred_slots_fused]
    pred_spk_couple = spk_of_slot[row_i, pred_slots_couple]
    pred_spk_zero = spk_of_slot[row_i, pred_slots_zero]

    corr_fused = (pred_spk_fused == true_spk).astype(np.float64)
    corr_couple = (pred_spk_couple == true_spk).astype(np.float64)
    corr_zero = (pred_spk_zero == true_spk).astype(np.float64)

    # 1. Per-window records (for paired listener/window comparisons against future models)
    per_window_rows = [
        {
            "fold": int(folds[i]),
            "window_idx": int(window_idx[i]),
            "subject": int(subjects[i]),
            "content_tid": str(content_tids[i]),
            "win_pos_in_trial": int(win_pos_in_trial[i]),
            "true_spk": int(true_spk[i]),
            "pred_spk_fused": int(pred_spk_fused[i]),
            "pred_spk_couple": int(pred_spk_couple[i]),
            "pred_spk_zero": int(pred_spk_zero[i]),
            "correct_fused": int(corr_fused[i]),
            "correct_couple": int(corr_couple[i]),
        }
        for i in range(n_tot)
    ]

    # 2. Accuracy by listener (16 listeners) + fold-level variance per listener
    uniq_folds = sorted(np.unique(folds).tolist())
    listener_rows: list[dict[str, Any]] = []
    for sid in sorted(np.unique(subjects).tolist()):
        m = subjects == sid
        fold_accs = [float(np.mean(corr_fused[m & (folds == f)])) for f in uniq_folds if np.any(m & (folds == f))]
        listener_rows.append({
            "subject": int(sid),
            "n_windows": int(np.sum(m)),
            "fused_acc": float(np.mean(corr_fused[m])),
            "couple_acc": float(np.mean(corr_couple[m])),
            "zero_acc": float(np.mean(corr_zero[m])),
            "delta_vs_zero": float(np.mean(corr_fused[m]) - np.mean(corr_zero[m])),
            "fold_acc_std": float(np.std(fold_accs)) if fold_accs else float("nan"),
            "fold_acc_min": float(np.min(fold_accs)) if fold_accs else float("nan"),
            "fold_acc_max": float(np.max(fold_accs)) if fold_accs else float("nan"),
        })

    # 3. Accuracy by target speaker (0..3)
    speaker_rows: list[dict[str, Any]] = []
    for spk in range(n_classes):
        m = true_spk == spk
        speaker_rows.append({
            "target_speaker": int(spk),
            "n_windows": int(np.sum(m)),
            "fused_acc": float(np.mean(corr_fused[m])) if np.any(m) else float("nan"),
            "couple_acc": float(np.mean(corr_couple[m])) if np.any(m) else float("nan"),
            "pred_rate_fused": float(np.mean(pred_spk_fused == spk)),
            "pred_rate_couple": float(np.mean(pred_spk_couple == spk)),
        })

    # 4. Full 4x4 speaker confusion matrix (pooled)
    confusion_rows: list[dict[str, Any]] = []
    for t_s in range(n_classes):
        tm = true_spk == t_s
        sup = int(np.sum(tm))
        row: dict[str, Any] = {"true_speaker": int(t_s), "support": sup}
        for p_s in range(n_classes):
            cnt = int(np.sum(tm & (pred_spk_fused == p_s)))
            row[f"pred_{p_s}"] = cnt
            row[f"rate_{p_s}"] = float(cnt / sup) if sup > 0 else float("nan")
        confusion_rows.append(row)

    # 5. Accuracy by within-trial window position (0..4)
    win_pos_rows: list[dict[str, Any]] = []
    for wp in sorted(np.unique(win_pos_in_trial).tolist()):
        m = win_pos_in_trial == wp
        win_pos_rows.append({
            "win_pos_in_trial": int(wp),
            "n_windows": int(np.sum(m)),
            "fused_acc": float(np.mean(corr_fused[m])),
            "couple_acc": float(np.mean(corr_couple[m])),
        })

    # 6. Accuracy by content trial (tid)
    trial_rows: list[dict[str, Any]] = []
    for tid in sorted(np.unique(content_tids).tolist()):
        m = content_tids == tid
        trial_rows.append({
            "content_tid": str(tid),
            "target_speaker": int(true_spk[m][0]),
            "n_windows": int(np.sum(m)),
            "fused_acc": float(np.mean(corr_fused[m])),
            "couple_acc": float(np.mean(corr_couple[m])),
        })

    # Summary variance stats
    per_fold_accs = [float(np.mean(corr_fused[folds == f])) for f in uniq_folds]
    per_listener_accs = [r["fused_acc"] for r in listener_rows]
    summary_stats = {
        "n_windows": int(n_tot),
        "pooled_fused_acc": float(np.mean(corr_fused)),
        "pooled_couple_acc": float(np.mean(corr_couple)),
        "fold_acc_mean": float(np.mean(per_fold_accs)),
        "fold_acc_std": float(np.std(per_fold_accs)),
        "listener_acc_mean": float(np.mean(per_listener_accs)),
        "listener_acc_std": float(np.std(per_listener_accs)),
        "listener_acc_min": float(np.min(per_listener_accs)),
        "listener_acc_max": float(np.max(per_listener_accs)),
    }

    return {
        "summary": summary_stats,
        "per_window": per_window_rows,
        "by_listener": listener_rows,
        "by_speaker": speaker_rows,
        "confusion_matrix": confusion_rows,
        "by_win_pos": win_pos_rows,
        "by_trial": trial_rows,
    }


def format_error_audit_markdown(audit_tables: dict[str, Any], title: str = "Ref-C Error-Distribution Audit") -> str:
    """Render a concise Markdown report for the error-distribution audit."""
    st = audit_tables["summary"]
    lines = [
        f"# {title}",
        "",
        "## 1. Overall & Variance Summary",
        f"- Pooled 10s window accuracy: fused=`{st['pooled_fused_acc']:.4f}`, coupling=`{st['pooled_couple_acc']:.4f}` (`n={st['n_windows']}`).",
        f"- Per-fold accuracy: mean=`{st['fold_acc_mean']:.4f}`, std=`{st['fold_acc_std']:.4f}`.",
        f"- Per-listener accuracy: mean=`{st['listener_acc_mean']:.4f}`, std=`{st['listener_acc_std']:.4f}`, range=`[{st['listener_acc_min']:.4f}, {st['listener_acc_max']:.4f}]`.",
        "",
        "## 2. Accuracy by Target Speaker (Canonical IDs 0-3)",
        "| Speaker | Windows | Fused Acc | Coupling Acc | Fused Pred Rate |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in audit_tables["by_speaker"]:
        lines.append(
            f"| `{r['target_speaker']}` | {r['n_windows']} | `{r['fused_acc']:.4f}` | `{r['couple_acc']:.4f}` | `{r['pred_rate_fused']:.4f}` |"
        )

    lines += [
        "",
        "## 3. Full 4x4 Speaker Confusion Matrix (Row=True, Col=Predicted)",
        "| True \\ Pred | `0` | `1` | `2` | `3` | Support |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in audit_tables["confusion_matrix"]:
        lines.append(
            f"| `{r['true_speaker']}` | {r['pred_0']} ({r['rate_0']:.2%}) | {r['pred_1']} ({r['rate_1']:.2%}) | "
            f"{r['pred_2']} ({r['rate_2']:.2%}) | {r['pred_3']} ({r['rate_3']:.2%}) | {r['support']} |"
        )

    lines += [
        "",
        "## 4. Accuracy by Within-Trial Window Position",
        "| Window Pos | Windows | Fused Acc | Coupling Acc |",
        "|---|---:|---:|---:|",
    ]
    for r in audit_tables["by_win_pos"]:
        lines.append(f"| `{r['win_pos_in_trial']}` | {r['n_windows']} | `{r['fused_acc']:.4f}` | `{r['couple_acc']:.4f}` |")

    lines += [
        "",
        "## 5. Accuracy by Listener (16 Listeners)",
        "| Subject | Windows | Fused Acc | Coupling Acc | Zero Acc | Delta vs Zero | Fold Std |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in audit_tables["by_listener"]:
        lines.append(
            f"| `S{r['subject']:02d}` | {r['n_windows']} | `{r['fused_acc']:.4f}` | `{r['couple_acc']:.4f}` | "
            f"`{r['zero_acc']:.4f}` | `{r['delta_vs_zero']:+.4f}` | `{r['fold_acc_std']:.4f}` |"
        )
    return "\n".join(lines)
