"""Experiment A2: Within-window contrastive & hard-negative pairwise ranking objectives."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from src.models.maestro_losses import total_loss


def within_window_contrastive_loss(
    couple_logits: torch.Tensor,
    label: torch.Tensor,
    tau: float = 1.0,
    smoothing: float = 0.05,
) -> torch.Tensor:
    """InfoNCE directly on pure EEG-audio `couple_logits` (B, K) against competing speakers."""
    return F.cross_entropy(couple_logits / tau, label, label_smoothing=smoothing)


def hard_negative_ranking_loss(
    couple_logits: torch.Tensor,
    label: torch.Tensor,
    margin: float = 0.5,
    beta: float = 0.5,
) -> torch.Tensor:
    """Smooth pairwise margin ranking separating attended speaker from 3 competing talkers."""
    B, K = couple_logits.shape
    pos = couple_logits[torch.arange(B, device=couple_logits.device), label].unsqueeze(1)
    mask = F.one_hot(label, num_classes=K).bool()
    neg = couple_logits.masked_select(~mask).view(B, K - 1)
    return F.softplus((margin - (pos - neg)) / beta).mean()


def wave1_total_loss(
    out: dict[str, Any],
    label: torch.Tensor,
    subject: torch.Tensor,
    head: Any,
    cfg: dict[str, Any] | None = None,
    spk_label: torch.Tensor | None = None,
    lambda_nce: float = 0.0,
    lambda_rank: float = 0.0,
    nce_tau: float = 1.0,
    rank_margin: float = 0.5,
    trial_id: torch.Tensor | None = None,
    loss_mode: str = "L1",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Official `total_loss` plus optional A2 within-window NCE, hard-negative ranking, and L0-L4 modes."""
    if loss_mode not in ("L0", "L1", "L2", "L3", "L4"):
        raise ValueError(f"Unknown loss_mode '{loss_mode}'. Expected L0, L1, L2, L3, or L4.")
    cfg_eff = dict(cfg or {})
    trial_eff = trial_id if loss_mode in ("L2", "L3", "L4") else None
    if loss_mode == "L4":
        cfg_eff["w_clip"] = 0.0
    lambda_nce_eff = 0.0 if loss_mode in ("L0", "L2") else float(lambda_nce)

    loss, parts = total_loss(
        out,
        label,
        subject,
        head,
        cfg=cfg_eff,
        spk_label=spk_label,
        trial_id=trial_eff,
    )
    couple_logits = out.get("couple_logits")
    if couple_logits is not None:
        if lambda_nce_eff > 0:
            v_nce = within_window_contrastive_loss(couple_logits, label, tau=nce_tau)
            loss = loss + lambda_nce_eff * v_nce
            parts["within_nce"] = float(v_nce.detach())
        if lambda_rank > 0:
            v_rank = hard_negative_ranking_loss(couple_logits, label, margin=rank_margin)
            loss = loss + lambda_rank * v_rank
            parts["hard_rank"] = float(v_rank.detach())
    parts["total"] = float(loss.detach())
    return loss, parts
