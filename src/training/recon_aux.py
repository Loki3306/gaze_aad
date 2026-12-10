"""EEG-to-speech-envelope reconstruction auxiliary head and PCC losses (Exp G1)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class EnvelopeReconstructionHead(nn.Module):
    """Lightweight temporal conv head predicting 64 Hz envelope from `brain_enc` only.

    Never receives audio, speaker identity, or attended-label inputs.
    """

    def __init__(self, d_in: int = 16, hidden: int = 16, kernel_size: int = 5):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd for symmetric alignment, got {kernel_size}")
        pad = (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(d_in, hidden, kernel_size=kernel_size, padding=pad)
        self.norm = nn.LayerNorm(hidden)
        self.act = nn.GELU()
        self.conv2 = nn.Conv1d(hidden, 1, kernel_size=1)

    def forward(self, brain_enc: torch.Tensor) -> torch.Tensor:
        """Map `(B, T_crop, D)` `brain_enc` -> `(B, T_crop)` predicted envelope."""
        x = self.conv1(brain_enc.transpose(1, 2))  # (B, H, T_crop)
        x = self.norm(x.transpose(1, 2)).transpose(1, 2)
        x = self.act(x)
        return self.conv2(x).squeeze(1)


def safe_pearson_corr_candidates(
    pred: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor | None = None,
    eps: float = 1e-8,
    norm_tol: float = 1e-4,
) -> torch.Tensor:
    """Compute per-sample, per-candidate Pearson correlation `(B, K)` safely.

    Args:
        pred: `(B, T)` predicted envelope.
        targets: `(B, K, T)` candidate envelopes (detached).
        mask: Optional `(B, T)` validity mask (1=valid, 0=masked).
    """
    if pred.ndim != 2:
        raise ValueError(f"Expected pred shape (B, T), got {tuple(pred.shape)}")
    if targets.ndim != 3 or targets.shape[0] != pred.shape[0] or targets.shape[2] != pred.shape[1]:
        raise ValueError(
            f"Expected targets shape ({pred.shape[0]}, K, {pred.shape[1]}), got {tuple(targets.shape)}"
        )
    if not torch.isfinite(pred).all() or not torch.isfinite(targets).all():
        raise ValueError("Non-finite values detected in reconstruction pred or targets.")

    p = pred.unsqueeze(1)  # (B, 1, T)
    t = targets.detach()   # (B, K, T)
    if mask is not None:
        if mask.shape != pred.shape:
            raise ValueError(f"Expected mask shape {tuple(pred.shape)}, got {tuple(mask.shape)}")
        w = mask.to(dtype=pred.dtype).unsqueeze(1)  # (B, 1, T)
        denom_t = w.sum(dim=-1, keepdim=True).clamp(min=1.0)
        p_mean = (p * w).sum(dim=-1, keepdim=True) / denom_t
        t_mean = (t * w).sum(dim=-1, keepdim=True) / denom_t
        p_c = (p - p_mean) * w
        t_c = (t - t_mean) * w
    else:
        p_c = p - p.mean(dim=-1, keepdim=True)
        t_c = t - t.mean(dim=-1, keepdim=True)

    num = (p_c * t_c).sum(dim=-1)  # (B, K)
    p_norm = torch.sqrt((p_c * p_c).sum(dim=-1).clamp(min=0.0))
    t_norm = torch.sqrt((t_c * t_c).sum(dim=-1).clamp(min=0.0))
    valid = (p_norm > norm_tol) & (t_norm > norm_tol)
    corr = torch.where(valid, num / (p_norm * t_norm).clamp(min=eps), torch.zeros_like(num))
    return corr.clamp(-1.0, 1.0)


def compute_reconstruction_loss(
    pred_env: torch.Tensor,
    aligned_cands: torch.Tensor,
    label: torch.Tensor,
    mode: str = "delta_pcc",
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute `attended_pcc` (`1 - rho_a`) or `delta_pcc` (`-rho_a + mean(rho_u)`)."""
    if mode not in ("attended_pcc", "delta_pcc"):
        raise ValueError(f"Unknown recon_loss_mode '{mode}'. Expected 'attended_pcc' or 'delta_pcc'.")

    bsz, k_cands, _ = aligned_cands.shape
    if k_cands < 2:
        raise ValueError(f"Need >= 2 candidates for reconstruction loss, got {k_cands}")

    corrs = safe_pearson_corr_candidates(pred_env, aligned_cands, mask=mask)  # (B, K)
    rho_att = corrs.gather(1, label.unsqueeze(1)).squeeze(1)  # (B,)

    slot_idx = torch.arange(k_cands, device=corrs.device).unsqueeze(0).expand(bsz, k_cands)
    unatt_mask = slot_idx != label.unsqueeze(1)
    rho_unatt_all = corrs[unatt_mask].view(bsz, k_cands - 1)
    rho_unatt_mean = rho_unatt_all.mean(dim=1)  # (B,)

    if mode == "attended_pcc":
        loss_vec = 1.0 - rho_att
    else:
        loss_vec = -rho_att + rho_unatt_mean

    loss = loss_vec.mean()
    rank_acc = float((corrs.argmax(dim=1) == label).float().mean().item())
    diag: dict[str, float] = {
        "recon_loss": float(loss.item()),
        "recon_rho_attended": float(rho_att.mean().item()),
        "recon_rho_unattended": float(rho_unatt_mean.mean().item()),
        "recon_delta_pcc": float((rho_att - rho_unatt_mean).mean().item()),
        "recon_rank_acc": rank_acc,
        "recon_pred_mean": float(pred_env.mean().item()),
        "recon_pred_std": float(pred_env.std().item()),
    }
    return loss, diag
