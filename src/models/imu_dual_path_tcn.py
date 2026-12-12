"""Dual-path multi-scale causal residual TCN for Stage 3.1B head-mounted IMU encoding.

Separates physical roles into:
  - Slow orientation path (`slow_in_ch=8`): gravity unit vector, pitch, roll, relative yaw,
    `bias_valid`, `sample_valid`. Uses larger causal kernels `(7, 15, 31)` with dilations `(1, 2, 4)`.
  - Fast motion path (`fast_in_ch=10`): bias-corrected gyro, dynamic linear acceleration,
    rotation speed, angular-rate jerk, `sample_valid`. Uses sharper causal kernels `(3, 7, 15)`
    with dilations `(1, 2, 4)`.

Guarantees:
  - 100% strictly causal convolutions (left-only padding `dilation * (kernel_size - 1)`).
  - Exact zero-input neutrality: all conv, projection, and classifier layers use `bias=False`
    and `GroupNorm(..., affine=False)` (or scale-only without shift), so zero IMU inputs
    produce EXACT `0.0` embeddings and `0.0` logits (25.00% uniform chance).
  - Compact parameter budget (~25k params) suitable for 16 subjects / 64 content trials per fold.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.imu_sequence_builder import FAST_CHANNELS, SLOW_CHANNELS


class CausalChannelGroupNorm(nn.Module):
    """Per-timestep group normalization across channels ONLY (strictly causal, zero-preserving)."""

    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.num_groups = min(int(num_groups), int(num_channels))
        self.num_channels = int(num_channels)
        self.eps = float(eps)
        assert self.num_channels % self.num_groups == 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T) -> normalize each (g, t) independently across C_g channels (zero future leak!)
        b, c, t = x.shape
        g = self.num_groups
        xg = x.view(b, g, c // g, t)
        rms = torch.sqrt(torch.mean(xg * xg, dim=2, keepdim=True) + self.eps)
        return (xg / rms).view(b, c, t)


class CausalConv1dBlock(nn.Module):
    """Strictly causal dilated 1D residual block with zero-input-preserving normalization."""

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.2,
        n_groups: int = 4,
    ) -> None:
        super().__init__()
        self.pad = int(dilation * (kernel_size - 1))
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=0,
            bias=False,
        )
        # Per-timestep channel RMS norm: strictly causal (no future stats) & exact 0->0
        self.norm = CausalChannelGroupNorm(num_groups=n_groups, num_channels=channels)
        self.drop = nn.Dropout(p=float(dropout))
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.pad(x, (self.pad, 0))
        h = self.conv(h)
        h = self.norm(h)
        h = self.act(h)
        h = self.drop(h)
        return x + h


class CausalTCNPath(nn.Module):
    """One causal multi-scale temporal path mapping `(B, T, C_in)` -> `(B, D_out)`."""

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 16,
        kernel_sizes: tuple[int, ...] = (7, 15, 31),
        dilations: tuple[int, ...] = (1, 2, 4),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        assert len(kernel_sizes) == len(dilations)
        self.in_proj = nn.Conv1d(in_channels, hidden_dim, kernel_size=1, bias=False)
        self.blocks = nn.ModuleList([
            CausalConv1dBlock(hidden_dim, k, d, dropout=dropout)
            for k, d in zip(kernel_sizes, dilations)
        ])
        self.attn_score = nn.Conv1d(hidden_dim, 1, kernel_size=1, bias=False)
        self.out_proj = nn.Linear(hidden_dim * 2, hidden_dim, bias=False)

    def forward_temporal(self, x: torch.Tensor) -> torch.Tensor:
        """Return causal frame-level features `(B, hidden_dim, T)`."""
        # x: (B, T, C_in) -> (B, C_in, T)
        h = self.in_proj(x.transpose(1, 2))
        for blk in self.blocks:
            h = blk(h)
        return h

    def forward(self, x: torch.Tensor, has_imu: torch.Tensor | None = None) -> torch.Tensor:
        h = self.forward_temporal(x)  # (B, H, T)
        # Mean pooling
        h_mean = h.mean(dim=-1)  # (B, H)
        # Learned attention pooling (for exact zero input, h==0 so h_attn==0 regardless of weights)
        w = torch.softmax(self.attn_score(h), dim=-1)  # (B, 1, T)
        h_attn = torch.sum(h * w, dim=-1)  # (B, H)
        out = self.out_proj(torch.cat([h_mean, h_attn], dim=-1))
        if has_imu is not None:
            out = out * has_imu.to(out.dtype).view(-1, 1)
        return out


class DualPathCausalIMUTCN(nn.Module):
    """Dual-path slow-orientation + fast-motion causal TCN with hierarchical spatial heads."""

    def __init__(
        self,
        slow_in_ch: int = len(SLOW_CHANNELS),
        fast_in_ch: int = len(FAST_CHANNELS),
        path_dim: int = 16,
        embed_dim: int = 16,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.slow_path = CausalTCNPath(
            in_channels=slow_in_ch,
            hidden_dim=path_dim,
            kernel_sizes=(7, 15, 31),
            dilations=(1, 2, 4),
            dropout=dropout,
        )
        self.fast_path = CausalTCNPath(
            in_channels=fast_in_ch,
            hidden_dim=path_dim,
            kernel_sizes=(3, 7, 15),
            dilations=(1, 2, 4),
            dropout=dropout,
        )
        self.embed_proj = nn.Sequential(
            nn.Linear(path_dim * 2, embed_dim, bias=False),
            nn.GELU(),
        )
        self.head_drop = nn.Dropout(p=float(dropout))
        # bias=False on all heads guarantees exact 0.0 logits under zero_imu / missing sensor
        self.spk_head = nn.Linear(embed_dim, 4, bias=False)
        self.hemi_head = nn.Linear(embed_dim, 2, bias=False)
        self.ecc_head = nn.Linear(embed_dim, 2, bias=False)

    def encode(
        self,
        slow: torch.Tensor,
        fast: torch.Tensor,
        has_imu: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(h_imu, h_slow, h_fast)` each `(B, D)`."""
        h_slow = self.slow_path(slow, has_imu=has_imu)
        h_fast = self.fast_path(fast, has_imu=has_imu)
        h_imu = self.embed_proj(torch.cat([h_slow, h_fast], dim=-1))
        if has_imu is not None:
            h_imu = h_imu * has_imu.to(h_imu.dtype).view(-1, 1)
        return h_imu, h_slow, h_fast

    def forward(
        self,
        slow: torch.Tensor,
        fast: torch.Tensor,
        has_imu: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        h_imu, h_slow, h_fast = self.encode(slow, fast, has_imu=has_imu)
        h_d = self.head_drop(h_imu)
        return {
            "h_imu": h_imu,
            "h_slow": h_slow,
            "h_fast": h_fast,
            "logits_spk": self.spk_head(h_d),
            "logits_hemi": self.hemi_head(h_d),
            "logits_ecc": self.ecc_head(h_d),
        }
