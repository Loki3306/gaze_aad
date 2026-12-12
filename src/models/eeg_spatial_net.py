"""Strictly causal bilateral spatial EEG encoder for Stage 3.3 factorized AAD decoding.

Channel layout (exact `FROZEN_H1B_CHANNELS` order):
  - Left hemisphere  (`LEFT_IDX = (0, 1, 2)`):  `FC5, T7, CP5`
  - Right hemisphere (`RIGHT_IDX = (3, 4, 5)`): `FC6, T8, CP6`

Shared weights process Left and Right hemispheres causally to yield `E_L, E_R` in `R^D`,
then form the explicit bilateral spatial representation:
    `E_spatial = [E_L + E_R, E_L - E_R, E_L * E_R]`  (shape `R^{3D}`)
capturing bilateral common activity, hemispheric lateralization, and cross-hemisphere
interaction.

Guarantees:
  - 100% strictly causal (`CausalConv1dBlock` with per-frame `CausalChannelGroupNorm`).
  - Exact zero-input neutrality (`bias=False` on all convs/heads -> `zero_eeg` yields `0.0` logits).
  - Compact (<15k params) for 16 subjects / 64 content trials per inner fold.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.imu_dual_path_tcn import CausalTCNPath

LEFT_CH_IDX: tuple[int, int, int] = (0, 1, 2)
RIGHT_CH_IDX: tuple[int, int, int] = (3, 4, 5)


class BilateralSpatialEEGNet(nn.Module):
    """Shared-weight Left/Right causal TCN with `[E_L+E_R, E_L-E_R, E_L*E_R]` interaction."""

    def __init__(
        self,
        hemi_dim: int = 12,
        kernel_sizes: tuple[int, ...] = (5, 11, 21),
        dilations: tuple[int, ...] = (1, 2, 4),
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.hemi_encoder = CausalTCNPath(
            in_channels=3,
            hidden_dim=hemi_dim,
            kernel_sizes=kernel_sizes,
            dilations=dilations,
            dropout=dropout,
        )
        spatial_dim = hemi_dim * 3
        self.drop = nn.Dropout(p=float(dropout))
        # bias=False guarantees exact 0.0 logits under zero_eeg
        self.hemi_head = nn.Linear(spatial_dim, 2, bias=False)
        self.ecc_head = nn.Linear(spatial_dim, 2, bias=False)
        self.spk_head = nn.Linear(spatial_dim, 4, bias=False)

    def encode_bilateral(self, eeg_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(e_spatial, e_left, e_right)` from `(B, T, 6)` EEG."""
        xl = eeg_w[:, :, list(LEFT_CH_IDX)]
        xr = eeg_w[:, :, list(RIGHT_CH_IDX)]
        el = self.hemi_encoder(xl)
        er = self.hemi_encoder(xr)
        e_spatial = torch.cat([el + er, el - er, el * er], dim=-1)
        return e_spatial, el, er

    def forward(self, eeg_w: torch.Tensor) -> dict[str, torch.Tensor]:
        e_spatial, el, er = self.encode_bilateral(eeg_w)
        ed = self.drop(e_spatial)
        return {
            "e_spatial": e_spatial,
            "e_left": el,
            "e_right": er,
            "logits_hemi": self.hemi_head(ed),
            "logits_ecc": self.ecc_head(ed),
            "logits_spk": self.spk_head(ed),
        }
