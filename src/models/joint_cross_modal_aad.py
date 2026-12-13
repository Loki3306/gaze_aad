"""Stage 3.4: Joint Temporal Cross-Modal EEG+IMU Network (`JointTemporalCrossModalNet`).

ONE bilateral EEG spatial encoder + ONE dual-path world-yaw IMU trajectory encoder,
aligned over 4 causal 2.5-second temporal segments (`[0:160], [160:320], [320:480], [480:640]`)
inside each 10-second (640-sample @ 64 Hz) window.

Architecture:
  1. EEG branch (`6 ch`: `FC5, T7, CP5 | FC6, T8, CP6`): shared-weight L/R causal TCN producing
     `E_L(t), E_R(t)` -> 4 segment tokens `E_seg = [E_L+E_R, E_L-E_R, E_L*E_R]` in `R^{3D}`.
     (Honest physiological note: temporal electrodes capture passive EEG + corneo-retinal EOG!)
  2. IMU branch (`slow=9 ch` world-vertical yaw, `fast=12 ch` world-vertical rate/excursion):
     dual-path causal TCN producing 4 segment tokens `I_seg = [I_slow, I_fast]` in `R^{2H}`.
  3. Per-segment cross-modal interaction (`s = 0..3`):
     `h_c = [h_e, h_i, h_e * h_i, h_e - h_i]` -> causal gated temporal self-attention across
     the 4 aligned 2.5 s tokens (upper-triangular mask: segment `s` attends only to `0..s`).
  4. Joint factorized spatial decoder:
     Outputs `logits_hemi (2)`, `logits_ecc (2)`, `logits_4spk (4)`, and combined
     `logits_joint = logits_4spk + factorized_to_4(logits_hemi, logits_ecc)`.

Guarantees:
  - 100% strictly causal convolutions, per-frame `CausalChannelGroupNorm`, and causal token attention.
  - Exact zero-input neutrality: `zero_eeg + zero_imu` -> `max |logits| == 0.0` (exact 25% chance).
  - Explicit `has_imu` mask zeros the IMU tokens cleanly when sensor is missing or dropped.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.eeg_spatial_net import LEFT_CH_IDX, RIGHT_CH_IDX
from src.models.imu_dual_path_tcn import CausalTCNPath

N_SEGMENTS = 4


class CausalSegmentSelfAttention(nn.Module):
    """Lightweight single-head strictly causal self-attention over `S=4` 2.5 s tokens."""

    def __init__(self, dim: int, dropout: float = 0.20) -> None:
        super().__init__()
        self.dim = int(dim)
        self.scale = float(dim) ** -0.5
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.drop = nn.Dropout(p=float(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, S, D)
        s_len = x.shape[1]
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, S, S)
        # Strictly causal mask: token i cannot attend to future token j > i
        mask = torch.triu(torch.ones(s_len, s_len, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask.unsqueeze(0), -1e4)
        attn = self.drop(torch.softmax(scores, dim=-1))
        out = self.out_proj(torch.matmul(attn, v))
        return x + out


def _factorized_to_4spk_torch(logits_hemi: torch.Tensor, logits_ecc: torch.Tensor) -> torch.Tensor:
    """MAESTRO spatial lattice: S1=(L,Out), S2=(L,In), S3=(R,In), S4=(R,Out)."""
    dh = (logits_hemi[:, 1] - logits_hemi[:, 0]).unsqueeze(-1)  # Right - Left
    de = (logits_ecc[:, 1] - logits_ecc[:, 0]).unsqueeze(-1)    # Outer - Inner
    sh = torch.tensor([[-0.5, -0.5, +0.5, +0.5]], device=logits_hemi.device, dtype=logits_hemi.dtype)
    se = torch.tensor([[+0.5, -0.5, -0.5, +0.5]], device=logits_ecc.device, dtype=logits_ecc.dtype)
    return 0.5 * (dh * sh + de * se)


class JointTemporalCrossModalNet(nn.Module):
    """Single joint temporal cross-modal EEG+IMU network with causal 2.5 s segment fusion."""

    def __init__(
        self,
        slow_in_ch: int = 9,
        fast_in_ch: int = 12,
        eeg_hemi_dim: int = 12,
        imu_path_dim: int = 16,
        token_dim: int = 24,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.eeg_hemi_enc = CausalTCNPath(
            in_channels=3,
            hidden_dim=eeg_hemi_dim,
            kernel_sizes=(5, 11, 21),
            dilations=(1, 2, 4),
            dropout=dropout,
        )
        self.imu_slow_enc = CausalTCNPath(
            in_channels=slow_in_ch,
            hidden_dim=imu_path_dim,
            kernel_sizes=(7, 15, 31),
            dilations=(1, 2, 4),
            dropout=dropout,
        )
        self.imu_fast_enc = CausalTCNPath(
            in_channels=fast_in_ch,
            hidden_dim=imu_path_dim,
            kernel_sizes=(3, 7, 15),
            dilations=(1, 2, 4),
            dropout=dropout,
        )

        # bias=False everywhere preserves exact zero-input neutrality
        self.eeg_tok_proj = nn.Linear(eeg_hemi_dim * 3, token_dim, bias=False)
        self.imu_tok_proj = nn.Linear(imu_path_dim * 2, token_dim, bias=False)
        # Cross-modal token interaction: [h_e, h_i, h_e * h_i, h_e - h_i]
        self.cross_proj = nn.Sequential(
            nn.Linear(token_dim * 4, token_dim, bias=False),
            nn.GELU(),
            nn.Dropout(p=float(dropout)),
        )
        self.temporal_attn = CausalSegmentSelfAttention(token_dim, dropout=dropout)
        self.head_drop = nn.Dropout(p=float(dropout))

        # Joint decoder pools [mean_seg, last_seg] -> 2 * token_dim
        dec_in = token_dim * 2
        self.hemi_head = nn.Linear(dec_in, 2, bias=False)
        self.ecc_head = nn.Linear(dec_in, 2, bias=False)
        self.spk_head = nn.Linear(dec_in, 4, bias=False)

        # Auxiliary single-modality heads (keep each encoder independently informative)
        self.eeg_aux_head = nn.Linear(token_dim, 4, bias=False)
        self.imu_aux_head = nn.Linear(token_dim, 4, bias=False)

    def _seg_pool(self, h_bt: torch.Tensor) -> torch.Tensor:
        """Mean-pool `(B, C, T)` into `4` aligned causal 2.5 s tokens `(B, 4, C)`."""
        b, c, t = h_bt.shape
        seg = t // N_SEGMENTS
        return h_bt[:, :, : N_SEGMENTS * seg].view(b, c, N_SEGMENTS, seg).mean(dim=-1).transpose(1, 2)

    def forward(
        self,
        eeg_w: torch.Tensor,
        slow_w: torch.Tensor,
        fast_w: torch.Tensor,
        has_imu: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        # 1. Bilateral causal EEG tokens (B, 4, token_dim)
        el = self._seg_pool(self.eeg_hemi_enc.forward_temporal(eeg_w[:, :, list(LEFT_CH_IDX)]))
        er = self._seg_pool(self.eeg_hemi_enc.forward_temporal(eeg_w[:, :, list(RIGHT_CH_IDX)]))
        e_seg = torch.cat([el + er, el - er, el * er], dim=-1)
        h_e = self.eeg_tok_proj(e_seg)  # (B, 4, D)

        # 2. Dual-path causal IMU tokens (B, 4, token_dim), strictly masked by has_imu
        i_sl = self._seg_pool(self.imu_slow_enc.forward_temporal(slow_w))
        i_fa = self._seg_pool(self.imu_fast_enc.forward_temporal(fast_w))
        h_i = self.imu_tok_proj(torch.cat([i_sl, i_fa], dim=-1))  # (B, 4, D)
        if has_imu is not None:
            h_i = h_i * has_imu.to(h_i.dtype).view(-1, 1, 1)

        # 3. Cross-modal interaction + causal self-attention across 4 segments
        h_cat = torch.cat([h_e, h_i, h_e * h_i, h_e - h_i], dim=-1)
        h_tok = self.cross_proj(h_cat)
        h_tok = self.temporal_attn(h_tok)  # (B, 4, D)

        # 4. Pool [mean across 4 segments, final segment]
        h_dec = self.head_drop(torch.cat([h_tok.mean(dim=1), h_tok[:, -1, :]], dim=-1))
        lg_h = self.hemi_head(h_dec)
        lg_e = self.ecc_head(h_dec)
        lg_4 = self.spk_head(h_dec)
        lg_joint = lg_4 + _factorized_to_4spk_torch(lg_h, lg_e)

        return {
            "logits_joint": lg_joint,
            "logits_4spk": lg_4,
            "logits_hemi": lg_h,
            "logits_ecc": lg_e,
            "logits_eeg_aux": self.eeg_aux_head(self.head_drop(h_e.mean(dim=1))),
            "logits_imu_aux": self.imu_aux_head(self.head_drop(h_i.mean(dim=1))),
        }
