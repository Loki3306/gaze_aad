"""Cross-Modal Dynamic Candidate AAD Selector (`CrossModalDynamicAADNet`, ~28k params).

Upgrades `DynamicCandidateAADNet` with three candidate-permutation-equivariant mechanisms:
  1. Dynamic `ea_reliability_gate` conditioned on `[q_gaze, q_doa, q_imu, ea_margin, ea_std, imu_motion]`
     instead of a static `log_ea_scale` (down-weights noisy EEG during active turns/saccades).
  2. Full 8-ch `imu_rel_tcn` (`compute_imu_candidate_relative_sequence` with `imu_rel_yaw`).
  3. Zero-init Candidate-Equivariant Cross-Modal Self-Attention (`K` speaker tokens) combining
     `[s_ea, s_gaze, s_imu, q_vec, rel_feats]` so competing speakers are scored contextually.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.dynamic_candidate_aad import DynamicCandidateAADNet


class CrossModalDynamicAADNet(nn.Module):
    """Cross-modal `EEG + Gaze + IMU` candidate selector with dynamic EA gating and set-attention."""

    def __init__(
        self,
        *,
        rel_dim: int = 14,
        rel_seq_ch: int = 11,
        imu_rel_seq_ch: int = 8,
        d_token: int = 24,
        n_heads: int = 4,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.base = DynamicCandidateAADNet(
            rel_dim=rel_dim,
            use_imu_encoder=True,
            use_rel_tcn=True,
            rel_seq_ch=rel_seq_ch,
            use_imu_rel_tcn=True,
            imu_rel_seq_ch=imu_rel_seq_ch,
        )
        # Dynamic EA reliability gate: [q_gaze, q_doa, q_imu, ea_margin, ea_std, head_motion]
        self.ea_reliability_gate = nn.Sequential(
            nn.Linear(6, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        nn.init.zeros_(self.ea_reliability_gate[-1].weight)
        nn.init.zeros_(self.ea_reliability_gate[-1].bias)

        # Candidate-equivariant cross-modal set-attention across K speaker tokens
        in_tok_dim = 6 + int(rel_dim)
        self.tok_in = nn.Sequential(
            nn.Linear(in_tok_dim, d_token),
            nn.LayerNorm(d_token),
            nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=d_token * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.set_attn = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.res_head = nn.Linear(d_token, 1)
        nn.init.zeros_(self.res_head.weight)
        nn.init.zeros_(self.res_head.bias)

    @property
    def rel_tcn(self) -> nn.Module | None:
        return self.base.rel_tcn

    @property
    def imu_rel_tcn(self) -> nn.Module | None:
        return self.base.imu_rel_tcn

    @property
    def rel_dim(self) -> int:
        return int(self.base.rel_dim)

    def forward(
        self,
        *,
        rel_feats: torch.Tensor,
        ea_logits: torch.Tensor | None = None,
        eeg: torch.Tensor | None = None,
        audio: list[torch.Tensor] | None = None,
        rel_seq: torch.Tensor | None = None,
        imu_rel_seq: torch.Tensor | None = None,
        imu_slow: torch.Tensor | None = None,
        imu_fast: torch.Tensor | None = None,
        has_imu: torch.Tensor | None = None,
        cand_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        out = self.base(
            ea_logits=ea_logits,
            eeg=eeg,
            audio=audio,
            rel_feats=rel_feats,
            rel_seq=rel_seq,
            imu_rel_seq=imu_rel_seq,
            imu_slow=imu_slow,
            imu_fast=imu_fast,
            has_imu=has_imu,
            cand_mask=cand_mask,
        )
        bsz, n_cand, _ = rel_feats.shape
        mask = torch.ones((bsz, n_cand), dtype=torch.bool, device=rel_feats.device) if cand_mask is None else cand_mask.bool()
        maskf = mask.to(rel_feats.dtype)

        s_ea = out["s_ea"]  # (B, K)
        s_gaze_g = out["alpha_gaze"] * out["s_gaze"]
        s_imu_g = out["alpha_imu"] * out["s_imu"]

        # Permutation-invariant EA sharpness + head motion descriptors (active slots only)
        n_act = maskf.sum(dim=1, keepdim=True).clamp(min=1.0)
        ea_sorted, _ = torch.sort(s_ea.masked_fill(~mask, -1e4), dim=1, descending=True)
        ea_margin = (ea_sorted[:, 0] - ea_sorted[:, 1]).clamp(min=0.0).unsqueeze(1).expand(bsz, n_cand)
        ea_mean = (s_ea * maskf).sum(dim=1, keepdim=True) / n_act
        ea_std = torch.sqrt((((s_ea - ea_mean) ** 2) * maskf).sum(dim=1, keepdim=True) / n_act + 1e-8).expand(bsz, n_cand)
        q_gaze = rel_feats[:, :, 11].clamp(0.0, 1.0)
        q_doa = rel_feats[:, :, 12].clamp(0.0, 1.0)
        q_imu = rel_feats[:, :, 13].clamp(0.0, 1.0)
        head_motion = rel_feats[:, :, 6].clamp(-5.0, 5.0)

        ea_gate_in = torch.stack([q_gaze, q_doa, q_imu, ea_margin, ea_std, head_motion], dim=-1)
        alpha_ea = (2.0 * torch.sigmoid(self.ea_reliability_gate(ea_gate_in).squeeze(-1))) * maskf
        s_ea_dyn = alpha_ea * s_ea

        tok_raw = torch.cat(
            [
                s_ea_dyn.unsqueeze(-1),
                s_gaze_g.unsqueeze(-1),
                s_imu_g.unsqueeze(-1),
                out["alpha_gaze"].unsqueeze(-1),
                out["alpha_imu"].unsqueeze(-1),
                alpha_ea.unsqueeze(-1),
                rel_feats,
            ],
            dim=-1,
        )
        h_tok = self.tok_in(tok_raw)
        h_ctx = self.set_attn(h_tok, src_key_padding_mask=(~mask if cand_mask is not None else None))
        s_res = self.res_head(h_ctx).squeeze(-1) * maskf

        logits = s_ea_dyn + s_gaze_g + s_imu_g + s_res
        if cand_mask is not None:
            logits = logits.masked_fill(~mask, -1e4)
        out["alpha_ea"] = alpha_ea
        out["logits"] = logits
        out["probs"] = F.softmax(logits / self.base.temperature.clamp(min=0.05), dim=-1)
        if cand_mask is not None:
            out["probs"] = out["probs"] * maskf
        return out
