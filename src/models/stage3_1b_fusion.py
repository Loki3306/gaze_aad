"""Stage 3.1B Phase B residual fusion architectures: M2 (Concat), M3 (Reliability Gate), M4 (FiLM).

All three variants protect the frozen `H1b-Causal v2` EEG-audio coupling logits as an anchor:
    `z_final = w_eeg * z_eeg + delta_z`

Strict missing-sensor & zero-input fallback invariant:
  - Whenever `has_imu == 0` OR `slow == 0 && fast == 0`, `imu_active == 0`, so `delta_z == 0.0`
    EXACTLY and `z_final == w_eeg * z_eeg` bit-for-bit.
  - All IMU-side heads use `bias=False`, preserving exact `0.0` under `zero_imu`.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.imu_dual_path_tcn import DualPathCausalIMUTCN


def _build_eeg_context(z_eeg: torch.Tensor) -> torch.Tensor:
    """Build 6-dim causal EEG confidence context `[p_eeg (4), entropy_norm (1), margin (1)]`."""
    p = torch.softmax(z_eeg, dim=-1)
    p_c = torch.clamp(p, min=1e-7, max=1.0)
    ent = -torch.sum(p_c * torch.log2(p_c), dim=-1, keepdim=True) / 2.0
    top2 = torch.topk(p, k=2, dim=-1).values
    margin = (top2[:, 0:1] - top2[:, 1:2])
    return torch.cat([p, ent, margin], dim=-1)


def _compute_imu_active(h_imu: torch.Tensor, has_imu: torch.Tensor | None) -> torch.Tensor:
    """Return `(B, 1)` float mask that is 0 when sensor is missing OR IMU embedding is identically zero."""
    nonzero = (h_imu.abs().sum(dim=-1, keepdim=True) > 0.0).to(h_imu.dtype)
    if has_imu is None:
        return nonzero
    return nonzero * has_imu.to(h_imu.dtype).view(-1, 1)


class _BaseResidualFusion(nn.Module):
    def __init__(self, imu_encoder: DualPathCausalIMUTCN, dropout: float = 0.25) -> None:
        super().__init__()
        self.imu_encoder = imu_encoder
        self.drop = nn.Dropout(p=float(dropout))
        # Learnable positive EEG anchor scale initialized to 1.0
        self.log_w_eeg = nn.Parameter(torch.zeros(1))

    @property
    def w_eeg(self) -> torch.Tensor:
        return torch.exp(torch.clamp(self.log_w_eeg, -3.0, 3.0))

    def _encode_imu(
        self,
        slow: torch.Tensor,
        fast: torch.Tensor,
        has_imu: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        out_i = self.imu_encoder(slow, fast, has_imu=has_imu)
        h_imu = out_i["h_imu"]
        active = _compute_imu_active(h_imu, has_imu)
        return h_imu, active, out_i


class M2ConcatResidualFusion(_BaseResidualFusion):
    """M2: Concatenation + compact MLP residual on top of frozen `H1b-Causal v2` logits."""

    def __init__(self, imu_encoder: DualPathCausalIMUTCN, embed_dim: int = 16, dropout: float = 0.25) -> None:
        super().__init__(imu_encoder, dropout=dropout)
        # inputs: h_imu (16) + eeg_ctx (6) + t_norm (1) = 23
        in_dim = embed_dim + 6 + 1
        self.res_mlp = nn.Sequential(
            nn.Linear(in_dim, 24, bias=True),
            nn.GELU(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(24, 4, bias=False),
        )
        # Small residual init so training starts near H1b anchor
        nn.init.normal_(self.res_mlp[-1].weight, std=0.05)

    def forward(
        self,
        z_eeg: torch.Tensor,
        slow: torch.Tensor,
        fast: torch.Tensor,
        t_norm: torch.Tensor,
        has_imu: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        h_imu, active, out_i = self._encode_imu(slow, fast, has_imu)
        eeg_ctx = _build_eeg_context(z_eeg)
        tn = t_norm.to(z_eeg.dtype).view(-1, 1)
        x = torch.cat([self.drop(h_imu), eeg_ctx, tn], dim=-1)
        delta_z = active * (self.res_mlp(x) + 0.5 * out_i["logits_spk"])
        z_anchor = self.w_eeg * z_eeg
        return {
            "logits_fused": z_anchor + delta_z,
            "logits_eeg_anchor": z_anchor,
            "logits_imu": out_i["logits_spk"],
            "logits_hemi": out_i["logits_hemi"],
            "logits_ecc": out_i["logits_ecc"],
            "delta_z": delta_z,
            "gate_eff": active.squeeze(-1),
        }


class M3TemporalReliabilityGateFusion(_BaseResidualFusion):
    """M3: Learned temporal + confidence + IMU reliability gate initialized with Stage 3.1A decay prior."""

    def __init__(
        self,
        imu_encoder: DualPathCausalIMUTCN,
        embed_dim: int = 16,
        dropout: float = 0.25,
        init_a: float = 0.6,
        init_b: float = 1.0,
    ) -> None:
        super().__init__(imu_encoder, dropout=dropout)
        # Learnable temporal prior (unconstrained during training!)
        self.time_a = nn.Parameter(torch.tensor(float(init_a)))
        self.time_b = nn.Parameter(torch.tensor(float(init_b)))
        self.log_imu_scale = nn.Parameter(torch.zeros(1))
        # Dynamic reliability adjustment from [h_imu (16), eeg_ctx (6), t_norm (1)]
        in_dim = embed_dim + 6 + 1
        self.gate_net = nn.Sequential(
            nn.Linear(in_dim, 16, bias=True),
            nn.GELU(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(16, 1, bias=False),
        )
        nn.init.zeros_(self.gate_net[-1].weight)

    def forward(
        self,
        z_eeg: torch.Tensor,
        slow: torch.Tensor,
        fast: torch.Tensor,
        t_norm: torch.Tensor,
        has_imu: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        h_imu, active, out_i = self._encode_imu(slow, fast, has_imu)
        eeg_ctx = _build_eeg_context(z_eeg)
        tn = t_norm.to(z_eeg.dtype).view(-1, 1)
        prior_logit = self.time_a - self.time_b * tn
        dyn_logit = self.gate_net(torch.cat([self.drop(h_imu), eeg_ctx, tn], dim=-1))
        alpha = torch.sigmoid(torch.clamp(prior_logit + dyn_logit, -8.0, 8.0))
        scale = torch.exp(torch.clamp(self.log_imu_scale, -3.0, 2.5))
        eff_w = active * scale * alpha
        delta_z = eff_w * out_i["logits_spk"]
        z_anchor = self.w_eeg * z_eeg
        return {
            "logits_fused": z_anchor + delta_z,
            "logits_eeg_anchor": z_anchor,
            "logits_imu": out_i["logits_spk"],
            "logits_hemi": out_i["logits_hemi"],
            "logits_ecc": out_i["logits_ecc"],
            "delta_z": delta_z,
            "gate_eff": eff_w.squeeze(-1),
        }


class M4FiLMResidualFusion(_BaseResidualFusion):
    """M4: FiLM conditional modulation of `H1b-Causal v2` logits conditioned on IMU + time."""

    def __init__(self, imu_encoder: DualPathCausalIMUTCN, embed_dim: int = 16, dropout: float = 0.25) -> None:
        super().__init__(imu_encoder, dropout=dropout)
        in_dim = embed_dim + 1
        self.film_net = nn.Sequential(
            nn.Linear(in_dim, 16, bias=True),
            nn.GELU(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(16, 8, bias=False),  # 4 gamma + 4 beta
        )
        # Zero-init last layer -> starts at exact identity modulation (gamma=0, beta=0)
        nn.init.zeros_(self.film_net[-1].weight)
        self.log_imu_scale = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        z_eeg: torch.Tensor,
        slow: torch.Tensor,
        fast: torch.Tensor,
        t_norm: torch.Tensor,
        has_imu: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        h_imu, active, out_i = self._encode_imu(slow, fast, has_imu)
        tn = t_norm.to(z_eeg.dtype).view(-1, 1)
        gb = self.film_net(torch.cat([self.drop(h_imu), tn], dim=-1))
        gamma = torch.tanh(gb[:, :4]) * 0.5  # bounded modulation [-0.5, +0.5]
        beta = gb[:, 4:]
        scale = torch.exp(torch.clamp(self.log_imu_scale, -3.0, 2.5))
        z_anchor = self.w_eeg * z_eeg
        delta_z = active * (z_anchor * gamma + scale * out_i["logits_spk"] + beta)
        return {
            "logits_fused": z_anchor + delta_z,
            "logits_eeg_anchor": z_anchor,
            "logits_imu": out_i["logits_spk"],
            "logits_hemi": out_i["logits_hemi"],
            "logits_ecc": out_i["logits_ecc"],
            "delta_z": delta_z,
            "gate_eff": active.squeeze(-1),
        }


def build_stage3_1b_fusion_model(
    variant: str,
    imu_encoder: DualPathCausalIMUTCN,
    *,
    embed_dim: int = 16,
    dropout: float = 0.25,
) -> _BaseResidualFusion:
    v = str(variant).lower()
    if v in ("m2", "concat", "m2_concat"):
        return M2ConcatResidualFusion(imu_encoder, embed_dim=embed_dim, dropout=dropout)
    if v in ("m3", "gate", "m3_gate"):
        return M3TemporalReliabilityGateFusion(imu_encoder, embed_dim=embed_dim, dropout=dropout)
    if v in ("m4", "film", "m4_film"):
        return M4FiLMResidualFusion(imu_encoder, embed_dim=embed_dim, dropout=dropout)
    raise ValueError(f"Unknown Stage 3.1B fusion variant: {variant}")
