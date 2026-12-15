"""Dynamic Candidate-Conditioned Attention Model (location-independent & permutation-equivariant).

Replaces fixed 4-speaker chair-slot classification with a shared per-candidate
scoring mechanism:
    s_k = s_k^EA + alpha_k * s_k^SP
    P(k) = softmax_k(s_k)
where:
  - s_k^EA is pure EEG-to-audio compatibility (no fixed-layout spatial head)
  - s_k^SP is shared candidate-relative spatial/behavioral scoring on r_k
  - alpha_k = sigmoid(f_rel(q_gaze, q_DOA_k, q_IMU)) * I[q_gaze > 0 and q_DOA_k > 0]
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.imu_dual_path_tcn import CausalTCNPath
from src.models.ref_c_aad import RefCAADModel
from src.preprocessing.candidate_relative_geometry import CANDIDATE_REL_FEATURE_NAMES


class DynamicCandidateAADNet(nn.Module):
    """Permutation-equivariant, rotation-invariant dynamic candidate AAD selector."""

    def __init__(
        self,
        *,
        rel_dim: int = len(CANDIDATE_REL_FEATURE_NAMES),
        imu_in_ch: int = 0,
        imu_emb_dim: int = 16,
        hidden_dim: int = 32,
        dropout: float = 0.2,
        eeg_audio_model: RefCAADModel | None = None,
    ) -> None:
        super().__init__()
        self.rel_dim = int(rel_dim)
        self.imu_in_ch = int(imu_in_ch)
        self.eeg_audio_model = eeg_audio_model

        # Learnable positive calibration scale on EEG-audio coupling
        self.log_ea_scale = nn.Parameter(torch.tensor(0.0))

        # Optional headset-frame IMU temporal motion encoder (no fixed-layout head)
        if self.imu_in_ch > 0:
            self.imu_encoder: CausalTCNPath | None = CausalTCNPath(
                in_channels=self.imu_in_ch,
                hidden_dim=imu_emb_dim,
                kernel_sizes=(3, 7, 15),
                dilations=(1, 2, 4),
                dropout=dropout,
            )
            sp_in_dim = self.rel_dim + imu_emb_dim
        else:
            self.imu_encoder = None
            sp_in_dim = self.rel_dim

        # Shared candidate spatial scorer applied identically across every candidate k
        self.spatial_scorer = nn.Sequential(
            nn.Linear(sp_in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Candidate-specific sensor reliability gate on [gaze_conf, doa_conf, imu_conf]
        self.reliability_gate = nn.Sequential(
            nn.Linear(3, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )

    def forward(
        self,
        *,
        rel_feats: torch.Tensor,
        ea_logits: torch.Tensor | None = None,
        eeg: torch.Tensor | None = None,
        audio: list[torch.Tensor] | None = None,
        imu_seq: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Score K candidate streams identically.

        Args:
            rel_feats: `(B, K, rel_dim)` from `compute_candidate_relative_features`
                       (last 3 dims must be `[gaze_conf, doa_conf, imu_conf]`).
            ea_logits: Optional precomputed `(B, K)` pure coupling logits.
            eeg, audio: Optional raw inputs passed to `eeg_audio_model.forward_candidate_coupling`.
            imu_seq: Optional `(B, T, imu_in_ch)` headset-frame IMU sequence.
        """
        bsz, n_cand, _ = rel_feats.shape
        if ea_logits is None:
            if self.eeg_audio_model is None or eeg is None or audio is None:
                raise ValueError("Provide either `ea_logits` or (`eeg_audio_model`, `eeg`, `audio`).")
            ea_logits = self.eeg_audio_model.forward_candidate_coupling(eeg, audio)

        s_ea = ea_logits * self.log_ea_scale.exp()  # (B, K)

        if self.imu_encoder is not None:
            if imu_seq is not None:
                imu_emb = self.imu_encoder(imu_seq)  # (B, imu_emb_dim)
            else:
                imu_emb = torch.zeros(
                    (bsz, self.imu_encoder.hidden_dim),
                    device=rel_feats.device,
                    dtype=rel_feats.dtype,
                )
            imu_exp = imu_emb.unsqueeze(1).expand(bsz, n_cand, -1)
            sp_in = torch.cat([rel_feats, imu_exp], dim=-1)
        else:
            sp_in = rel_feats

        s_sp = self.spatial_scorer(sp_in.reshape(bsz * n_cand, -1)).view(bsz, n_cand)

        # Quality vector: [gaze_conf, doa_conf, imu_conf]
        q_vec = rel_feats[:, :, -3:]
        spatial_available = ((q_vec[:, :, 0] > 0.0) & (q_vec[:, :, 1] > 0.0)).float()
        alpha = torch.sigmoid(self.reliability_gate(q_vec.reshape(bsz * n_cand, 3)).view(bsz, n_cand))
        alpha = alpha * spatial_available

        logits = s_ea + alpha * s_sp
        probs = F.softmax(logits, dim=-1)
        return {
            "logits": logits,
            "probs": probs,
            "s_ea": s_ea,
            "s_sp": s_sp,
            "alpha": alpha,
        }
