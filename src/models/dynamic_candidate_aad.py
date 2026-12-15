"""Dynamic Candidate-Conditioned Attention Model (location-independent & permutation-equivariant).

Replaces fixed 4-speaker chair-slot classification with a shared per-candidate
scoring mechanism:
    s_k = s_k^EA + alpha_gaze_k * s_gaze_k + alpha_imu_k * s_imu_k
    P(k) = softmax_k(s_k)
where:
  - s_k^EA is pure EEG-to-audio compatibility (no fixed-layout spatial head)
  - s_gaze_k scores candidate-relative gaze features (disabled when gaze or DOA missing)
  - s_imu_k scores candidate-relative IMU features + DualPathCausalIMUTCN slow/fast
    embeddings (NO fixed 4-speaker/hemi/ecc heads; disabled when IMU or DOA missing)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.imu_sequence_builder import FAST_CHANNELS, SLOW_CHANNELS
from src.models.imu_dual_path_tcn import DualPathCausalIMUTCN
from src.models.ref_c_aad import RefCAADModel
from src.preprocessing.candidate_relative_geometry import CANDIDATE_REL_FEATURE_NAMES

_GAZE_IDX = (0, 1, 2, 3, 4, 5, 11, 12)  # cos_mean..align_stab, gaze_conf, doa_conf
_IMU_IDX = (6, 7, 8, 9, 10, 12, 13)     # head_motion.., imu_mags, doa_conf, imu_conf


class DynamicCandidateAADNet(nn.Module):
    """Permutation-equivariant, rotation-invariant dynamic candidate AAD selector."""

    def __init__(
        self,
        *,
        rel_dim: int = len(CANDIDATE_REL_FEATURE_NAMES),
        use_imu_encoder: bool = True,
        slow_in_ch: int = len(SLOW_CHANNELS),
        fast_in_ch: int = len(FAST_CHANNELS),
        imu_embed_dim: int = 16,
        hidden_dim: int = 32,
        dropout: float = 0.2,
        eeg_audio_model: RefCAADModel | None = None,
    ) -> None:
        super().__init__()
        self.rel_dim = int(rel_dim)
        self.use_imu_encoder = bool(use_imu_encoder)
        self.imu_embed_dim = int(imu_embed_dim)
        self.eeg_audio_model = eeg_audio_model

        # Learnable positive calibration scale on EEG-audio coupling
        self.log_ea_scale = nn.Parameter(torch.tensor(0.0))

        # Shared candidate gaze-relative scorer
        self.gaze_scorer = nn.Sequential(
            nn.Linear(len(_GAZE_IDX), hidden_dim),
            nn.GELU(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Reuse DualPathCausalIMUTCN slow + fast temporal encoders (NO fixed chair heads)
        if self.use_imu_encoder:
            self.imu_dual_encoder: DualPathCausalIMUTCN | None = DualPathCausalIMUTCN(
                slow_in_ch=slow_in_ch,
                fast_in_ch=fast_in_ch,
                path_dim=imu_embed_dim,
                embed_dim=imu_embed_dim,
                dropout=dropout,
            )
            imu_sc_in = len(_IMU_IDX) + imu_embed_dim
        else:
            self.imu_dual_encoder = None
            imu_sc_in = len(_IMU_IDX)

        # Shared candidate IMU-relative scorer
        self.imu_scorer = nn.Sequential(
            nn.Linear(imu_sc_in, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Per-modality reliability gates on [gaze_conf, doa_conf, imu_conf]
        self.gaze_reliability_gate = nn.Sequential(
            nn.Linear(3, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        self.imu_reliability_gate = nn.Sequential(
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
        imu_slow: torch.Tensor | None = None,
        imu_fast: torch.Tensor | None = None,
        has_imu: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Score K candidate streams identically with per-modality reliability gating."""
        bsz, n_cand, _ = rel_feats.shape
        if ea_logits is None:
            if self.eeg_audio_model is None or eeg is None or audio is None:
                raise ValueError("Provide either `ea_logits` or (`eeg_audio_model`, `eeg`, `audio`).")
            ea_logits = self.eeg_audio_model.forward_candidate_coupling(eeg, audio)

        s_ea = ea_logits * self.log_ea_scale.exp()  # (B, K)

        # Quality vector: [gaze_conf, doa_conf, imu_conf]
        q_vec = rel_feats[:, :, -3:]
        gaze_ok = ((q_vec[:, :, 0] > 0.0) & (q_vec[:, :, 1] > 0.0)).float()
        imu_ok = ((q_vec[:, :, 2] > 0.0) & (q_vec[:, :, 1] > 0.0)).float()

        # 1. Candidate-relative gaze score
        gaze_in = rel_feats[:, :, list(_GAZE_IDX)]
        s_gaze = self.gaze_scorer(gaze_in.reshape(bsz * n_cand, -1)).view(bsz, n_cand)
        alpha_gaze = torch.sigmoid(
            self.gaze_reliability_gate(q_vec.reshape(bsz * n_cand, 3)).view(bsz, n_cand)
        ) * gaze_ok

        # 2. Candidate-relative IMU score + DualPathCausalIMUTCN slow/fast embedding
        imu_rel_in = rel_feats[:, :, list(_IMU_IDX)]
        if self.imu_dual_encoder is not None:
            if imu_slow is not None and imu_fast is not None:
                h_imu, _, _ = self.imu_dual_encoder.encode(imu_slow, imu_fast, has_imu=has_imu)
            else:
                h_imu = torch.zeros((bsz, self.imu_embed_dim), device=rel_feats.device, dtype=rel_feats.dtype)
            # Zero out IMU embedding whenever imu_conf == 0
            imu_valid_b = (q_vec[:, 0, 2] > 0.0).to(h_imu.dtype).view(bsz, 1)
            h_imu = h_imu * imu_valid_b
            imu_in = torch.cat([imu_rel_in, h_imu.unsqueeze(1).expand(bsz, n_cand, -1)], dim=-1)
        else:
            imu_in = imu_rel_in

        s_imu = self.imu_scorer(imu_in.reshape(bsz * n_cand, -1)).view(bsz, n_cand)
        alpha_imu = torch.sigmoid(
            self.imu_reliability_gate(q_vec.reshape(bsz * n_cand, 3)).view(bsz, n_cand)
        ) * imu_ok

        logits = s_ea + alpha_gaze * s_gaze + alpha_imu * s_imu
        probs = F.softmax(logits, dim=-1)
        alpha_combined = torch.maximum(alpha_gaze, alpha_imu)

        return {
            "logits": logits,
            "probs": probs,
            "s_ea": s_ea,
            "s_gaze": s_gaze,
            "s_imu": s_imu,
            "alpha_gaze": alpha_gaze,
            "alpha_imu": alpha_imu,
            "alpha": alpha_combined,
        }
