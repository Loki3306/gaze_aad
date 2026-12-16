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

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.imu_sequence_builder import FAST_CHANNELS, SLOW_CHANNELS
from src.models.imu_dual_path_tcn import CausalConv1dBlock, DualPathCausalIMUTCN
from src.models.ref_c_aad import RefCAADModel
from src.preprocessing.candidate_relative_geometry import (
    CANDIDATE_REL_FEATURE_NAMES,
    CANDIDATE_REL_SEQ_CHANNELS,
    IMU_CANDIDATE_REL_SEQ_CHANNELS,
)

_GAZE_IDX = (0, 1, 2, 3, 4, 5, 11, 12)  # cos_mean..align_stab, gaze_conf, doa_conf
_IMU_IDX = (6, 7, 8, 9, 10, 12, 13)     # head_motion.., imu_mags, doa_conf, imu_conf
_IMU_IDX_16 = (6, 7, 8, 9, 10, 12, 13, 14, 15)  # + gaze-free imu_yaw_toward_cand[, _abs]
_Q_IDX = (11, 12, 13)                   # gaze_conf, doa_conf, imu_conf
_NEG = -1.0e30  # fill for masked logits inside fit_temperature (float32)


class CandidateRelativeTemporalTCN(nn.Module):
    """Strictly causal, zero-preserving, permutation-equivariant temporal scorer over (B, K, C, T)."""

    def __init__(
        self,
        in_ch: int = len(CANDIDATE_REL_SEQ_CHANNELS),
        hidden_dim: int = 24,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.stem = nn.Conv1d(in_ch, hidden_dim, kernel_size=1, bias=False)
        self.blocks = nn.Sequential(
            CausalConv1dBlock(hidden_dim, kernel_size=5, dilation=1, dropout=dropout, n_groups=4),
            CausalConv1dBlock(hidden_dim, kernel_size=5, dilation=2, dropout=dropout, n_groups=4),
            CausalConv1dBlock(hidden_dim, kernel_size=5, dilation=4, dropout=dropout, n_groups=4),
            CausalConv1dBlock(hidden_dim, kernel_size=5, dilation=8, dropout=dropout, n_groups=4),
        )
        # Multi-horizon causal readout: [last_step, recent_2s_mean, full_10s_mean]
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim, bias=False),
            nn.GELU(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(hidden_dim, 1, bias=False),
        )

    def forward(self, rel_seq: torch.Tensor) -> torch.Tensor:
        # rel_seq: (B, K, C, T) -> returns (B, K)
        bsz, n_cand, c_in, t_len = rel_seq.shape
        x = rel_seq.reshape(bsz * n_cand, c_in, t_len)
        h = self.blocks(self.stem(x))  # (B*K, H, T)
        h_last = h[:, :, -1]
        n_rec = min(32, t_len)
        h_rec = h[:, :, -n_rec:].mean(dim=-1)
        h_all = h.mean(dim=-1)
        feat = torch.cat([h_last, h_rec, h_all], dim=-1)
        return self.head(feat).view(bsz, n_cand)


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
        use_rel_tcn: bool = False,
        rel_seq_ch: int = len(CANDIDATE_REL_SEQ_CHANNELS),
        use_imu_rel_tcn: bool = False,
        imu_rel_seq_ch: int = len(IMU_CANDIDATE_REL_SEQ_CHANNELS),
    ) -> None:
        super().__init__()
        self.rel_dim = int(rel_dim)
        self._imu_idx = _IMU_IDX_16 if self.rel_dim >= 16 else _IMU_IDX
        self.use_imu_encoder = bool(use_imu_encoder)
        self.imu_embed_dim = int(imu_embed_dim)
        self.eeg_audio_model = eeg_audio_model
        self.use_rel_tcn = bool(use_rel_tcn)
        self.use_imu_rel_tcn = bool(use_imu_rel_tcn)
        self.rel_tcn: CandidateRelativeTemporalTCN | None = (
            CandidateRelativeTemporalTCN(in_ch=int(rel_seq_ch), hidden_dim=24, dropout=dropout)
            if self.use_rel_tcn
            else None
        )
        self.imu_rel_tcn: CandidateRelativeTemporalTCN | None = (
            CandidateRelativeTemporalTCN(in_ch=int(imu_rel_seq_ch), hidden_dim=24, dropout=dropout)
            if self.use_imu_rel_tcn
            else None
        )

        # Learnable positive calibration scale on EEG-audio coupling
        self.log_ea_scale = nn.Parameter(torch.tensor(0.0))
        # Post-hoc calibration temperature T > 0 (fit on calibration split only); saved in state_dict.
        self.register_buffer("temperature", torch.tensor(1.0))
        self._register_load_state_dict_pre_hook(self._default_temperature_on_load)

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
            imu_sc_in = len(self._imu_idx) + imu_embed_dim
        else:
            self.imu_dual_encoder = None
            imu_sc_in = len(self._imu_idx)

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


    @staticmethod
    def _default_temperature_on_load(state_dict, prefix, *args) -> None:
        # Backward compat: checkpoints saved before T existed load with T = 1.
        state_dict.setdefault(prefix + "temperature", torch.tensor(1.0))

    # ------------------------------------------------------------------ calibration
    def set_temperature(self, temperature: float) -> None:
        """Set calibration temperature T > 0 (probs = softmax(logits / T))."""
        t = float(temperature)
        if not (t > 0.0) or t != t or t == float("inf"):
            raise ValueError(f"temperature must be finite and > 0, got {temperature}")
        self.temperature.fill_(t)

    def get_temperature(self) -> float:
        return float(self.temperature.item())

    @torch.no_grad()
    def fit_temperature(
        self,
        logits: torch.Tensor,
        y: torch.Tensor,
        cand_mask: torch.Tensor | None = None,
        *,
        max_iter: int = 100,
        t_bounds: tuple[float, float] = (0.05, 20.0),
    ) -> float:
        """Fit T by minimising NLL of softmax(logits / T) (LBFGS on log T), store and return it.

        Callers MUST pass only the calibration split (calibration_16) - never test data.
        """
        lg = logits.detach().float()
        yy = y.detach().long()
        if cand_mask is not None:
            lg = lg.masked_fill(~cand_mask.bool(), _NEG)
        log_t = torch.zeros((), dtype=torch.float32, requires_grad=True)
        opt = torch.optim.LBFGS([log_t], lr=0.5, max_iter=int(max_iter), line_search_fn="strong_wolfe")
        lo, hi = math.log(t_bounds[0]), math.log(t_bounds[1])

        def _closure() -> torch.Tensor:
            opt.zero_grad()
            with torch.enable_grad():
                loss = F.cross_entropy(lg / log_t.clamp(lo, hi).exp(), yy)
                loss.backward()
            return loss

        with torch.enable_grad():
            opt.step(_closure)
        t_fit = float(log_t.detach().clamp(lo, hi).exp().item())
        self.set_temperature(t_fit)
        return t_fit

    # ------------------------------------------------------------------ forward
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
        cand_mask: torch.Tensor | None = None,
        rel_seq: torch.Tensor | None = None,
        imu_rel_seq: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Score K_max candidate slots identically, with continuous reliability gating.

        `cand_mask` (B, K_max) bool marks active slots (None = all active). Inactive
        slots get exactly zero probability and contribute nothing to active slots:
        the EA logits are centred over active slots only, and every other term is
        per-candidate, so active probabilities are invariant to padding.
        """
        bsz, n_cand, _ = rel_feats.shape
        if ea_logits is None:
            if self.eeg_audio_model is None or eeg is None or audio is None:
                raise ValueError("Provide either `ea_logits` or (`eeg_audio_model`, `eeg`, `audio`).")
            ea_logits = self.eeg_audio_model.forward_candidate_coupling(eeg, audio)
        if cand_mask is None:
            mask = torch.ones((bsz, n_cand), dtype=torch.bool, device=rel_feats.device)
        else:
            mask = cand_mask.to(rel_feats.device).bool()
            if tuple(mask.shape) != (bsz, n_cand):
                raise ValueError(f"cand_mask must be {(bsz, n_cand)}, got {tuple(mask.shape)}")
        maskf = mask.to(rel_feats.dtype)

        # Masked centring of pure couple_logits (shift-invariant for the softmax, but
        # keeps the logit scale independent of K_t / padding), then calibrated scale.
        n_act = maskf.sum(dim=1, keepdim=True).clamp(min=1.0)
        ea_mean = (ea_logits.to(rel_feats.dtype) * maskf).sum(dim=1, keepdim=True) / n_act
        s_ea = (ea_logits.to(rel_feats.dtype) - ea_mean) * self.log_ea_scale.exp() * maskf  # (B, K)

        # Quality vector: [gaze_conf, doa_conf, imu_conf] (continuous in [0, 1])
        q_vec = rel_feats[:, :, list(_Q_IDX)]
        q_gaze = q_vec[:, :, 0].clamp(0.0, 1.0)
        q_doa = q_vec[:, :, 1].clamp(0.0, 1.0)
        q_imu = q_vec[:, :, 2].clamp(0.0, 1.0)

        # 1. Candidate-relative gaze score (+ optional causal temporal TCN), gate = q_gaze * q_doa * sigmoid(f(q))
        if bool((q_gaze > 0).any()):
            gaze_in = rel_feats[:, :, list(_GAZE_IDX)]
            s_gaze = self.gaze_scorer(gaze_in.reshape(bsz * n_cand, -1)).view(bsz, n_cand) * maskf
            if self.rel_tcn is not None and rel_seq is not None:
                s_gaze = s_gaze + self.rel_tcn(rel_seq.to(rel_feats.dtype)) * maskf
        else:
            s_gaze = torch.zeros((bsz, n_cand), device=rel_feats.device, dtype=rel_feats.dtype)
        alpha_gaze = (
            torch.sigmoid(self.gaze_reliability_gate(q_vec.reshape(bsz * n_cand, 3)).view(bsz, n_cand))
            * q_gaze * q_doa * maskf
        )

        # 2. Candidate-relative IMU score + DualPathCausalIMUTCN embedding
        #    (h_imu gated by imu_conf over active slots only - independent of gaze_conf).
        if bool((q_imu > 0).any()):
            imu_rel_in = rel_feats[:, :, list(self._imu_idx)]
            if self.imu_dual_encoder is not None:
                if imu_slow is not None and imu_fast is not None and (has_imu is None or bool(has_imu.any())):
                    h_imu, _, _ = self.imu_dual_encoder.encode(imu_slow, imu_fast, has_imu=has_imu)
                else:
                    h_imu = torch.zeros((bsz, self.imu_embed_dim), device=rel_feats.device, dtype=rel_feats.dtype)
                imu_conf_b = (q_imu * maskf).sum(dim=1, keepdim=True) / n_act  # (B, 1) continuous
                h_imu = h_imu.to(rel_feats.dtype) * imu_conf_b
                imu_in = torch.cat([imu_rel_in, h_imu.unsqueeze(1).expand(bsz, n_cand, -1)], dim=-1)
            else:
                imu_in = imu_rel_in
            s_imu = self.imu_scorer(imu_in.reshape(bsz * n_cand, -1)).view(bsz, n_cand) * maskf
            if self.imu_rel_tcn is not None and imu_rel_seq is not None:
                s_imu = s_imu + self.imu_rel_tcn(imu_rel_seq.to(rel_feats.dtype)) * maskf
        else:
            s_imu = torch.zeros((bsz, n_cand), device=rel_feats.device, dtype=rel_feats.dtype)
        alpha_imu = (
            torch.sigmoid(self.imu_reliability_gate(q_vec.reshape(bsz * n_cand, 3)).view(bsz, n_cand))
            * q_imu * q_doa * maskf
        )

        logits = s_ea + alpha_gaze * s_gaze + alpha_imu * s_imu
        masked_logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min / 4)
        temp = self.temperature.to(logits.dtype)
        probs = F.softmax(masked_logits / temp, dim=-1) * maskf
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-20)
        alpha_combined = torch.maximum(alpha_gaze, alpha_imu)

        return {
            "logits": masked_logits,
            "probs": probs,
            "s_ea": s_ea,
            "s_gaze": s_gaze,
            "s_imu": s_imu,
            "alpha_gaze": alpha_gaze,
            "alpha_imu": alpha_imu,
            "alpha": alpha_combined,
            "cand_mask": mask,
        }
