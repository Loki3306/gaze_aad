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
        use_switch_head: bool = False,
    ) -> None:
        super().__init__()
        self.use_switch_head = bool(use_switch_head)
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
        self.set_attn = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.res_head = nn.Linear(d_token, 1)
        nn.init.zeros_(self.res_head.weight)
        nn.init.zeros_(self.res_head.bias)

        if self.use_switch_head:
            self.switch_det_mlp = nn.Sequential(
                nn.Linear(8, 24),
                nn.LayerNorm(24),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(24, 1),
            )
            nn.init.zeros_(self.switch_det_mlp[-1].weight)
            nn.init.constant_(self.switch_det_mlp[-1].bias, -2.0)

            self.fast_cand_mlp = nn.Sequential(
                nn.Linear(10 + int(rel_dim), 32),
                nn.LayerNorm(32),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(32, 1),
            )
            nn.init.zeros_(self.fast_cand_mlp[-1].weight)
            nn.init.zeros_(self.fast_cand_mlp[-1].bias)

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
        ea_logits_mh: torch.Tensor | None = None,
        rel_feats_fast: torch.Tensor | None = None,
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

        if self.use_switch_head:
            if ea_logits_mh is not None and ea_logits_mh.ndim == 3 and ea_logits_mh.shape[-1] >= 2:
                ea_2s = ea_logits_mh[:, :, 0]
                ea_5s = ea_logits_mh[:, :, 1]
            else:
                ea_2s = s_ea
                ea_5s = s_ea
            rf_fast = rel_feats_fast if rel_feats_fast is not None else rel_feats

            ea_2v10 = (ea_2s - s_ea).clamp(-5.0, 5.0)
            ea_5v10 = (ea_5s - s_ea).clamp(-5.0, 5.0)
            gaze_cos_fast = rf_fast[:, :, 0].clamp(-1.0, 1.0)
            gaze_cos_2v10 = (rf_fast[:, :, 0] - rel_feats[:, :, 0]).clamp(-2.0, 2.0)
            imu_turn_fast = rf_fast[:, :, 5].clamp(-5.0, 5.0)
            q_fast = rf_fast[:, :, 11].clamp(0.0, 1.0) * rf_fast[:, :, 12].clamp(0.0, 1.0)

            if rel_seq is not None and rel_seq.shape[-1] >= 8:
                q_tail = max(2, int(rel_seq.shape[-1]) // 5)
                rseq_jump = (
                    rel_seq[:, :, 0, -q_tail:].mean(dim=-1) - rel_seq[:, :, 0, :-q_tail].mean(dim=-1)
                ).clamp(-2.0, 2.0)
            else:
                rseq_jump = gaze_cos_2v10

            if imu_rel_seq is not None and imu_rel_seq.shape[-1] >= 8:
                q_tail_i = max(2, int(imu_rel_seq.shape[-1]) // 5)
                imuseq_tail = imu_rel_seq[:, :, 0, -q_tail_i:].mean(dim=-1).clamp(-5.0, 5.0)
            else:
                imuseq_tail = imu_turn_fast

            sw_cand_in = torch.cat(
                [
                    ea_2s.unsqueeze(-1),
                    ea_5s.unsqueeze(-1),
                    ea_2v10.unsqueeze(-1),
                    ea_5v10.unsqueeze(-1),
                    gaze_cos_fast.unsqueeze(-1),
                    gaze_cos_2v10.unsqueeze(-1),
                    imu_turn_fast.unsqueeze(-1),
                    q_fast.unsqueeze(-1),
                    rseq_jump.unsqueeze(-1),
                    imuseq_tail.unsqueeze(-1),
                    rf_fast,
                ],
                dim=-1,
            )
            s_fast_raw = self.fast_cand_mlp(sw_cand_in).squeeze(-1) * maskf
            s_fast = (s_fast_raw - (s_fast_raw.sum(dim=1, keepdim=True) / n_act)) * maskf

            max_g_jump = gaze_cos_2v10.masked_fill(~mask, -1e4).max(dim=1).values.clamp(-2.0, 2.0)
            min_g_jump = gaze_cos_2v10.masked_fill(~mask, 1e4).min(dim=1).values.clamp(-2.0, 2.0)
            max_ea_jump = ea_2v10.masked_fill(~mask, -1e4).max(dim=1).values.clamp(-5.0, 5.0)
            ea_dis = (
                ea_2s.masked_fill(~mask, -1e4).argmax(dim=1) != s_ea.masked_fill(~mask, -1e4).argmax(dim=1)
            ).to(rel_feats.dtype)
            g_dis = (
                gaze_cos_fast.masked_fill(~mask, -1e4).argmax(dim=1)
                != rel_feats[:, :, 0].masked_fill(~mask, -1e4).argmax(dim=1)
            ).to(rel_feats.dtype)
            hm_fast = ((rf_fast[:, :, 6] * maskf).sum(dim=1) / n_act.squeeze(1)).clamp(-5.0, 5.0)
            qg_mean = ((rf_fast[:, :, 11] * maskf).sum(dim=1) / n_act.squeeze(1)).clamp(0.0, 1.0)
            qd_mean = ((rf_fast[:, :, 12] * maskf).sum(dim=1) / n_act.squeeze(1)).clamp(0.0, 1.0)

            sw_det_in = torch.stack(
                [max_g_jump, min_g_jump, max_ea_jump, ea_dis, g_dis, hm_fast, qg_mean, qd_mean], dim=-1
            )
            sw_logit = self.switch_det_mlp(sw_det_in).squeeze(-1)
            sw_prob = torch.sigmoid(sw_logit)
            p_sw = sw_prob.unsqueeze(1)
            logits = (1.0 - 0.75 * p_sw) * logits + p_sw * s_fast
            out["switch_logit"] = sw_logit
            out["switch_prob"] = sw_prob

        if cand_mask is not None:
            logits = logits.masked_fill(~mask, -1e4)
        out["alpha_ea"] = alpha_ea
        out["logits"] = logits
        out["probs"] = F.softmax(logits / self.base.temperature.clamp(min=0.05), dim=-1)
        if cand_mask is not None:
            out["probs"] = out["probs"] * maskf
        return out
