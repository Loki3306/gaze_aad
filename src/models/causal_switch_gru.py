"""Strictly causal, candidate-permutation-equivariant GRU sequence switcher (`CausalSwitchGRUHead`).

Operates over 0.5s hop sequences `(B, T_hops, K, 9)` in offline sequence mode
(`forward_sequence`) or online single-hop streaming mode (`step`) with exact
step-by-step numerical equivalence.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

CAUSAL_SWITCH_GRU_FEATURES: tuple[str, ...] = (
    "s_ea_2s",
    "s_ea_5s",
    "s_ea_10s",
    "gaze_cos_0.5s",
    "gaze_cos_2s",
    "imu_turn_0.5s",
    "q_gaze",
    "q_doa",
    "q_imu",
)


class CausalSwitchGRUHead(nn.Module):
    """Causal per-candidate 2-layer GRU + candidate-equivariant SetAttention (~26k params)."""

    def __init__(
        self,
        *,
        in_dim: int = len(CAUSAL_SWITCH_GRU_FEATURES),
        hidden_size: int = 32,
        num_layers: int = 2,
        n_heads: int = 4,
        set_layers: int = 2,
        dim_feedforward: int = 48,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)

        self.gru = nn.GRU(
            input_size=self.in_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=(float(dropout) if self.num_layers > 1 else 0.0),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_size,
            nhead=int(n_heads),
            dim_feedforward=int(dim_feedforward),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.set_attn = nn.TransformerEncoder(
            enc_layer,
            num_layers=int(set_layers),
            enable_nested_tensor=False,
        )
        self.logit_head = nn.Linear(self.hidden_size, 1)
        self.switch_head = nn.Sequential(
            nn.Linear(self.hidden_size, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )

    @staticmethod
    def _normalize_cand_mask(
        cand_mask: torch.Tensor | None,
        bsz: int,
        t_hops: int,
        n_cand: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        if cand_mask is None:
            return None
        m = cand_mask.to(device=device).bool()
        if m.ndim == 2:
            if tuple(m.shape) != (bsz, n_cand):
                raise ValueError(f"cand_mask must be (B, K)={(bsz, n_cand)}, got {tuple(m.shape)}")
            return m.unsqueeze(1).expand(bsz, t_hops, n_cand)
        if m.ndim == 3:
            if tuple(m.shape) != (bsz, t_hops, n_cand):
                raise ValueError(f"cand_mask must be (B, T, K)={(bsz, t_hops, n_cand)}, got {tuple(m.shape)}")
            return m
        raise ValueError(f"cand_mask must have 2 or 3 dims, got {m.ndim}")

    def _encode_tokens(
        self,
        h_btkd: torch.Tensor,
        mask_btk: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        bsz, t_hops, n_cand, d_hid = h_btkd.shape
        tok = h_btkd.reshape(bsz * t_hops, n_cand, d_hid)

        if mask_btk is not None:
            m_flat = mask_btk.reshape(bsz * t_hops, n_cand).bool()
            h_ctx = self.set_attn(tok, src_key_padding_mask=~m_flat)
            m_f = m_flat.to(h_ctx.dtype)
            n_act = m_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            pooled = (h_ctx * m_f.unsqueeze(-1)).sum(dim=1) / n_act
            logits = self.logit_head(h_ctx).squeeze(-1).masked_fill(~m_flat, -1e4)
            probs = F.softmax(logits, dim=-1) * m_f
        else:
            h_ctx = self.set_attn(tok)
            pooled = h_ctx.mean(dim=1)
            logits = self.logit_head(h_ctx).squeeze(-1)
            probs = F.softmax(logits, dim=-1)

        switch_logit = self.switch_head(pooled).squeeze(-1).reshape(bsz, t_hops)
        switch_prob = torch.sigmoid(switch_logit)
        return {
            "logits": logits.reshape(bsz, t_hops, n_cand),
            "probs": probs.reshape(bsz, t_hops, n_cand),
            "switch_logit": switch_logit,
            "switch_prob": switch_prob,
        }

    def forward_sequence(
        self,
        x_bktd: torch.Tensor,
        cand_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run strictly causal sequence inference on `(B, T_hops, K, 9)`."""
        if x_bktd.ndim != 4 or x_bktd.shape[-1] != self.in_dim:
            raise ValueError(f"Expected (B, T_hops, K, {self.in_dim}), got {tuple(x_bktd.shape)}")
        bsz, t_hops, n_cand, _ = x_bktd.shape
        mask_btk = self._normalize_cand_mask(cand_mask, bsz, t_hops, n_cand, x_bktd.device)

        x_bk_t_d = x_bktd.permute(0, 2, 1, 3).reshape(bsz * n_cand, t_hops, self.in_dim)
        gru_out, _ = self.gru(x_bk_t_d)
        h_btkd = gru_out.reshape(bsz, n_cand, t_hops, self.hidden_size).permute(0, 2, 1, 3)
        return self._encode_tokens(h_btkd, mask_btk)

    def step(
        self,
        x_bkd: torch.Tensor,
        h_prev: torch.Tensor | None = None,
        cand_mask: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Online single-hop step on `(B, K, 9)` returning `(outputs, h_next)`."""
        if x_bkd.ndim != 3 or x_bkd.shape[-1] != self.in_dim:
            raise ValueError(f"Expected (B, K, {self.in_dim}), got {tuple(x_bkd.shape)}")
        bsz, n_cand, _ = x_bkd.shape
        mask_btk = self._normalize_cand_mask(cand_mask, bsz, 1, n_cand, x_bkd.device)

        h_in: torch.Tensor | None
        if h_prev is None:
            h_in = None
        elif h_prev.ndim == 4:
            h_in = h_prev.reshape(self.num_layers, bsz * n_cand, self.hidden_size)
        elif h_prev.ndim == 3:
            h_in = h_prev
        else:
            raise ValueError(f"h_prev must be 3D or 4D, got {h_prev.ndim}D")

        x_seq = x_bkd.reshape(bsz * n_cand, 1, self.in_dim)
        gru_out, h_next_flat = self.gru(x_seq, h_in)
        h_btkd = gru_out.reshape(bsz, n_cand, 1, self.hidden_size).permute(0, 2, 1, 3)
        out_seq = self._encode_tokens(h_btkd, mask_btk)
        out = {k: v.squeeze(1) for k, v in out_seq.items()}
        h_next = h_next_flat.reshape(self.num_layers, bsz, n_cand, self.hidden_size)
        return out, h_next

    def forward(
        self,
        x_bktd: torch.Tensor,
        cand_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        return self.forward_sequence(x_bktd, cand_mask=cand_mask)
