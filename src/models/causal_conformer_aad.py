"""Strictly Causal 6-ch Ear-EEG + Audio Conformer AAD Network (~140k params).

V3 replacement for `GammatoneOnsetAADNet` with drop-in compatibility for
`RawDynamicAADPipeline` and `v2_ensemble_loader`:
  - Strictly causal 6-ch Ear-EEG front-end: spatial `Conv1d(6 -> d_model=32)` +
    causal depthwise dilated Conformer blocks + causal upper-tri `-inf` masked
    4-head `MultiheadAttention` (`is_causal=True`) + per-step `LayerNorm` over
    channel dim `D` only (NEVER normalizing over time).
  - Parallel `gammatone` (8-band) and `onset_flux` (`compute_causal_normalized_onsets`)
    branches, each combining `SegmentedCouplingHead` with strictly causal
    bidirectional EEG<->Audio cross-attention readout.
  - Algebraic Zero-EEG Neutrality: bias-free EEG/cross-attention paths plus
    `eeg_active_gate = torch.tanh(eeg_rms * 10.0)` gating the final coupling
    contribution so `eeg_btc == 0` yields exact `0.0` (`max |couple_logits| < 1e-6`).
  - Subject-invariant `GradientReversal` classifier (`subj_adv_head`) over
    `n_subjects=20` exposed via `forward_detailed(..., include_train_heads=True)`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.maestro_classification import grad_reverse
from src.models.parallel_multifeature_aad import compute_causal_normalized_onsets
from src.models.ref_c_aad import SegmentedCouplingHead


def _make_causal_attn_mask(
    t_q: int,
    t_k: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return `(t_q, t_k)` upper-triangular `-inf` mask preventing attention to `j > i`."""
    return torch.triu(
        torch.full((t_q, t_k), float("-inf"), device=device, dtype=dtype),
        diagonal=1,
    )


def _compute_eeg_active_gate(eeg_btc: torch.Tensor) -> torch.Tensor:
    """Return `(B,)` gate `tanh(eeg_rms * 10.0)` that is exact `0.0` when `eeg_btc == 0`."""
    eeg_ms = eeg_btc.float().pow(2).mean(dim=(1, 2))
    eeg_rms = torch.where(
        eeg_ms > 0.0,
        torch.sqrt(eeg_ms.clamp(min=1e-24)),
        torch.zeros_like(eeg_ms),
    )
    return torch.tanh(eeg_rms * 10.0)


def _safe_mean_std_pool(x_btd: torch.Tensor) -> torch.Tensor:
    """Pool `(B, T, D) -> (B, 2*D)` using variance epsilon safe for zero inputs."""
    mean = x_btd.mean(dim=1)
    std = torch.sqrt(x_btd.var(dim=1, unbiased=False) + 1e-6)
    return torch.cat([mean, std], dim=-1)


class StepLayerNorm(nn.Module):
    """Per-time-step LayerNorm strictly over channel dim `D` (never over time)."""

    def __init__(self, num_channels: int, eps: float = 1e-5, bias: bool = False) -> None:
        super().__init__()
        self.num_channels = int(num_channels)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.num_channels))
        self.bias = nn.Parameter(torch.zeros(self.num_channels)) if bias else None

    def forward(self, x_btd: torch.Tensor) -> torch.Tensor:
        x_f = x_btd.float()
        mean = x_f.mean(dim=-1, keepdim=True)
        var = ((x_f - mean) ** 2).mean(dim=-1, keepdim=True)
        # Clamp variance at 1e-2 (max gain <= 10x) so near-zero/padded steps never explode across 5 blocks
        normed = (x_f - mean) * torch.rsqrt(var.clamp(min=1e-2) + self.eps)
        out = normed * self.weight.float()
        if self.bias is not None:
            out = out + self.bias.float()
        return out.to(x_btd.dtype)


class StepLayerNorm1d(nn.Module):
    """Per-time-step LayerNorm over channel dim `C` for `(B, C, T)` tensors."""

    def __init__(self, num_channels: int, eps: float = 1e-5, bias: bool = False) -> None:
        super().__init__()
        self.norm = StepLayerNorm(num_channels, eps=eps, bias=bias)

    def forward(self, x_bct: torch.Tensor) -> torch.Tensor:
        return self.norm(x_bct.transpose(1, 2)).transpose(1, 2)


class CausalDepthwiseConv1d(nn.Module):
    """Strictly causal left-only padded depthwise dilated Conv1d on `(B, C, T)`."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 7,
        dilation: int = 1,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.left_pad = (int(kernel_size) - 1) * int(dilation)
        self.conv = nn.Conv1d(
            int(channels),
            int(channels),
            kernel_size=int(kernel_size),
            dilation=int(dilation),
            padding=0,
            groups=int(channels),
            bias=bias,
        )

    def forward(self, x_bct: torch.Tensor) -> torch.Tensor:
        if self.left_pad > 0:
            x_bct = F.pad(x_bct, (self.left_pad, 0))
        return self.conv(x_bct)


class _CausalConformerConvModule(nn.Module):
    """Strictly causal Conformer convolution module (bias-free, step LayerNorm only)."""

    def __init__(
        self,
        d_model: int = 32,
        kernel_size: int = 7,
        dilation: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm = StepLayerNorm(d_model, bias=False)
        self.pw_in = nn.Conv1d(d_model, 2 * d_model, kernel_size=1, bias=False)
        self.dw = CausalDepthwiseConv1d(d_model, kernel_size=kernel_size, dilation=dilation, bias=False)
        self.dw_norm = StepLayerNorm1d(d_model, bias=False)
        self.act = nn.SiLU()
        self.pw_out = nn.Conv1d(d_model, d_model, kernel_size=1, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x_btd: torch.Tensor) -> torch.Tensor:
        h = self.norm(x_btd).transpose(1, 2)  # (B, D, T)
        h = F.glu(self.pw_in(h), dim=1)
        h = self.act(self.dw_norm(self.dw(h)))
        h = self.drop(self.pw_out(h))
        return h.transpose(1, 2)


class _CausalMacaronFFN(nn.Module):
    """Bias-free Macaron feed-forward sublayer with per-step LayerNorm."""

    def __init__(self, d_model: int = 32, expansion: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        hid = int(d_model) * int(expansion)
        self.norm = StepLayerNorm(d_model, bias=False)
        self.fc1 = nn.Linear(d_model, hid, bias=False)
        self.act = nn.SiLU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hid, d_model, bias=False)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x_btd: torch.Tensor) -> torch.Tensor:
        h = self.norm(x_btd)
        h = self.drop1(self.act(self.fc1(h)))
        return self.drop2(self.fc2(h))


class _CausalSelfAttention(nn.Module):
    """Strictly causal 4-head MultiheadAttention with upper-tri `-inf` mask."""

    def __init__(self, d_model: int = 32, n_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = StepLayerNorm(d_model, bias=False)
        self.mha = nn.MultiheadAttention(
            embed_dim=int(d_model),
            num_heads=int(n_heads),
            dropout=float(dropout),
            batch_first=True,
            bias=False,
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x_btd: torch.Tensor) -> torch.Tensor:
        h = self.norm(x_btd)
        t_len = h.size(1)
        attn_mask = _make_causal_attn_mask(t_len, t_len, h.device, h.dtype)
        out, _ = self.mha(h, h, h, attn_mask=attn_mask, need_weights=False, is_causal=True)
        return self.drop(out)


class _CausalConformerBlock(nn.Module):
    """Pre-LN Macaron-style strictly causal dilated Conformer block."""

    def __init__(
        self,
        d_model: int = 32,
        n_heads: int = 4,
        conv_kernel: int = 7,
        dilation: int = 1,
        ffn_expansion: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.ffn1 = _CausalMacaronFFN(d_model=d_model, expansion=ffn_expansion, dropout=dropout)
        self.attn = _CausalSelfAttention(d_model=d_model, n_heads=n_heads, dropout=dropout)
        self.conv = _CausalConformerConvModule(
            d_model=d_model,
            kernel_size=conv_kernel,
            dilation=dilation,
            dropout=dropout,
        )
        self.ffn2 = _CausalMacaronFFN(d_model=d_model, expansion=ffn_expansion, dropout=dropout)

    def forward(self, x_btd: torch.Tensor) -> torch.Tensor:
        x = x_btd + 0.25 * self.ffn1(x_btd)
        x = x + 0.5 * self.attn(x)
        x = x + 0.5 * self.conv(x)
        return x + 0.25 * self.ffn2(x)


class _CausalDSTCNBlock(nn.Module):
    """Strictly causal GLU + depthwise-separable dilated residual conv block (O(T))."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 7,
        dilation: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = StepLayerNorm1d(channels, bias=False)
        self.pw_in = nn.Conv1d(channels, 2 * channels, kernel_size=1, bias=False)
        self.dw = CausalDepthwiseConv1d(channels, kernel_size=kernel_size, dilation=dilation, bias=False)
        self.norm2 = StepLayerNorm1d(channels, bias=False)
        self.pw_out = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x_bct: torch.Tensor) -> torch.Tensor:
        h = F.glu(self.pw_in(self.norm1(x_bct)), dim=1)
        h = self.act(self.norm2(self.dw(h)))
        h = self.drop(self.pw_out(h))
        return x_bct + h


class CausalEEGConformerFrontEnd(nn.Module):
    """Strictly causal 6-ch Ear-EEG front-end (`Conv1d(6 -> 32)` + dilated causal Conformers)."""

    def __init__(
        self,
        in_channels: int = 6,
        d_model: int = 32,
        n_heads: int = 4,
        dilations: Sequence[int] = (1, 2, 4, 8, 16),
        conv_kernel: int = 7,
        ffn_expansion: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.d_model = int(d_model)
        self.spatial_conv = nn.Conv1d(self.in_channels, self.d_model, kernel_size=1, bias=False)
        self.spatial_norm = StepLayerNorm1d(self.d_model, bias=False)
        self.stem_dw = CausalDepthwiseConv1d(self.d_model, kernel_size=7, dilation=1, bias=False)
        self.stem_pw = nn.Conv1d(self.d_model, self.d_model, kernel_size=1, bias=False)
        self.stem_norm = StepLayerNorm1d(self.d_model, bias=False)
        self.stem_act = nn.SiLU()
        self.stem_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [
                _CausalConformerBlock(
                    d_model=self.d_model,
                    n_heads=int(n_heads),
                    conv_kernel=int(conv_kernel),
                    dilation=int(d),
                    ffn_expansion=int(ffn_expansion),
                    dropout=float(dropout),
                )
                for d in dilations
            ]
        )
        self.final_norm = StepLayerNorm(self.d_model, bias=False)

    def forward(self, eeg_btc: torch.Tensor) -> torch.Tensor:
        """eeg_btc: `(B, T, C)` -> `(B, T, d_model)`."""
        h = self.stem_act(self.spatial_norm(self.spatial_conv(eeg_btc.transpose(1, 2))))
        h = self.stem_drop(self.stem_act(self.stem_norm(self.stem_pw(self.stem_dw(h)))))
        x = h.transpose(1, 2).contiguous()
        for blk in self.blocks:
            x = blk(x)
        return self.final_norm(x)


class CausalAudioBranchEncoder(nn.Module):
    """Strictly causal 8-band audio encoder (`Conv1d(8 -> D)` + causal gated dilated DS-TCN)."""

    def __init__(
        self,
        in_bands: int = 8,
        d_model: int = 32,
        conv_kernel: int = 7,
        dilations: Sequence[int] = (1, 2, 4, 8, 16),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.spatial_conv = nn.Conv1d(int(in_bands), int(d_model), kernel_size=1, bias=False)
        self.spatial_norm = StepLayerNorm1d(int(d_model), bias=False)
        self.act = nn.SiLU()
        self.ds_blocks = nn.ModuleList(
            [
                _CausalDSTCNBlock(int(d_model), kernel_size=int(conv_kernel), dilation=int(d), dropout=float(dropout))
                for d in dilations
            ]
        )
        self.final_norm = StepLayerNorm1d(int(d_model), bias=False)

    def forward(self, aud_bkmt: torch.Tensor) -> torch.Tensor:
        """Encode `(B, K, M, T)` -> `(B, K, T, D)` strictly causally."""
        bsz, n_cand, n_m, n_t = aud_bkmt.shape
        x = aud_bkmt.reshape(bsz * n_cand, n_m, n_t)
        h = self.act(self.spatial_norm(self.spatial_conv(x)))
        for blk in self.ds_blocks:
            h = blk(h)
        h = self.final_norm(h)
        return h.transpose(1, 2).contiguous().view(bsz, n_cand, n_t, -1)


class _SafeSpatialHead(nn.Module):
    """Attended-speaker spatial head using zero-safe variance pooling."""

    def __init__(self, d_in: int, n_spk: int = 4, hidden: int = 32, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * int(d_in), int(hidden)),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden), int(n_spk)),
        )

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        return self.net(_safe_mean_std_pool(emb))


class _SafeAudioOnlyAdversary(nn.Module):
    """Gradient-reversed audio-only adversary using zero-safe variance pooling."""

    def __init__(self, d_common: int, hidden: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * int(d_common), int(hidden)),
            nn.ReLU(),
            nn.Linear(int(hidden), 1),
        )

    def forward(self, audio_encs: list[torch.Tensor], lam: float = 1.0) -> torch.Tensor:
        f = torch.stack([_safe_mean_std_pool(a) for a in audio_encs], dim=1)
        return self.net(grad_reverse(f, lam)).squeeze(-1)


class SubjectAdversary(nn.Module):
    """Subject-invariant GradientReversal classifier over `n_subjects`."""

    def __init__(
        self,
        d_in: int,
        n_subjects: int = 20,
        hidden: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * int(d_in), int(hidden)),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden), int(n_subjects)),
        )

    def forward(self, eeg_feat_btd: torch.Tensor, lam: float = 1.0) -> torch.Tensor:
        return self.net(grad_reverse(_safe_mean_std_pool(eeg_feat_btd), lam))


class _ConformerCouplingBranch(nn.Module):
    """Single causal EEG-Audio branch (`SegmentedCouplingHead` + causal EEG<->Audio cross-attn)."""

    XATTN_STRIDE: int = 4  # 64 Hz -> 16 Hz causal cross-attention tokens (62.5 ms/step)

    def __init__(
        self,
        *,
        d_model: int = 32,
        d_common: int = 32,
        audio_n_bands: int = 8,
        n_heads: int = 4,
        n_segments: int = 5,
        dropout: float = 0.1,
        n_classes: int = 4,
    ) -> None:
        super().__init__()
        self.d_common = int(d_common)
        self.eeg_proj = nn.Linear(int(d_model), self.d_common, bias=False)
        self.audio_encoder = CausalAudioBranchEncoder(
            in_bands=int(audio_n_bands),
            d_model=self.d_common,
            conv_kernel=7,
            dilations=(1, 2, 4, 8, 16),
            dropout=float(dropout),
        )
        self.head = SegmentedCouplingHead(self.d_common, n_segments=int(n_segments))

        # Causal 4-tap anti-alias filters before 16 Hz cross-attention (strictly causal, bias-free)
        self.eeg_aa = CausalDepthwiseConv1d(self.d_common, kernel_size=self.XATTN_STRIDE, dilation=1, bias=False)
        self.aud_aa = CausalDepthwiseConv1d(self.d_common, kernel_size=self.XATTN_STRIDE, dilation=1, bias=False)

        # Strictly causal bidirectional EEG <-> Audio cross-attention readout (bias-free)
        self.norm_e = StepLayerNorm(self.d_common, bias=False)
        self.norm_a = StepLayerNorm(self.d_common, bias=False)
        self.cross_e2a = nn.MultiheadAttention(
            self.d_common, int(n_heads), dropout=float(dropout), batch_first=True, bias=False
        )
        self.cross_a2e = nn.MultiheadAttention(
            self.d_common, int(n_heads), dropout=float(dropout), batch_first=True, bias=False
        )
        self.xattn_score = nn.Linear(self.d_common, 1, bias=False)
        self.xattn_log_scale = nn.Parameter(torch.tensor(0.0))

        self.spatial_head = _SafeSpatialHead(self.d_common, n_spk=int(n_classes))
        self.adversary = _SafeAudioOnlyAdversary(self.d_common)

    def encode_eeg_branch(self, eeg_feat_btd: torch.Tensor) -> torch.Tensor:
        return self.eeg_proj(eeg_feat_btd)

    def compute_sequences(
        self,
        b_enc: torch.Tensor,
        aud_bkmt: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(a_bktd [B,K,T,D], x_score_bkt [B,K,T_x])` strictly causally."""
        bsz, n_cand, _, n_t = aud_bkmt.shape
        a_bktd = self.audio_encoder(aud_bkmt)

        b_smooth = self.eeg_aa(b_enc.transpose(1, 2)).transpose(1, 2)
        a_smooth = self.aud_aa(a_bktd.reshape(bsz * n_cand, n_t, self.d_common).transpose(1, 2)).transpose(1, 2)

        if n_t >= self.XATTN_STRIDE:
            b_sub = b_smooth[:, self.XATTN_STRIDE - 1 :: self.XATTN_STRIDE, :]
            a_sub = a_smooth[:, self.XATTN_STRIDE - 1 :: self.XATTN_STRIDE, :]
        else:
            b_sub = b_smooth
            a_sub = a_smooth

        t_x = b_sub.size(1)
        b_exp = (
            self.norm_e(b_sub)
            .unsqueeze(1)
            .expand(bsz, n_cand, t_x, self.d_common)
            .reshape(bsz * n_cand, t_x, self.d_common)
            .contiguous()
        )
        a_flat = self.norm_a(a_sub).contiguous()
        attn_mask = _make_causal_attn_mask(t_x, t_x, b_enc.device, b_enc.dtype)

        a_att, _ = self.cross_e2a(b_exp, a_flat, a_flat, attn_mask=attn_mask, need_weights=False, is_causal=True)
        b_att, _ = self.cross_a2e(a_flat, b_exp, b_exp, attn_mask=attn_mask, need_weights=False, is_causal=True)

        a_att_bktd = a_att.view(bsz, n_cand, t_x, self.d_common)
        b_att_bktd = b_att.view(bsz, n_cand, t_x, self.d_common)
        a_sub_bktd = a_sub.view(bsz, n_cand, t_x, self.d_common)

        # Sample-wise L2-normalized interaction (exact 0.0 when b_enc == 0 or a_bktd == 0, NaN-safe backward)
        b_f = b_sub.float()
        a_f = a_sub_bktd.float()
        a_att_f = a_att_bktd.float()
        b_att_f = b_att_bktd.float()

        u_b = b_f * torch.rsqrt(b_f.pow(2).sum(dim=-1, keepdim=True).clamp(min=1e-12))
        u_a = a_f * torch.rsqrt(a_f.pow(2).sum(dim=-1, keepdim=True).clamp(min=1e-12))
        u_a_att = a_att_f * torch.rsqrt(a_att_f.pow(2).sum(dim=-1, keepdim=True).clamp(min=1e-12))
        u_b_att = b_att_f * torch.rsqrt(b_att_f.pow(2).sum(dim=-1, keepdim=True).clamp(min=1e-12))

        x_tok = (u_b.unsqueeze(1) * u_a_att + u_b_att * u_a).to(self.xattn_score.weight.dtype)
        x_score_t = self.xattn_score(x_tok).squeeze(-1)  # (B, K, T_x)
        return a_bktd, x_score_t

    def _pool_window(
        self,
        b_slice: torch.Tensor,
        a_slice: torch.Tensor,
        x_slice: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        b_segs = torch.tensor_split(b_slice, self.head.n_segments, dim=1)
        a_segs = torch.tensor_split(a_slice, self.head.n_segments, dim=2)
        corrs = [self.head.corr(bs[:, None, :, :], asg) for bs, asg in zip(b_segs, a_segs)]
        c_all = torch.cat(corrs, dim=-1)
        s_seg = self.head.seg_w(c_all).squeeze(-1) * self.head.log_tau.exp()
        s_xattn = x_slice.float().mean(dim=-1) * self.xattn_log_scale.exp()
        s_raw = s_seg + s_xattn
        s_centered = s_raw - s_raw.mean(dim=1, keepdim=True)
        return s_centered * gate.unsqueeze(-1)

    def score_candidates(
        self,
        b_enc: torch.Tensor,
        aud_bkmt: torch.Tensor,
        gate: torch.Tensor,
        *,
        return_audio_encs: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        a_bktd, x_score_t = self.compute_sequences(b_enc, aud_bkmt)
        s = self._pool_window(b_enc, a_bktd, x_score_t, gate)
        return s, (a_bktd if return_audio_encs else None)

    def score_candidates_multihorizon(
        self,
        b_enc: torch.Tensor,
        aud_bkmt: torch.Tensor,
        eeg_btc: torch.Tensor,
        horizons_64hz: tuple[int, ...] = (128, 320, 640),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        a_bktd, x_score_t = self.compute_sequences(b_enc, aud_bkmt)
        t_full = int(b_enc.shape[1])
        t_x_full = int(x_score_t.shape[2])
        gate_full = _compute_eeg_active_gate(eeg_btc)
        s_full = self._pool_window(b_enc, a_bktd, x_score_t, gate_full)

        mh_list: list[torch.Tensor] = []
        min_len = self.head.n_segments * 2
        for h in horizons_64hz:
            tc_h = min(t_full, max(min_len, int(h)))
            if tc_h >= t_full:
                mh_list.append(s_full)
            else:
                tx_h = min(t_x_full, max(1, tc_h // self.XATTN_STRIDE))
                gate_h = _compute_eeg_active_gate(eeg_btc[:, -tc_h:, :])
                mh_list.append(
                    self._pool_window(
                        b_enc[:, -tc_h:, :],
                        a_bktd[:, :, -tc_h:, :],
                        x_score_t[:, :, -tx_h:],
                        gate_h,
                    )
                )
        return s_full, torch.stack(mh_list, dim=-1)


class CausalConformerAADNet(nn.Module):
    """Strictly causal 6-ch Ear-EEG + Audio Conformer AAD Network (~140k params)."""

    BRANCH_NAMES: tuple[str, ...] = ("gammatone", "onset_flux")

    def __init__(
        self,
        *,
        n_eeg_ch: int = 6,
        audio_n_bands: int = 8,
        d_model: int = 32,
        d_common: int = 32,
        n_eeg_blocks: int = 5,
        n_heads: int = 4,
        conv_kernel: int = 7,
        ffn_expansion: int = 2,
        n_segments: int = 5,
        dropout: float = 0.1,
        n_classes: int = 4,
        n_subjects: int = 20,
        gammatone_weight: float = 0.65,
    ) -> None:
        super().__init__()
        self.n_eeg_ch = int(n_eeg_ch)
        self.audio_n_bands = int(audio_n_bands)
        self.d_model = int(d_model)
        self.d_common = int(d_common)
        self.n_classes = int(n_classes)
        self.n_subjects = int(n_subjects)
        self.gammatone_weight = float(gammatone_weight)
        self.onset_weight = 1.0 - self.gammatone_weight

        dilations = tuple(2 ** i for i in range(int(n_eeg_blocks)))
        self.eeg_frontend = CausalEEGConformerFrontEnd(
            in_channels=self.n_eeg_ch,
            d_model=self.d_model,
            n_heads=int(n_heads),
            dilations=dilations,
            conv_kernel=int(conv_kernel),
            ffn_expansion=int(ffn_expansion),
            dropout=float(dropout),
        )
        self.branches = nn.ModuleDict(
            {
                name: _ConformerCouplingBranch(
                    d_model=self.d_model,
                    d_common=self.d_common,
                    audio_n_bands=self.audio_n_bands,
                    n_heads=int(n_heads),
                    n_segments=int(n_segments),
                    dropout=float(dropout),
                    n_classes=self.n_classes,
                )
                for name in self.BRANCH_NAMES
            }
        )
        self.subj_adv_head = SubjectAdversary(
            d_in=self.d_model,
            n_subjects=self.n_subjects,
            hidden=32,
            dropout=float(dropout),
        )

    def encode_eeg(self, eeg_btc: torch.Tensor) -> torch.Tensor:
        """Strictly causal EEG encoder `(B, T, 6) -> (B, T, d_model)`."""
        return self.eeg_frontend(eeg_btc)

    def forward_detailed(
        self,
        eeg_btc: torch.Tensor,
        aud_gam_bkmt: torch.Tensor,
        *,
        spk_of_slot: torch.Tensor | None = None,
        subj_ids: torch.Tensor | None = None,
        adv_lam: float = 1.0,
        include_train_heads: bool = False,
    ) -> dict[str, Any]:
        del subj_ids  # Accepted for training API parity; subject labels are never read by the network.
        aud_ons_bkmt = compute_causal_normalized_onsets(aud_gam_bkmt)
        inputs_map = {"gammatone": aud_gam_bkmt, "onset_flux": aud_ons_bkmt}

        eeg_feat = self.eeg_frontend(eeg_btc)
        gate = _compute_eeg_active_gate(eeg_btc)

        branch_logits: dict[str, torch.Tensor] = {}
        branch_brain: dict[str, torch.Tensor] = {}
        branch_aud: dict[str, torch.Tensor] = {}

        for name in self.BRANCH_NAMES:
            br: _ConformerCouplingBranch = self.branches[name]  # type: ignore[assignment]
            b_enc = br.encode_eeg_branch(eeg_feat)
            s_m, a_bktd = br.score_candidates(
                b_enc,
                inputs_map[name],
                gate,
                return_audio_encs=include_train_heads,
            )
            branch_logits[name] = s_m
            if include_train_heads:
                assert a_bktd is not None
                branch_brain[name] = b_enc
                branch_aud[name] = a_bktd

        couple_logits = (
            self.gammatone_weight * branch_logits["gammatone"]
            + self.onset_weight * branch_logits["onset_flux"]
        )
        out: dict[str, Any] = {
            "couple_logits": couple_logits,
            "branch_logits": branch_logits,
        }
        if include_train_heads:
            out["eeg_feat"] = eeg_feat
            out["subj_adv_logits"] = self.subj_adv_head(eeg_feat * gate.view(-1, 1, 1), lam=float(adv_lam))
            out["branch_brain"] = branch_brain
            out["branch_aud"] = branch_aud
            spk_logits: dict[str, torch.Tensor] = {}
            adv_logits: dict[str, torch.Tensor] = {}
            n_cand = int(aud_gam_bkmt.shape[1])
            for name in self.BRANCH_NAMES:
                br = self.branches[name]  # type: ignore[assignment]
                spk_logits[name] = br.spatial_head(branch_brain[name])
                adv_logits[name] = br.adversary(
                    [branch_aud[name][:, k] for k in range(n_cand)],
                    lam=float(adv_lam),
                )
            out["branch_spk_logits"] = spk_logits
            out["branch_adv_logits"] = adv_logits
            if spk_of_slot is not None:
                fused_logits: dict[str, torch.Tensor] = {}
                for name in self.BRANCH_NAMES:
                    sp_slot = torch.gather(spk_logits[name], 1, spk_of_slot)
                    fused_logits[name] = branch_logits[name] + sp_slot
                out["branch_fused_logits"] = fused_logits
        return out

    def forward(self, eeg_btc: torch.Tensor, aud_gam_bkmt: torch.Tensor) -> torch.Tensor:
        return self.forward_detailed(eeg_btc, aud_gam_bkmt, include_train_heads=False)["couple_logits"]

    def forward_candidate_coupling(self, eeg_btc: torch.Tensor, audio_list: list[torch.Tensor]) -> torch.Tensor:
        """Drop-in `RawDynamicAADPipeline` compatibility for `(B, T, 6)` + `list[(B, T, 8)]`."""
        stacked_bktm = torch.stack(audio_list, dim=1)  # (B, K, T, M)
        return self.forward(eeg_btc, stacked_bktm.permute(0, 1, 3, 2).contiguous())

    def forward_multihorizon_coupling(
        self,
        eeg_btc: torch.Tensor,
        audio_list: list[torch.Tensor],
        horizons_64hz: tuple[int, ...] = (128, 320, 640),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One-pass `(s_full [B,K], s_mh [B,K,H])` pooling trailing causal horizons."""
        aud_gam_bkmt = torch.stack(audio_list, dim=1).permute(0, 1, 3, 2).contiguous()
        aud_ons_bkmt = compute_causal_normalized_onsets(aud_gam_bkmt)
        inputs_map = {"gammatone": aud_gam_bkmt, "onset_flux": aud_ons_bkmt}

        eeg_feat = self.eeg_frontend(eeg_btc)
        full_map: dict[str, torch.Tensor] = {}
        mh_map: dict[str, torch.Tensor] = {}
        for name in self.BRANCH_NAMES:
            br: _ConformerCouplingBranch = self.branches[name]  # type: ignore[assignment]
            b_enc = br.encode_eeg_branch(eeg_feat)
            sf, smh = br.score_candidates_multihorizon(
                b_enc,
                inputs_map[name],
                eeg_btc,
                horizons_64hz=horizons_64hz,
            )
            full_map[name] = sf
            mh_map[name] = smh

        s_full = self.gammatone_weight * full_map["gammatone"] + self.onset_weight * full_map["onset_flux"]
        s_mh = self.gammatone_weight * mh_map["gammatone"] + self.onset_weight * mh_map["onset_flux"]
        return s_full, s_mh
