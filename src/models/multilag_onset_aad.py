"""Strictly causal Onset-Augmented Multi-Lag Cortical TRF Decoder (`MultiLagOnsetAADNet` v2).

Fixes v1's 3 bugs while preserving strict causality and exact `EEG == 0 -> 0` neutrality:
  1. Per-timestep Channel GroupNorm (`GroupNorm(4, D)` across channels at each `t` independently):
     prevents activation collapse/explosion in fp16 with zero future-timestep leakage.
  2. Shared `(1 -> D)` temporal encoder across all `16` audio bands (`8` Gammatone + `8` causal
     band-onsets) with learned softmax `band_logits`, matching `RefCAADModel`'s inductive bias.
  3. Learned channel projection `w_ch: D -> 1` (instead of unweighted `mean(dim=-1)`) so
     positively and negatively correlated neural-audio components never cancel to zero.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_causal_onset_audio(aud_bkmt: torch.Tensor) -> torch.Tensor:
    """Expand `(B, K, 8, T)` Gammatone envelopes -> `(B, K, 16, T)` strictly causal bands.

    Channels `0..7`: raw 8-band Gammatone envelopes `A(t)`.
    Channels `8..15`: half-wave rectified 1-step causal onsets `max(0, A(t) - A(t-1))` (scaled).
    """
    if aud_bkmt.ndim != 4 or aud_bkmt.shape[2] != 8:
        raise ValueError(f"Expected (B, K, 8, T), got {aud_bkmt.shape}")
    d1 = F.relu(aud_bkmt[:, :, :, 1:] - aud_bkmt[:, :, :, :-1])
    d1 = F.pad(d1, (1, 0)) * 4.0
    return torch.cat([aud_bkmt, d1], dim=2)


class _BiasFreeCausalConv1d(nn.Module):
    """Strictly causal 1D convolution without bias."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.pad, 0)))


class _StepChannelNorm(nn.Module):
    """Bias-free, strictly causal per-timestep channel RMS norm (preserves `0 -> 0`)."""

    def __init__(self, ch: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, ch, 1))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T) -> normalize across C at each t independently (zero temporal leakage)
        rms = torch.sqrt((x * x).mean(dim=1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


class _CausalResEncoder(nn.Module):
    """Dilated causal TCN with per-step channel norm and exact `0 -> 0` preservation."""

    def __init__(self, in_ch: int, d_model: int = 16, dilations: Sequence[int] = (1, 2, 4, 8, 16), dropout: float = 0.1) -> None:
        super().__init__()
        self.stem = nn.Conv1d(in_ch, d_model, kernel_size=1, bias=False)
        self.convs = nn.ModuleList([_BiasFreeCausalConv1d(d_model, d_model, kernel_size=3, dilation=d) for d in dilations])
        self.norms = nn.ModuleList([_StepChannelNorm(d_model) for _ in dilations])
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for conv, norm in zip(self.convs, self.norms):
            res = h
            h = F.elu(norm(conv(h)))
            h = self.drop(h)
            if h.shape == res.shape:
                h = h + res
        return h


class MultiLagOnsetAADNet(nn.Module):
    """Causal 6-ch EEG + 16-band Onset-Audio decoder with 0–375 ms cortical lag bank."""

    def __init__(
        self,
        *,
        n_eeg_ch: int = 6,
        n_aud_bands: int = 16,
        d_model: int = 16,
        n_segments: int = 5,
        lags_samples: Sequence[int] = (0, 3, 6, 9, 12, 15, 18, 21, 24),
        crop_warmup: int = 32,
        norm_tol: float = 1e-6,
    ) -> None:
        super().__init__()
        self.n_eeg_ch = int(n_eeg_ch)
        self.n_aud_bands = int(n_aud_bands)
        self.d_model = int(d_model)
        self.n_segments = int(n_segments)
        self.lags = tuple(int(l) for l in lags_samples)
        self.crop_warmup = int(crop_warmup)
        self.norm_tol = float(norm_tol)

        self.eeg_enc = _CausalResEncoder(n_eeg_ch, d_model=d_model)
        self.eeg_proj = nn.Conv1d(d_model, d_model, kernel_size=1, bias=False)

        # Shared 1-band audio encoder across all 16 bands (8 Gammatone + 8 causal onsets)
        self.aud_enc = _CausalResEncoder(1, d_model=d_model)
        self.band_logits = nn.Parameter(torch.zeros(n_aud_bands, dtype=torch.float32))

        # Learned channel + segment + lag projection (prevents +/- channel cancellation!)
        self.w_ch = nn.Linear(d_model, 1, bias=False)
        self.lag_seg_w = nn.Parameter(torch.ones(n_segments, len(self.lags), dtype=torch.float32) / len(self.lags))
        self.log_tau = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def forward_with_segments(
        self, eeg_btc: torch.Tensor, aud_bkmt_raw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(logits_4way (B, K), seg_logits (B, n_seg, K))`."""
        bsz, _, _ = eeg_btc.shape
        _, k_cand, _, t_len = aud_bkmt_raw.shape

        # 1. Encode EEG: (B, 6, T) -> (B, D, T)
        e_feat = self.eeg_proj(self.eeg_enc(eeg_btc.transpose(1, 2)))

        # 2. Expand to 16 bands and encode with shared 1-band encoder, then band-softmax mix
        aud_16 = compute_causal_onset_audio(aud_bkmt_raw)  # (B, K, 16, T)
        a_flat = aud_16.reshape(bsz * k_cand * self.n_aud_bands, 1, t_len)
        a_enc = self.aud_enc(a_flat).view(bsz, k_cand, self.n_aud_bands, self.d_model, t_len)
        bw = F.softmax(self.band_logits, dim=0).view(1, 1, self.n_aud_bands, 1, 1)
        a_feat = (a_enc * bw).sum(dim=2)  # (B, K, D, T)

        max_lag = max(self.lags)
        start = max(self.crop_warmup, max_lag)
        e_c = e_feat[:, :, start:]
        t_c = e_c.shape[-1]
        seg_len = t_c // self.n_segments
        t_use = seg_len * self.n_segments
        e_c = e_c[:, :, -t_use:]
        e_segs = e_c.view(bsz, self.d_model, self.n_segments, seg_len).permute(0, 2, 1, 3)  # (B, S, D, L)
        e_segs = e_segs - e_segs.mean(dim=-1, keepdim=True)
        e_norm = torch.sqrt((e_segs * e_segs).sum(dim=-1) + 1e-12)

        # 3. Correlate EEG(t) against causally delayed Audio(t - lag) + learned w_ch projection
        lag_scores: list[torch.Tensor] = []
        a_tail_start = t_len - t_use
        for lag in self.lags:
            a_l = a_feat[:, :, :, a_tail_start - lag : t_len - lag]
            a_segs = a_l.view(bsz, k_cand, self.d_model, self.n_segments, seg_len).permute(0, 1, 3, 2, 4)
            a_segs = a_segs - a_segs.mean(dim=-1, keepdim=True)
            a_norm = torch.sqrt((a_segs * a_segs).sum(dim=-1) + 1e-12)

            num = (e_segs[:, None, :, :, :] * a_segs).sum(dim=-1)  # (B, K, S, D)
            den = e_norm[:, None, :, :] * a_norm
            c = torch.where((e_norm[:, None, :, :] > self.norm_tol) & (a_norm > self.norm_tol), num / (den + 1e-8), 0.0)
            # Project D -> 1 via learned w_ch (no sign cancellation!) -> (B, K, S)
            lag_scores.append(self.w_ch(c).squeeze(-1))

        corr_bksl = torch.stack(lag_scores, dim=-1)  # (B, K, S, L_lags)
        scale = torch.exp(torch.clamp(self.log_tau, max=math.log(50.0)))
        seg_raw = (corr_bksl * self.lag_seg_w[None, None, :, :]).sum(dim=-1) * scale
        seg_logits = seg_raw - seg_raw.mean(dim=1, keepdim=True)
        logits = seg_logits.mean(dim=-1)
        return logits, seg_logits.permute(0, 2, 1)

    def forward(self, eeg_btc: torch.Tensor, aud_bkmt_raw: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_segments(eeg_btc, aud_bkmt_raw)
        return logits
