"""Strictly causal Onset-Augmented Multi-Lag Cortical TRF Decoder (`MultiLagOnsetAADNet`).

Improvements over `RefCAADModel`:
  1. Causal Acoustic Onsets (`8 -> 18` channels): concatenates 8-band Gammatone envelopes
     with 8-band half-wave rectified 1-step onsets, broadband 1-step spectral flux, and
     broadband 6-step (~94 ms syllable-edge) spectral flux. Strictly causal (`t` uses `<= t`).
  2. Explicit Cortical Lag Bank (`0 .. 437.5 ms` @ 64 Hz): correlates `EEG(t)` against
     past `Audio(t - tau)` across 15 physiological TRF latencies (`tau = 0, 2, ..., 28`),
     producing a `(B, K, n_seg, n_lags)` TRF response surface instead of lag-0 only.
  3. Exact Zero-EEG Neutrality: all EEG conv/norm layers are bias-free, so `EEG == 0`
     produces identically `0.0` logits for every candidate.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_causal_onset_audio(aud_bkmt: torch.Tensor) -> torch.Tensor:
    """Expand `(B, K, 8, T)` Gammatone envelopes -> `(B, K, 18, T)` strictly causal multi-view audio.

    Channels:
      - `0..7`:   raw 8-band Gammatone envelopes `A(t)`
      - `8..15`:  per-band half-wave rectified causal onset `max(0, A(t) - A(t-1))` (scaled)
      - `16`:     broadband 1-step (~15.6 ms) spectral flux
      - `17`:     broadband 6-step (~93.8 ms) syllable-edge spectral flux
    """
    if aud_bkmt.ndim != 4 or aud_bkmt.shape[2] != 8:
        raise ValueError(f"Expected (B, K, 8, T), got {aud_bkmt.shape}")
    # 1-step causal difference (t=0 padded with 0 so zero future lookahead)
    d1 = F.relu(aud_bkmt[:, :, :, 1:] - aud_bkmt[:, :, :, :-1])
    d1 = F.pad(d1, (1, 0))
    # Scale onsets to match envelope magnitude (~4x boost for sharp N100/P200 edges)
    d1_scaled = d1 * 4.0

    # 6-step (~94 ms) causal syllable-edge onset
    d6 = F.relu(aud_bkmt[:, :, :, 6:] - aud_bkmt[:, :, :, :-6])
    d6 = F.pad(d6, (6, 0)) * 2.5

    sf1 = d1_scaled.mean(dim=2, keepdim=True)  # (B, K, 1, T)
    sf6 = d6.mean(dim=2, keepdim=True)         # (B, K, 1, T)
    return torch.cat([aud_bkmt, d1_scaled, sf1, sf6], dim=2)


class _BiasFreeCausalConv1d(nn.Module):
    """Strictly causal 1D convolution without bias (preserves `0 -> 0` exact neutrality)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5, dilation: int = 1) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.pad, 0)))


class _CausalTCNBlock(nn.Module):
    """Residual bias-free causal TCN block with GroupNorm(1) -> LayerNorm-free temporal causality."""

    def __init__(self, ch: int, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        self.conv1 = _BiasFreeCausalConv1d(ch, ch, kernel_size=kernel_size, dilation=dilation)
        self.conv2 = _BiasFreeCausalConv1d(ch, ch, kernel_size=kernel_size, dilation=dilation)
        self.drop = nn.Dropout(dropout)
        self.res_scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.conv1(x))
        h = self.drop(h)
        h = self.conv2(h)
        return x + self.res_scale * h


class MultiLagOnsetAADNet(nn.Module):
    """Causal 6-ch EEG + 18-ch Onset-Audio decoder with explicit 0–437.5 ms cortical lag bank."""

    def __init__(
        self,
        *,
        n_eeg_ch: int = 6,
        n_aud_in: int = 18,
        d_model: int = 24,
        n_segments: int = 5,
        lags_samples: Sequence[int] = (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28),
        crop_warmup: int = 32,
        norm_tol: float = 1e-6,
    ) -> None:
        super().__init__()
        self.n_eeg_ch = int(n_eeg_ch)
        self.n_aud_in = int(n_aud_in)
        self.d_model = int(d_model)
        self.n_segments = int(n_segments)
        self.lags = tuple(int(l) for l in lags_samples)
        self.crop_warmup = int(crop_warmup)
        self.norm_tol = float(norm_tol)

        self.eeg_stem = _BiasFreeCausalConv1d(n_eeg_ch, d_model, kernel_size=5, dilation=1)
        self.eeg_tcn = nn.Sequential(
            _CausalTCNBlock(d_model, kernel_size=5, dilation=1, dropout=0.1),
            _CausalTCNBlock(d_model, kernel_size=5, dilation=2, dropout=0.1),
            _CausalTCNBlock(d_model, kernel_size=5, dilation=4, dropout=0.1),
        )
        self.eeg_proj = nn.Conv1d(d_model, d_model, kernel_size=1, bias=False)

        self.aud_stem = _BiasFreeCausalConv1d(n_aud_in, d_model, kernel_size=5, dilation=1)
        self.aud_tcn = nn.Sequential(
            _CausalTCNBlock(d_model, kernel_size=5, dilation=1, dropout=0.1),
            _CausalTCNBlock(d_model, kernel_size=5, dilation=2, dropout=0.1),
        )
        self.aud_proj = nn.Conv1d(d_model, d_model, kernel_size=1, bias=False)

        # Learnable lag-segment TRF weighting & temperature
        self.lag_seg_w = nn.Parameter(torch.ones(n_segments, len(self.lags), dtype=torch.float32) / len(self.lags))
        self.log_tau = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def forward_with_segments(
        self, eeg_btc: torch.Tensor, aud_bkmt_raw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(logits_4way (B, K), seg_logits (B, n_seg, K))`."""
        bsz, _, _ = eeg_btc.shape
        _, k_cand, _, t_len = aud_bkmt_raw.shape

        # 1. Encode EEG: (B, 6, T) -> (B, D, T_crop)
        e_in = eeg_btc.transpose(1, 2)  # (B, 6, T)
        e_feat = self.eeg_proj(self.eeg_tcn(F.gelu(self.eeg_stem(e_in))))

        # 2. Expand & encode causal onset audio: (B*K, 18, T) -> (B, K, D, T)
        aud_18 = compute_causal_onset_audio(aud_bkmt_raw)
        a_flat = aud_18.reshape(bsz * k_cand, self.n_aud_in, t_len)
        a_feat = self.aud_proj(self.aud_tcn(F.gelu(self.aud_stem(a_flat)))).view(bsz, k_cand, self.d_model, t_len)

        max_lag = max(self.lags)
        start = max(self.crop_warmup, max_lag)
        e_c = e_feat[:, :, start:]  # (B, D, T_c)
        t_c = e_c.shape[-1]
        seg_len = t_c // self.n_segments
        t_use = seg_len * self.n_segments
        e_c = e_c[:, :, -t_use:]  # (B, D, n_seg * seg_len)
        e_segs = e_c.view(bsz, self.d_model, self.n_segments, seg_len).permute(0, 2, 1, 3)  # (B, S, D, L)
        e_segs = e_segs - e_segs.mean(dim=-1, keepdim=True)
        e_norm = torch.sqrt((e_segs * e_segs).sum(dim=-1) + 1e-12)  # (B, S, D)

        # 3. Correlate EEG(t) against causally delayed Audio(t - lag) for each physiological lag
        lag_corrs: list[torch.Tensor] = []
        a_tail_start = t_len - t_use
        for lag in self.lags:
            a_l = a_feat[:, :, :, a_tail_start - lag : t_len - lag]  # (B, K, D, t_use)
            a_segs = a_l.view(bsz, k_cand, self.d_model, self.n_segments, seg_len).permute(0, 1, 3, 2, 4)
            a_segs = a_segs - a_segs.mean(dim=-1, keepdim=True)
            a_norm = torch.sqrt((a_segs * a_segs).sum(dim=-1) + 1e-12)  # (B, K, S, D)

            num = (e_segs[:, None, :, :, :] * a_segs).sum(dim=-1)  # (B, K, S, D)
            den = e_norm[:, None, :, :] * a_norm
            c = torch.where((e_norm[:, None, :, :] > self.norm_tol) & (a_norm > self.norm_tol), num / (den + 1e-8), 0.0)
            # Mean Pearson r across D channels -> (B, K, S)
            lag_corrs.append(c.mean(dim=-1))

        # corr_bks_l: (B, K, S, L_lags)
        corr_bksl = torch.stack(lag_corrs, dim=-1)
        scale = torch.exp(torch.clamp(self.log_tau, max=math.log(50.0)))
        # (B, K, S)
        seg_raw = (corr_bksl * self.lag_seg_w[None, None, :, :]).sum(dim=-1) * scale
        seg_logits = seg_raw - seg_raw.mean(dim=1, keepdim=True)  # (B, K, S)
        logits = seg_logits.mean(dim=-1)  # (B, K)
        return logits, seg_logits.permute(0, 2, 1)  # (B, K), (B, S, K)

    def forward(self, eeg_btc: torch.Tensor, aud_bkmt_raw: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_segments(eeg_btc, aud_bkmt_raw)
        return logits
