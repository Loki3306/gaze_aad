"""Trial-level multiband EEG decomposition and residual encoder for E7."""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
from scipy.signal import butter, sosfiltfilt
import torch
import torch.nn as nn
import torch.nn.functional as F

E7_BANDS_HZ: Tuple[Tuple[float, float], ...] = (
    (1.0, 4.0),   # delta
    (4.0, 8.0),   # theta
    (8.0, 13.0),  # alpha
    (13.0, 30.0), # beta
)
E7_BAND_NAMES: Tuple[str, ...] = ("delta", "theta", "alpha", "beta")


def decompose_trial_multiband_sos(
    eeg_tc: np.ndarray,
    fs: float = 64.0,
    bands_hz: Sequence[Tuple[float, float]] = E7_BANDS_HZ,
    order: int = 2,
) -> np.ndarray:
    """Filter a complete EEG trial (T, C) into frequency bands before windowing.

    Args:
        eeg_tc: Full-trial EEG array of shape (T, C).
        fs: Sampling rate in Hz (default 64.0).
        bands_hz: Sequence of (low_hz, high_hz) bandpass edges.
        order: Butterworth filter order per section (2nd order SOS -> 4th order zero-phase).

    Returns:
        Float32 array of shape (T, C, len(bands_hz)), z-scored per band and channel.
    """
    arr = np.asarray(eeg_tc, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D (T, C) trial EEG, got shape {arr.shape}")
    if arr.shape[0] < 16:
        raise ValueError(f"Trial too short for zero-phase SOS filtering: T={arr.shape[0]}")

    nyq = 0.5 * float(fs)
    band_outputs = []
    for low_hz, high_hz in bands_hz:
        low = max(1e-4, float(low_hz) / nyq)
        high = min(0.999, float(high_hz) / nyq)
        if low >= high:
            raise ValueError(f"Invalid band ({low_hz}, {high_hz}) for fs={fs}")
        sos = butter(order, [low, high], btype="bandpass", output="sos")
        filtered = sosfiltfilt(sos, arr, axis=0)
        mean = filtered.mean(axis=0, keepdims=True)
        std = np.maximum(filtered.std(axis=0, keepdims=True), 1e-6)
        normed = (filtered - mean) / std
        normed = np.nan_to_num(normed, nan=0.0, posinf=0.0, neginf=0.0)
        band_outputs.append(normed.astype(np.float32))

    return np.stack(band_outputs, axis=-1)


class BandDilatedEncoder(nn.Module):
    """Compact dilated TCN encoder for a single EEG frequency band."""

    def __init__(
        self,
        in_channels: int = 6,
        width: int = 6,
        d_common: int = 16,
        dropout: float = 0.1,
        dilations: Tuple[int, ...] = (1, 2, 4),
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, width, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList()
        for d in dilations:
            self.blocks.append(
                nn.Sequential(
                    nn.Conv1d(width, width, kernel_size=3, padding=d, dilation=d),
                    nn.GroupNorm(1, width),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
            )
        # No dropout on the final residual embedding projection.
        self.out_proj = nn.Conv1d(width, d_common, kernel_size=1)

    def forward(self, x_bct: torch.Tensor) -> torch.Tensor:
        h = self.stem(x_bct)
        for blk in self.blocks:
            h = h + blk(h)
        return self.out_proj(h)


class MultibandEEGResidualBranch(nn.Module):
    """Independent-band TCN encoders fused via learned softmax weights (E7)."""

    def __init__(
        self,
        in_channels: int = 6,
        n_bands: int = 4,
        d_common: int = 16,
        band_width: int = 6,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.n_bands = int(n_bands)
        self.d_common = int(d_common)
        self.band_encoders = nn.ModuleList(
            [
                BandDilatedEncoder(
                    in_channels=self.in_channels,
                    width=int(band_width),
                    d_common=self.d_common,
                    dropout=float(dropout),
                )
                for _ in range(self.n_bands)
            ]
        )
        self.band_logits = nn.Parameter(torch.zeros(self.n_bands))
        # No final output dropout on residual representation.
        self.proj = nn.Conv1d(self.d_common, self.d_common, kernel_size=1)

    def band_weights(self) -> torch.Tensor:
        return F.softmax(self.band_logits, dim=0)

    def forward(self, eeg_bands: torch.Tensor) -> torch.Tensor:
        """Encode (B, T, C, n_bands) multiband EEG into (B, T, d_common)."""
        if eeg_bands.ndim != 4 or eeg_bands.shape[-1] != self.n_bands:
            raise ValueError(
                f"Expected (B, T, C, {self.n_bands}), got {tuple(eeg_bands.shape)}"
            )
        weights = self.band_weights()
        fused = None
        for b_idx, encoder in enumerate(self.band_encoders):
            x_bct = eeg_bands[..., b_idx].transpose(1, 2).contiguous()
            enc_b = encoder(x_bct)
            weighted = weights[b_idx] * enc_b
            fused = weighted if fused is None else (fused + weighted)
        out = self.proj(fused)
        return out.transpose(1, 2).contiguous()
