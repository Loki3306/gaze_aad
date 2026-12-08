"""Zero-initialized EEG channel reliability gating (G1) and temporal attention gating (G2)."""
from __future__ import annotations

import torch
import torch.nn as nn


class ChannelReliabilityGate(nn.Module):
    """Per-window, per-channel soft reliability gate over (B, T, C) EEG."""

    def __init__(
        self,
        n_channels: int = 6,
        hidden_dim: int = 16,
        max_delta: float = 0.5,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.max_delta = float(max_delta)
        self.mlp = nn.Sequential(
            nn.Linear(4, int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), 1),
        )
        self.gamma_ch = nn.Parameter(torch.zeros(1))
        self._last_gate: torch.Tensor | None = None

    def compute_channel_stats(self, eeg_btc: torch.Tensor) -> torch.Tensor:
        """Compute 4 quality features per channel: (B, C, 4)."""
        rms = torch.sqrt(eeg_btc.pow(2).mean(dim=1) + 1e-8)
        log_rms = torch.log(rms + 1e-6)

        if eeg_btc.shape[1] > 1:
            diff = eeg_btc[:, 1:, :] - eeg_btc[:, :-1, :]
            diff_rms = torch.sqrt(diff.pow(2).mean(dim=1) + 1e-8)
        else:
            diff_rms = rms
        log_diff_rms = torch.log(diff_rms + 1e-6)

        crest = eeg_btc.abs().amax(dim=1) / (rms + 1e-6)
        var = eeg_btc.var(dim=1, unbiased=False)
        var_ratio = var / (var.mean(dim=-1, keepdim=True) + 1e-6)
        return torch.stack([log_rms, log_diff_rms, crest, var_ratio], dim=-1)

    def forward(self, eeg_btc: torch.Tensor) -> torch.Tensor:
        """Return multiplicatively gated EEG (B, T, C)."""
        stats = self.compute_channel_stats(eeg_btc)  # (B, C, 4)
        logits = self.mlp(stats).squeeze(-1)  # (B, C)
        centered = logits - logits.mean(dim=-1, keepdim=True)
        gate = 1.0 + self.gamma_ch * self.max_delta * torch.tanh(centered)
        self._last_gate = gate.detach()
        return eeg_btc * gate.unsqueeze(1)


class TemporalAttentionGate(nn.Module):
    """Per-time-step salience gate over (B, T, D_common) EEG embeddings."""

    def __init__(
        self,
        d_common: int = 16,
        hidden_dim: int = 16,
        max_delta: float = 0.5,
    ) -> None:
        super().__init__()
        self.d_common = int(d_common)
        self.max_delta = float(max_delta)
        self.net = nn.Sequential(
            nn.Conv1d(self.d_common, int(hidden_dim), kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(int(hidden_dim), 1, kernel_size=1),
        )
        self.gamma_t = nn.Parameter(torch.zeros(1))
        self._last_gate_std: float = 0.0

    def forward(self, z_btd: torch.Tensor) -> torch.Tensor:
        """Return multiplicatively gated embedding (B, T, D_common)."""
        logits = self.net(z_btd.transpose(1, 2)).transpose(1, 2)  # (B, T, 1)
        centered = logits - logits.mean(dim=1, keepdim=True)
        gate = 1.0 + self.gamma_t * self.max_delta * torch.tanh(centered)
        self._last_gate_std = float(gate.detach().std().item())
        return z_btd * gate
