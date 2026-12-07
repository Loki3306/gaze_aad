"""Multi-branch EEG-only fusion model for 6-channel near-ear MAESTRO AAD.

Implements ablations E1-E7 without modifying the frozen baseline (`AADModel` in
`src/models/maestro_classification.py`). Preserves exact compatibility with
`Evaluator` and `total_loss` while supporting multi-scale temporal, spectral
filterbank, bilateral spatial, adaptive gated fusion, within-trial contrastive,
and branch-diversity objectives.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.maestro_classification import (
    AudioOnlyAdversary,
    CouplingHead,
    DilatedEncoder,
    SpatialHead,
)
from src.models.maestro_losses import total_loss
from src.preprocessing.audio_preprocessing import N_SPEAKERS

DEFAULT_BANDS_HZ: tuple[tuple[float, float], ...] = (
    (1.0, 4.0),   # Delta / low theta
    (4.0, 8.0),   # Theta
    (8.0, 13.0),  # Alpha
    (13.0, 30.0), # Beta
)

EXP_CONFIGS: dict[str, dict[str, Any]] = {
    "E0": {"model_type": "frozen_baseline"},
    "E1": {
        "model_type": "fusion",
        "use_temporal": True,
        "use_spectral": False,
        "use_bilateral": False,
        "fusion_mode": "concat",
        "lambda_att_unatt": 0.0,
        "lambda_div": 0.0,
    },
    "E2": {
        "model_type": "fusion",
        "use_temporal": True,
        "use_spectral": True,
        "use_bilateral": False,
        "fusion_mode": "concat",
        "lambda_att_unatt": 0.0,
        "lambda_div": 0.0,
    },
    "E3": {
        "model_type": "fusion",
        "use_temporal": True,
        "use_spectral": False,
        "use_bilateral": True,
        "fusion_mode": "concat",
        "lambda_att_unatt": 0.0,
        "lambda_div": 0.0,
    },
    "E4": {
        "model_type": "fusion",
        "use_temporal": True,
        "use_spectral": True,
        "use_bilateral": True,
        "fusion_mode": "concat",
        "lambda_att_unatt": 0.0,
        "lambda_div": 0.0,
    },
    "E5": {
        "model_type": "fusion",
        "use_temporal": True,
        "use_spectral": True,
        "use_bilateral": True,
        "fusion_mode": "gated",
        "lambda_att_unatt": 0.0,
        "lambda_div": 0.0,
    },
    "E6": {
        "model_type": "fusion",
        "use_temporal": True,
        "use_spectral": True,
        "use_bilateral": True,
        "fusion_mode": "gated",
        "lambda_att_unatt": 0.25,
        "lambda_div": 0.0,
    },
    "E7": {
        "model_type": "fusion",
        "use_temporal": True,
        "use_spectral": True,
        "use_bilateral": True,
        "fusion_mode": "gated",
        "lambda_att_unatt": 0.25,
        "lambda_div": 0.05,
    },
}


def _sinc_bandpass_kernel(f_low: float, f_high: float, fs: float, length: int) -> np.ndarray:
    """Create a Hamming-windowed sinc bandpass FIR kernel of odd `length`."""
    n = np.arange(length, dtype=np.float64) - (length - 1) / 2.0
    h_high = (2.0 * f_high / fs) * np.sinc(2.0 * f_high * n / fs)
    h_low = (2.0 * f_low / fs) * np.sinc(2.0 * f_low * n / fs)
    kern = (h_high - h_low) * np.hamming(length)
    norm = np.sqrt(np.sum(kern ** 2)) + 1e-8
    return (kern / norm).astype(np.float32)


class MultiScaleTemporalBranch(nn.Module):
    """Branch A: Parallel short, medium, and long receptive-field temporal CNN."""

    def __init__(self, in_channels: int, d_common: int = 16, spatial_filters: int = 8, dropout: float = 0.1):
        super().__init__()
        self.spatial = nn.Conv1d(in_channels, spatial_filters, kernel_size=1)
        gn = min(4, d_common)
        self.short_path = nn.Sequential(
            nn.Conv1d(spatial_filters, d_common, kernel_size=3, dilation=1, padding=1),
            nn.GroupNorm(gn, d_common),
            nn.ReLU(),
            nn.Conv1d(d_common, d_common, kernel_size=3, dilation=2, padding=2),
            nn.GroupNorm(gn, d_common),
            nn.ReLU(),
        )
        self.med_path = nn.Sequential(
            nn.Conv1d(spatial_filters, d_common, kernel_size=5, dilation=1, padding=2),
            nn.GroupNorm(gn, d_common),
            nn.ReLU(),
            nn.Conv1d(d_common, d_common, kernel_size=5, dilation=2, padding=4),
            nn.GroupNorm(gn, d_common),
            nn.ReLU(),
        )
        self.long_path = nn.Sequential(
            nn.Conv1d(spatial_filters, d_common, kernel_size=7, dilation=2, padding=6),
            nn.GroupNorm(gn, d_common),
            nn.ReLU(),
            nn.Conv1d(d_common, d_common, kernel_size=7, dilation=4, padding=12),
            nn.GroupNorm(gn, d_common),
            nn.ReLU(),
        )
        self.proj = nn.Sequential(
            nn.Conv1d(3 * d_common, d_common, kernel_size=1),
            nn.GroupNorm(gn, d_common),
            nn.Dropout(dropout),
        )

    def forward(self, x_ct: torch.Tensor) -> torch.Tensor:
        """x_ct: (B, C, T) -> (B, T, D_common)."""
        s = self.spatial(x_ct)
        h = torch.cat([self.short_path(s), self.med_path(s), self.long_path(s)], dim=1)
        return self.proj(h).transpose(1, 2)


class SpectralFilterbankBranch(nn.Module):
    """Branch B: Depthwise band-initialized filterbank + band-spatial mixing."""

    def __init__(
        self,
        in_channels: int,
        d_common: int = 16,
        fs: float = 64.0,
        bands_hz: tuple[tuple[float, float], ...] = DEFAULT_BANDS_HZ,
        kernel_size: int = 33,
        dropout: float = 0.1,
    ):
        super().__init__()
        n_bands = len(bands_hz)
        self.filterbank = nn.Conv1d(
            in_channels,
            in_channels * n_bands,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=in_channels,
            bias=False,
        )
        with torch.no_grad():
            for ch in range(in_channels):
                for b_idx, (fl, fh) in enumerate(bands_hz):
                    k = _sinc_bandpass_kernel(fl, fh, fs, kernel_size)
                    self.filterbank.weight[ch * n_bands + b_idx, 0].copy_(torch.from_numpy(k))

        gn = min(4, d_common)
        self.mix = nn.Sequential(
            nn.Conv1d(in_channels * n_bands, d_common, kernel_size=1),
            nn.GroupNorm(gn, d_common),
            nn.ReLU(),
            nn.Conv1d(d_common, d_common, kernel_size=3, padding=1),
            nn.GroupNorm(gn, d_common),
            nn.Dropout(dropout),
        )

    def forward(self, x_ct: torch.Tensor) -> torch.Tensor:
        """x_ct: (B, C, T) -> (B, T, D_common)."""
        fb = self.filterbank(x_ct)
        return self.mix(fb).transpose(1, 2)


class BilateralSpatialBranch(nn.Module):
    """Branch C: Explicit left-ear, right-ear, and homologous L-R / L+R interactions."""

    def __init__(self, in_channels: int = 6, d_common: int = 16, dropout: float = 0.1):
        super().__init__()
        if in_channels % 2 != 0:
            raise ValueError(f"BilateralSpatialBranch requires even channel count [L..., R...], got {in_channels}")
        self.half = in_channels // 2
        self.left_conv = nn.Conv1d(self.half, 8, kernel_size=1)
        self.right_conv = nn.Conv1d(self.half, 8, kernel_size=1)
        in_mix = 8 + 8 + self.half + self.half
        gn = min(4, d_common)
        self.mix = nn.Sequential(
            nn.Conv1d(in_mix, d_common, kernel_size=3, padding=1),
            nn.GroupNorm(gn, d_common),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x_ct: torch.Tensor) -> torch.Tensor:
        """x_ct: (B, 2*H, T) -> (B, T, D_common)."""
        left = x_ct[:, : self.half]
        right = x_ct[:, self.half :]
        feats = torch.cat(
            [self.left_conv(left), self.right_conv(right), left - right, left + right],
            dim=1,
        )
        return self.mix(feats).transpose(1, 2)


class AdaptiveGatedFusion(nn.Module):
    """Per-window softmax-weighted fusion across branch embeddings."""

    def __init__(self, n_branches: int, d_common: int = 16):
        super().__init__()
        self.n_branches = n_branches
        self.gate = nn.Sequential(
            nn.Linear(n_branches * 2 * d_common, d_common),
            nn.ReLU(),
            nn.Linear(d_common, n_branches),
        )

    def forward(self, branch_embs: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        summaries = torch.cat([torch.cat([z.mean(1), z.std(1)], dim=-1) for z in branch_embs], dim=-1)
        alphas = F.softmax(self.gate(summaries), dim=-1)  # (B, n_branches)
        stacked = torch.stack(branch_embs, dim=1)         # (B, n_branches, T, D)
        fused = (stacked * alphas.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)
        return fused, alphas


class NearEarFusionAADModel(nn.Module):
    """Multi-branch EEG-only fusion model compatible with `AADModel` and `Evaluator`."""

    def __init__(
        self,
        n_eeg_ch: int = 6,
        D_common: int = 16,
        spatial_filters: int = 8,
        layers: int = 5,
        direction: str = "centred",
        dropout: float = 0.1,
        adversary: bool = True,
        n_classes: int = N_SPEAKERS,
        use_temporal: bool = True,
        use_spectral: bool = True,
        use_bilateral: bool = True,
        fusion_mode: str = "gated",
    ):
        super().__init__()
        if not (use_temporal or use_spectral or use_bilateral):
            raise ValueError("At least one EEG branch must be enabled.")
        if fusion_mode not in ("concat", "gated"):
            raise ValueError(f"Unsupported fusion_mode '{fusion_mode}'. Use 'concat' or 'gated'.")

        self.mode = "eeg"
        self.n_eeg_ch = n_eeg_ch
        self.D_common = D_common
        self.n_classes = n_classes
        self.modalities = ("eeg",)
        self.couple_mod = "eeg"
        self.fusion_mode = fusion_mode

        branches: dict[str, nn.Module] = {}
        if use_temporal:
            branches["temporal"] = MultiScaleTemporalBranch(
                n_eeg_ch, d_common=D_common, spatial_filters=spatial_filters, dropout=dropout
            )
        if use_spectral:
            branches["spectral"] = SpectralFilterbankBranch(
                n_eeg_ch, d_common=D_common, dropout=dropout
            )
        if use_bilateral:
            branches["bilateral"] = BilateralSpatialBranch(
                n_eeg_ch, d_common=D_common, dropout=dropout
            )
        self.branches = nn.ModuleDict(branches)
        n_b = len(self.branches)

        if n_b == 1:
            self.concat_proj = nn.Identity()
            self.gate_fusion = None
        elif fusion_mode == "concat":
            self.concat_proj = nn.Linear(n_b * D_common, D_common)
            self.gate_fusion = None
        else:
            self.concat_proj = None
            self.gate_fusion = AdaptiveGatedFusion(n_b, d_common=D_common)

        self.audio_encoder = DilatedEncoder(
            in_channels=1,
            dilation_filters=D_common,
            layers=layers,
            spatial=False,
            direction=direction,
            dropout=dropout,
        )
        self.head = CouplingHead(D_common)
        self.spatial_heads = nn.ModuleDict({"eeg": SpatialHead(D_common, n_spk=n_classes)})
        self.adversary = AudioOnlyAdversary(D_common) if adversary else None

    def encode_branches(self, eeg: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor | None]:
        """Encode `(B, T, C)` EEG into `(fused (B, T, D), branch_embs, gate_weights)`."""
        x_ct = eeg.transpose(1, 2)
        branch_embs = [branch(x_ct) for branch in self.branches.values()]
        if len(branch_embs) == 1:
            return branch_embs[0], branch_embs, None
        if self.gate_fusion is not None:
            fused, alphas = self.gate_fusion(branch_embs)
            return fused, branch_embs, alphas
        fused = self.concat_proj(torch.cat(branch_embs, dim=-1))
        return fused, branch_embs, None

    def encode(self, inputs: dict) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        x = inputs.get("eeg")
        if x is not None:
            fused, _, _ = self.encode_branches(x)
            out["eeg"] = fused
        return out

    def encode_audio(self, audio_list: list[torch.Tensor]) -> list[torch.Tensor]:
        return [self.audio_encoder(a) for a in audio_list]

    def forward(
        self,
        eeg=None,
        video=None,
        gaze=None,
        imu=None,
        audio=None,
        spk_of_slot=None,
        brain_override=None,
        adv_lam: float = 1.0,
    ) -> dict[str, Any]:
        branch_embs: list[torch.Tensor] = []
        gate_weights: torch.Tensor | None = None
        if eeg is not None:
            fused, branch_embs, gate_weights = self.encode_branches(eeg)
            embs = {"eeg": fused}
        else:
            embs = {}

        out: dict[str, Any] = {
            "embs": embs,
            "logits": None,
            "couple_logits": None,
            "spk_logits": {},
            "audio_encs": None,
            "brain_enc": None,
            "branch_embs": branch_embs,
            "gate_weights": gate_weights,
        }

        brain_enc = embs.get("eeg")
        if brain_override is not None:
            brain_enc = brain_override
        if brain_enc is not None and audio is not None:
            audio_encs = self.encode_audio(audio)
            out["brain_enc"] = brain_enc
            out["audio_encs"] = audio_encs
            out["couple_logits"] = self.head(brain_enc, audio_encs)
            if self.adversary is not None:
                out["adv_logits"] = self.adversary(audio_encs, adv_lam)

        if "eeg" in embs:
            out["spk_logits"]["eeg"] = self.spatial_heads["eeg"](embs["eeg"])

        logits = out["couple_logits"]
        if out["spk_logits"] and spk_of_slot is not None:
            sp = next(iter(out["spk_logits"].values()))
            slot = torch.gather(sp, 1, spk_of_slot)
            logits = slot if logits is None else logits + slot
        out["logits"] = logits
        return out


def branch_diversity_loss(branch_embs: list[torch.Tensor]) -> torch.Tensor:
    """Mean squared cosine similarity across pairs of branch representations."""
    if len(branch_embs) < 2:
        return branch_embs[0].sum() * 0.0 if branch_embs else torch.tensor(0.0)
    flat = [F.normalize(z.reshape(-1, z.shape[-1]), dim=-1) for z in branch_embs]
    penalties = []
    for i in range(len(flat)):
        for j in range(i + 1, len(flat)):
            cos_sim = (flat[i] * flat[j]).sum(dim=-1)
            penalties.append(cos_sim.pow(2).mean())
    return sum(penalties) / len(penalties)


def fusion_total_loss(
    out: dict[str, Any],
    label: torch.Tensor,
    subject: torch.Tensor,
    head: CouplingHead,
    cfg: dict[str, Any] | None = None,
    spk_label: torch.Tensor | None = None,
    lambda_att_unatt: float = 0.0,
    lambda_div: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Official `total_loss` plus optional within-trial att/unatt contrastive & diversity losses."""
    loss, parts = total_loss(out, label, subject, head, cfg=cfg, spk_label=spk_label)

    if lambda_att_unatt > 0 and out.get("couple_logits") is not None:
        v_att = F.cross_entropy(out["couple_logits"], label)
        loss = loss + lambda_att_unatt * v_att
        parts["att_unatt"] = float(v_att.detach())

    branch_embs = out.get("branch_embs") or []
    if lambda_div > 0 and len(branch_embs) >= 2:
        v_div = branch_diversity_loss(branch_embs)
        loss = loss + lambda_div * v_div
        parts["diversity"] = float(v_div.detach())

    return loss, parts
