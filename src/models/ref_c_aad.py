"""Ref-C: Boundary-free centre-cropped EEG-only AAD model.

Structurally excludes outer boundary positions (bw = (receptive_field - 1) // 2)
from both EEG and audio representations before coupling, spatial, and adversary
heads during training, validation, and inference.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.eeg_backbones import (
    EEGConformerEncoder,
    EEGNetTCNEncoder,
    GraphTCNEncoder,
)
from src.models.maestro_classification import (
    N_EEG_CH,
    N_SPEAKERS,
    AudioOnlyAdversary,
    DilatedEncoder,
    SpatialHead,
)
from src.models.multiband_eeg_residual import MultibandEEGResidualBranch
from src.models.wave1_aad import MultiViewEnvelopeAudioEncoder

VALID_EEG_BACKBONES: tuple[str, ...] = (
    "ref_c",
    "msr_tcn",
    "eegnet_tcn",
    "eeg_conformer",
    "graph_tcn",
)


def compute_crop_width(n_t: int, receptive_field: int) -> int:
    """Symmetric boundary crop radius bw=(RF-1)//2 with safe fallback for short test tensors."""
    if n_t <= 0 or int(receptive_field) <= 1:
        return 0
    bw = (int(receptive_field) - 1) // 2
    if 2 * bw >= n_t:
        bw = max(1, n_t // 4)
    if 2 * bw >= n_t:
        bw = 0
    return int(bw)


class StableCouplingHead(nn.Module):
    """Time-centred Pearson coupling head that maps near-constant inputs to exact zero."""

    def __init__(self, d_common: int, init_tau: float = 0.07, norm_tol: float = 1e-4) -> None:
        super().__init__()
        self.w = nn.Linear(d_common, 1, bias=False)
        self.log_tau = nn.Parameter(torch.tensor(math.log(1.0 / init_tau)))
        self.norm_tol = float(norm_tol)

    def corr(self, b: torch.Tensor, a: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            bf = b.float()
            af = a.float()
            bc = bf - bf.mean(dim=-2, keepdim=True)
            ac = af - af.mean(dim=-2, keepdim=True)
            nb = bc.norm(dim=-2, keepdim=True)
            na = ac.norm(dim=-2, keepdim=True)
            valid = (nb > self.norm_tol) & (na > self.norm_tol)
            b_safe = torch.where(nb > self.norm_tol, bc / (nb + eps), torch.zeros_like(bc))
            a_safe = torch.where(na > self.norm_tol, ac / (na + eps), torch.zeros_like(ac))
            c = (b_safe * a_safe).sum(dim=-2)
            return torch.where(valid.squeeze(-2), c, torch.zeros_like(c))

    def score_from_corr(self, c: torch.Tensor) -> torch.Tensor:
        return self.w(c).squeeze(-1) * self.log_tau.exp()

    def single_candidate_score(self, b: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.score_from_corr(self.corr(b, a))

    def forward(self, brain_enc: torch.Tensor, audio_encs: list[torch.Tensor]) -> torch.Tensor:
        s = torch.stack([self.single_candidate_score(brain_enc, a) for a in audio_encs], dim=1)
        return s - s.mean(dim=1, keepdim=True)


class StableMultiLagCouplingHead(StableCouplingHead):
    """Causal multi-lag Pearson coupling head with zero-norm stability guard."""

    def __init__(
        self,
        d_common: int = 16,
        lags: Sequence[int] = (0, 4, 8, 12, 16),
        init_tau: float = 0.07,
        norm_tol: float = 1e-4,
    ) -> None:
        super().__init__(d_common=d_common, init_tau=init_tau, norm_tol=norm_tol)
        self.d_common = int(d_common)
        self.lags = tuple(int(l) for l in lags)
        if 0 not in self.lags:
            raise ValueError("StableMultiLagCouplingHead requires lag=0.")
        self.lag_w = nn.Linear(self.d_common * len(self.lags), 1, bias=False)
        nn.init.zeros_(self.lag_w.weight)
        idx0 = self.lags.index(0)
        with torch.no_grad():
            self.lag_w.weight[:, idx0 * self.d_common : (idx0 + 1) * self.d_common].copy_(self.w.weight)

    def init_from_coupling_head(self, base_head: StableCouplingHead) -> None:
        with torch.no_grad():
            self.w.weight.copy_(base_head.w.weight)
            self.log_tau.copy_(base_head.log_tau)
            nn.init.zeros_(self.lag_w.weight)
            idx0 = self.lags.index(0)
            self.lag_w.weight[:, idx0 * self.d_common : (idx0 + 1) * self.d_common].copy_(base_head.w.weight)

    def _multilag_corr(self, b: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        n_t = int(b.shape[1])
        corrs = []
        for lag in self.lags:
            if lag == 0:
                corrs.append(self.corr(b, a))
            elif 0 < lag < n_t:
                corrs.append(self.corr(b[:, lag:, :], a[:, : n_t - lag, :]))
            else:
                corrs.append(torch.zeros(b.shape[0], self.d_common, device=b.device, dtype=b.dtype))
        return torch.cat(corrs, dim=-1)

    def single_candidate_score(self, b: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.lag_w(self._multilag_corr(b, a)).squeeze(-1) * self.log_tau.exp()

    def forward(self, brain_enc: torch.Tensor, audio_encs: list[torch.Tensor]) -> torch.Tensor:
        s = torch.stack([self.single_candidate_score(brain_enc, a) for a in audio_encs], dim=1)
        return s - s.mean(dim=1, keepdim=True)


class SegmentedCouplingHead(StableCouplingHead):
    """Segmented temporal Pearson coupling head splitting cropped sequence into S segments."""

    def __init__(
        self,
        d_common: int = 16,
        n_segments: int = 3,
        init_tau: float = 0.07,
        norm_tol: float = 1e-4,
    ) -> None:
        super().__init__(d_common=d_common, init_tau=init_tau, norm_tol=norm_tol)
        if int(n_segments) < 2:
            raise ValueError(f"SegmentedCouplingHead requires n_segments >= 2, got {n_segments}")
        self.d_common = int(d_common)
        self.n_segments = int(n_segments)
        self.seg_w = nn.Linear(self.d_common * self.n_segments, 1, bias=False)
        with torch.no_grad():
            self.seg_w.weight.copy_(self.w.weight.repeat(1, self.n_segments) / float(self.n_segments))

    def _segmented_corr(self, b: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        b_segs = torch.tensor_split(b, self.n_segments, dim=1)
        a_segs = torch.tensor_split(a, self.n_segments, dim=1)
        corrs = [self.corr(bs, asg) for bs, asg in zip(b_segs, a_segs)]
        return torch.cat(corrs, dim=-1)

    def single_candidate_score(self, b: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.seg_w(self._segmented_corr(b, a)).squeeze(-1) * self.log_tau.exp()

    def forward(self, brain_enc: torch.Tensor, audio_encs: list[torch.Tensor]) -> torch.Tensor:
        s = torch.stack(
            [self.single_candidate_score(brain_enc, a) for a in audio_encs],
            dim=1,
        )
        return s - s.mean(dim=1, keepdim=True)


class CroppedAudioEncoder(nn.Module):
    """Wraps an audio encoder and applies symmetric centre crop [:, bw:-bw, :]."""

    def __init__(self, encoder: nn.Module, receptive_field: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.receptive_field = int(receptive_field)

    def forward_uncropped(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        bw = compute_crop_width(int(z.shape[1]), self.receptive_field)
        if bw > 0:
            return z[:, bw:-bw, :].contiguous()
        return z


class StepNormDilatedEncoder(nn.Module):
    """DilatedEncoder variant replacing temporal GroupNorm with per-time-step LayerNorm."""

    def __init__(
        self,
        in_channels: int,
        spatial_filters: int = 8,
        dilation_filters: int = 16,
        layers: int = 5,
        kernel_size: int = 3,
        spatial: bool = False,
        direction: str = "centred",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        assert direction in ("centred", "past", "future")
        self.spatial = spatial
        self.direction = direction
        self.n_layers = layers

        if spatial:
            self.spatial_conv = nn.Conv1d(in_channels, spatial_filters, kernel_size=1)
            first_in = spatial_filters
        else:
            first_in = in_channels

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.trims: list[int] = []
        ch_in = first_in
        for i in range(layers):
            dilation = 2 ** i
            full = dilation * (kernel_size - 1)
            pad = full if direction in ("past", "future") else full // 2
            self.convs.append(
                nn.Conv1d(ch_in, dilation_filters, kernel_size, dilation=dilation, padding=pad)
            )
            self.norms.append(nn.LayerNorm(dilation_filters))
            self.trims.append(pad if direction in ("past", "future") else 0)
            ch_in = dilation_filters

        self.drop = nn.Dropout(dropout)
        self.out_channels = dilation_filters
        self.receptive_field = 1 + sum(2 ** i * (kernel_size - 1) for i in range(layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, C) -> (B, T, D)"""
        x = x.transpose(1, 2)
        if self.spatial:
            x = self.spatial_conv(x)
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            x = conv(x)
            if self.trims[i] > 0:
                x = x[:, :, :-self.trims[i]] if self.direction == "past" else x[:, :, self.trims[i]:]
            x = norm(x.transpose(1, 2)).transpose(1, 2)
            if i < self.n_layers - 1:
                x = self.drop(F.relu(x))
        return x.transpose(1, 2)


class MSRTcnBlock(nn.Module):
    """Multi-scale residual temporal block with parallel k={3,7,15} branches and 1x1 fusion."""

    def __init__(
        self,
        channels: int,
        branch_width: int = 12,
        kernels: Sequence[int] = (3, 7, 15),
        dilation: int = 1,
        norm_mode: str = "group",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if norm_mode not in ("group", "step_layer"):
            raise ValueError(f"norm_mode must be 'group' or 'step_layer', got '{norm_mode}'")
        self.norm_mode = norm_mode
        self.branches = nn.ModuleList()
        max_eff_k = 1
        for k in kernels:
            k_int = int(k)
            if k_int % 2 == 0:
                raise ValueError(f"MSRTcnBlock requires odd kernel sizes, got {k_int}")
            pad = (int(dilation) * (k_int - 1)) // 2
            self.branches.append(
                nn.Conv1d(channels, branch_width, kernel_size=k_int, dilation=int(dilation), padding=pad)
            )
            eff_k = 1 + int(dilation) * (k_int - 1)
            if eff_k > max_eff_k:
                max_eff_k = eff_k
        self.fuse = nn.Conv1d(branch_width * len(kernels), channels, kernel_size=1)
        self.norm = nn.GroupNorm(1, channels) if norm_mode == "group" else nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)
        self.receptive_field_delta = max_eff_k - 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, T) -> (B, C, T)"""
        h = torch.cat([F.relu(b(x)) for b in self.branches], dim=1)
        h = self.fuse(h)
        if self.norm_mode == "group":
            h = self.norm(h)
        else:
            h = self.norm(h.transpose(1, 2)).transpose(1, 2)
        h = self.drop(F.relu(h))
        return x + h


class MSRTcnEEGEncoder(nn.Module):
    """Multi-Scale Residual EEG Encoder (MSR-E) preserving boundary-free cropping."""

    def __init__(
        self,
        in_channels: int,
        spatial_filters: int = 16,
        branch_width: int = 12,
        kernels: Sequence[int] = (3, 7, 15),
        dilations: Sequence[int] = (1, 3),
        norm_mode: str = "group",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.spatial_conv = nn.Conv1d(in_channels, spatial_filters, kernel_size=1)
        self.spatial_norm = (
            nn.GroupNorm(1, spatial_filters) if norm_mode == "group" else nn.LayerNorm(spatial_filters)
        )
        self.norm_mode = norm_mode
        self.blocks = nn.ModuleList(
            [
                MSRTcnBlock(
                    channels=spatial_filters,
                    branch_width=branch_width,
                    kernels=kernels,
                    dilation=int(d),
                    norm_mode=norm_mode,
                    dropout=dropout,
                )
                for d in dilations
            ]
        )
        self.out_channels = int(spatial_filters)
        self.receptive_field = 1 + sum(b.receptive_field_delta for b in self.blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, C) -> (B, T, D)"""
        h = self.spatial_conv(x.transpose(1, 2))
        if self.norm_mode == "group":
            h = self.spatial_norm(h)
        else:
            h = self.spatial_norm(h.transpose(1, 2)).transpose(1, 2)
        h = F.relu(h)
        for blk in self.blocks:
            h = blk(h)
        return h.transpose(1, 2)


class RefCAADModel(nn.Module):
    """Boundary-free centre-cropped EEG-only AAD model (Ref-C).

    Compatible with `Evaluator`, `total_loss`, and `_fast_val_contribution` because
    `encode()` and `audio_encoder()` both output symmetrically centre-cropped
    `[:, bw:-bw, :]` representations (`578` samples when `T=640, RF=63`).
    """

    def __init__(
        self,
        n_eeg_ch: int = N_EEG_CH,
        D_eeg: int = 16,
        D_common: int = 16,
        spatial_filters: int = 8,
        layers: int = 5,
        direction: str = "centred",
        dropout: float = 0.1,
        adversary: bool = True,
        n_classes: int = N_SPEAKERS,
        norm_mode: str = "group",
        eeg_backbone: str = "ref_c",
        use_multilag: bool = False,
        lags: Sequence[int] = (0, 4, 8, 12, 16),
        use_onset_audio: bool = False,
        use_e7: bool = False,
        use_bilateral: bool = False,
        n_segments: int = 1,
        n_bands: int = 4,
        band_width: int = 6,
        conformer_heads: int = 4,
        conformer_dim: int = 24,
        audio_n_bands: int = 1,
    ) -> None:
        super().__init__()
        if n_eeg_ch < 1:
            raise ValueError(f"n_eeg_ch must be >= 1, got {n_eeg_ch}")
        if use_bilateral and n_eeg_ch % 2 != 0:
            raise ValueError(f"use_bilateral=True requires even n_eeg_ch, got {n_eeg_ch}")
        if int(n_segments) < 1:
            raise ValueError(f"n_segments must be >= 1, got {n_segments}")
        if use_multilag and int(n_segments) > 1:
            raise ValueError("Cannot combine use_multilag=True with n_segments > 1")
        if norm_mode not in ("group", "step_layer"):
            raise ValueError(f"norm_mode must be 'group' or 'step_layer', got '{norm_mode}'")
        if eeg_backbone not in VALID_EEG_BACKBONES:
            raise ValueError(f"eeg_backbone must be one of {VALID_EEG_BACKBONES}, got '{eeg_backbone}'")

        self.mode = "eeg"
        self.D_common = D_common
        self.n_classes = n_classes
        self.n_eeg_ch = n_eeg_ch
        self.norm_mode = norm_mode
        self.eeg_backbone = eeg_backbone
        self.layers = int(layers)
        self.use_multilag = bool(use_multilag)
        self.use_onset_audio = bool(use_onset_audio)
        self.use_e7 = bool(use_e7)
        self.use_bilateral = bool(use_bilateral)
        self.n_segments = int(n_segments)
        self.n_bands = int(n_bands)
        self.audio_n_bands = int(audio_n_bands)
        if self.audio_n_bands < 1:
            raise ValueError(f"audio_n_bands must be >= 1, got {audio_n_bands}")
        self.conformer_heads = int(conformer_heads)
        self.conformer_dim = int(conformer_dim)
        self.modalities = ("eeg",)
        self.couple_mod = "eeg"

        enc_cls = DilatedEncoder if norm_mode == "group" else StepNormDilatedEncoder
        if self.use_onset_audio:
            aud_enc: nn.Module = MultiViewEnvelopeAudioEncoder(
                D_common=D_common,
                layers=layers,
                direction=direction,
                dropout=dropout,
            )
            aud_rf = int(aud_enc.enc_env.receptive_field)
        else:
            aud_enc = enc_cls(
                in_channels=1,
                dilation_filters=D_common,
                layers=layers,
                spatial=False,
                direction=direction,
                dropout=dropout,
            )
            aud_rf = int(aud_enc.receptive_field)

        enc_in_ch = (n_eeg_ch // 2) if self.use_bilateral else n_eeg_ch
        if eeg_backbone == "msr_tcn":
            eeg_enc: nn.Module = MSRTcnEEGEncoder(
                in_channels=enc_in_ch,
                spatial_filters=D_eeg,
                branch_width=12,
                kernels=(3, 7, 15),
                dilations=(1, 3),
                norm_mode=norm_mode,
                dropout=dropout,
            )
        elif eeg_backbone == "eegnet_tcn":
            eeg_enc = EEGNetTCNEncoder(
                in_channels=enc_in_ch,
                out_channels=D_eeg,
                dropout=max(0.1, float(dropout)),
            )
        elif eeg_backbone == "eeg_conformer":
            eeg_enc = EEGConformerEncoder(
                in_channels=enc_in_ch,
                out_channels=D_eeg,
                d_model=self.conformer_dim,
                n_heads=self.conformer_heads,
                crop_receptive_field=aud_rf,
                dropout=float(dropout),
            )
        elif eeg_backbone == "graph_tcn":
            eeg_enc = GraphTCNEncoder(
                in_channels=enc_in_ch,
                out_channels=D_eeg,
                dropout=float(dropout),
            )
        else:
            eeg_enc = enc_cls(
                in_channels=enc_in_ch,
                spatial_filters=spatial_filters,
                dilation_filters=D_eeg,
                layers=layers,
                spatial=True,
                direction=direction,
                dropout=dropout,
            )

        assert int(eeg_enc.receptive_field) <= aud_rf, (
            f"EEG receptive field ({eeg_enc.receptive_field}) must be <= audio receptive field ({aud_rf})"
        )
        self.receptive_field = aud_rf
        self.boundary_width = (self.receptive_field - 1) // 2

        self.encoders = nn.ModuleDict({"eeg": eeg_enc})
        proj_in_dim = (2 * D_eeg) if self.use_bilateral else D_eeg
        self.projs = nn.ModuleDict({"eeg": nn.Linear(proj_in_dim, D_common)})
        self.audio_encoder = CroppedAudioEncoder(aud_enc, self.receptive_field)
        if self.use_multilag:
            self.head: StableCouplingHead = StableMultiLagCouplingHead(D_common, lags=lags)
        elif self.n_segments > 1:
            self.head = SegmentedCouplingHead(D_common, n_segments=self.n_segments)
        else:
            self.head = StableCouplingHead(D_common)
        self.adversary = AudioOnlyAdversary(D_common) if adversary else None
        self.spatial_heads = nn.ModuleDict({"eeg": SpatialHead(D_common, n_spk=n_classes)})
        self.band_logits: nn.Parameter | None = (
            nn.Parameter(torch.zeros(self.audio_n_bands)) if self.audio_n_bands > 1 else None
        )

        self.spectral_branch: MultibandEEGResidualBranch | None = None
        self.gamma_s: nn.Parameter | None = None
        if self.use_e7:
            self.spectral_branch = MultibandEEGResidualBranch(
                in_channels=n_eeg_ch,
                n_bands=self.n_bands,
                d_common=D_common,
                band_width=int(band_width),
                dropout=float(dropout),
            )
            self.gamma_s = nn.Parameter(torch.zeros(1))

    def load_base_checkpoint(self, ckpt_path: str | Path, map_location: Any = None) -> None:
        """Warm-start shared Ref-C backbone/head weights from an existing checkpoint."""
        state = torch.load(ckpt_path, map_location=map_location)
        own = self.state_dict()
        filtered = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
        self.load_state_dict(filtered, strict=False)
        if self.use_multilag and "head.w.weight" in state and "head.log_tau" in state:
            assert isinstance(self.head, StableMultiLagCouplingHead)
            with torch.no_grad():
                self.head.w.weight.copy_(state["head.w.weight"].to(self.head.w.weight.device))
                self.head.log_tau.copy_(state["head.log_tau"].to(self.head.log_tau.device))
                idx0 = self.head.lags.index(0)
                self.head.lag_w.weight.zero_()
                self.head.lag_w.weight[:, idx0 * self.D_common : (idx0 + 1) * self.D_common].copy_(
                    self.head.w.weight
                )

    def _split_eeg_inputs(
        self,
        eeg: torch.Tensor,
        eeg_bands: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        expected_packed = self.n_eeg_ch + self.n_eeg_ch * self.n_bands
        if eeg.shape[-1] == self.n_eeg_ch:
            eeg_raw = eeg
        elif eeg.shape[-1] == expected_packed:
            eeg_raw = eeg[..., : self.n_eeg_ch]
            if eeg_bands is None:
                bsz, n_t, _ = eeg.shape
                eeg_bands = eeg[..., self.n_eeg_ch :].view(bsz, n_t, self.n_eeg_ch, self.n_bands)
        else:
            raise ValueError(
                f"Expected eeg last dim {self.n_eeg_ch} or {expected_packed}, got {eeg.shape[-1]}"
            )
        if self.use_e7 and eeg_bands is None:
            raise ValueError("use_e7=True but multiband EEG tensor was not provided")
        return eeg_raw, eeg_bands

    def parameter_breakdown(self) -> dict[str, int]:
        """Return trainable parameter counts across model subsystems."""
        def _cnt(mod: nn.Module | None) -> int:
            return 0 if mod is None else sum(p.numel() for p in mod.parameters() if p.requires_grad)

        return {
            "n_total_params": _cnt(self),
            "n_eeg_encoder_params": _cnt(self.encoders["eeg"]),
            "n_eeg_proj_params": _cnt(self.projs["eeg"]),
            "n_audio_encoder_params": _cnt(self.audio_encoder),
            "n_coupling_head_params": _cnt(self.head),
            "n_spatial_head_params": _cnt(self.spatial_heads),
            "n_adversary_params": _cnt(self.adversary),
            "n_spectral_branch_params": _cnt(self.spectral_branch) + (1 if self.gamma_s is not None else 0),
            "n_band_weight_params": int(self.band_logits.numel()) if self.band_logits is not None else 0,
        }

    def architecture_metadata(self) -> dict[str, Any]:
        """Return machine-readable backbone, normalization, receptive-field, and topology metadata."""
        enc = self.encoders["eeg"]
        if hasattr(enc, "architecture_metadata"):
            base = dict(enc.architecture_metadata())
        elif self.eeg_backbone == "msr_tcn":
            base = {
                "eeg_norm_type": self.norm_mode,
                "eeg_norm_groups": None if self.norm_mode == "step_layer" else 1,
                "temporal_mixing_type": "multiscale_residual_tcn",
                "attention_config": None,
                "graph_adjacency": None,
                "kernel_sizes": [3, 7, 15],
                "dilations": [1, 3],
            }
        else:
            base = {
                "eeg_norm_type": self.norm_mode,
                "eeg_norm_groups": None if self.norm_mode == "step_layer" else min(4, int(enc.out_channels)),
                "temporal_mixing_type": "dilated_conv_tcn",
                "attention_config": None,
                "graph_adjacency": None,
                "kernel_sizes": [3],
                "dilations": [2 ** i for i in range(self.layers)],
            }
        base.update({
            "eeg_backbone": self.eeg_backbone,
            "audio_norm_type": "group" if self.use_onset_audio else self.norm_mode,
            "eeg_receptive_field": int(enc.receptive_field),
            "common_receptive_field": int(self.receptive_field),
            "pre_cropped_in_encoder": bool(getattr(enc, "outputs_cropped", False)),
            "n_segments": int(self.n_segments),
            "use_bilateral": bool(self.use_bilateral),
            "audio_n_bands": int(self.audio_n_bands),
        })
        return base

    def encode_uncropped(self, inputs: dict[str, torch.Tensor | None]) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        x = inputs.get("eeg")
        if x is not None:
            eeg_raw, eeg_bands = self._split_eeg_inputs(x, inputs.get("eeg_bands"))
            if self.use_bilateral:
                half = self.n_eeg_ch // 2
                h_l = self.encoders["eeg"](eeg_raw[..., :half])
                h_r = self.encoders["eeg"](eeg_raw[..., half:])
                h_bi = torch.cat([h_l - h_r, h_l + h_r], dim=-1)
                z = self.projs["eeg"](h_bi)
            else:
                z = self.projs["eeg"](self.encoders["eeg"](eeg_raw))
            if self.spectral_branch is not None and self.gamma_s is not None:
                assert eeg_bands is not None
                sb = self.spectral_branch(eeg_bands)
                if getattr(self.encoders["eeg"], "outputs_cropped", False):
                    bw = compute_crop_width(int(sb.shape[1]), self.receptive_field)
                    sb = sb[:, bw:-bw, :].contiguous() if bw > 0 else sb
                z = z + self.gamma_s * sb
            out["eeg"] = z
        return out

    def encode(self, inputs: dict[str, torch.Tensor | None]) -> dict[str, torch.Tensor]:
        raw = self.encode_uncropped(inputs)
        if getattr(self.encoders["eeg"], "outputs_cropped", False):
            return raw
        out: dict[str, torch.Tensor] = {}
        for k, v in raw.items():
            bw = compute_crop_width(int(v.shape[1]), self.receptive_field)
            out[k] = v[:, bw:-bw, :].contiguous() if bw > 0 else v
        return out

    def encode_audio(self, audio: list[torch.Tensor]) -> list[torch.Tensor]:
        if self.audio_n_bands <= 1:
            return [self.audio_encoder(a) for a in audio]
        w = F.softmax(self.band_logits, dim=0)
        encs_mb = self._encode_audio_bands(audio)
        return [torch.einsum("m,bmtd->btd", w, e_mb) for e_mb in encs_mb]

    def _encode_audio_bands(self, audio: list[torch.Tensor]) -> list[torch.Tensor]:
        """Encode all K `(B, T, M)` candidates across M bands in a single batched `audio_encoder` call."""
        if not audio:
            return []
        for a in audio:
            if a.ndim != 3 or int(a.shape[-1]) != self.audio_n_bands:
                raise ValueError(
                    f"Expected multi-band audio (B, T, {self.audio_n_bands}), got {tuple(a.shape)}"
                )
        n_cand = len(audio)
        stacked = torch.stack(audio, dim=1)  # (B, K, T, M)
        bsz, _, n_t, n_m = stacked.shape
        flat = stacked.permute(0, 1, 3, 2).reshape(bsz * n_cand * n_m, n_t, 1)
        z = self.audio_encoder(flat)  # (B*K*M, T_crop, D)
        z_view = z.view(bsz, n_cand, n_m, z.shape[1], z.shape[2])
        return [z_view[:, k] for k in range(n_cand)]

    def couple_from_encoded_audio_bands(
        self, brain_enc: torch.Tensor, encs_mb: list[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute band-weighted `couple_logits` from pre-encoded `(B, M, T_crop, D)` candidates (batched)."""
        assert self.band_logits is not None
        band_w = F.softmax(self.band_logits, dim=0)
        a_stack = torch.stack(encs_mb, dim=1)  # (B, K, M, T_crop, D)
        if isinstance(self.head, SegmentedCouplingHead):
            b_segs = torch.tensor_split(brain_enc, self.head.n_segments, dim=1)
            a_segs = torch.tensor_split(a_stack, self.head.n_segments, dim=3)
            corrs = [
                self.head.corr(bs[:, None, None, :, :], asg)
                for bs, asg in zip(b_segs, a_segs)
            ]
            c_all = torch.cat(corrs, dim=-1)  # (B, K, M, S*D)
            band_s = self.head.seg_w(c_all).squeeze(-1) * self.head.log_tau.exp()
        elif isinstance(self.head, StableMultiLagCouplingHead):
            cand_scores = []
            for e_mb in encs_mb:
                bs = torch.stack(
                    [self.head.single_candidate_score(brain_enc, e_mb[:, m]) for m in range(self.audio_n_bands)],
                    dim=1,
                )
                cand_scores.append((bs * band_w.unsqueeze(0)).sum(dim=1))
            s_stack = torch.stack(cand_scores, dim=1)
            return s_stack - s_stack.mean(dim=1, keepdim=True), band_w
        else:
            c_all = self.head.corr(brain_enc[:, None, None, :, :], a_stack)  # (B, K, M, D)
            band_s = self.head.score_from_corr(c_all)  # (B, K, M)

        s_stack = (band_s * band_w.view(1, 1, -1)).sum(dim=2)  # (B, K)
        return s_stack - s_stack.mean(dim=1, keepdim=True), band_w

    def forward(
        self,
        eeg: torch.Tensor | None = None,
        video=None,
        gaze=None,
        imu=None,
        audio: list[torch.Tensor] | None = None,
        spk_of_slot: torch.Tensor | None = None,
        adv_lam: float = 1.0,
        brain_override: torch.Tensor | None = None,
        include_spatial_head: bool = True,
    ) -> dict[str, Any]:
        enc = self.encode({"eeg": eeg})
        brain_enc = brain_override if brain_override is not None else enc["eeg"]
        out: dict[str, Any] = {
            "brain_enc": brain_enc,
            "receptive_field": self.receptive_field,
            "cropped_seq_len": int(brain_enc.shape[1]),
        }
        if include_spatial_head:
            spk_logits = {"eeg": self.spatial_heads["eeg"](brain_enc)}
            out["spk_logits"] = spk_logits
        if audio is None:
            if not include_spatial_head:
                raise ValueError("audio candidates are required when include_spatial_head=False")
            out["logits"] = spk_logits["eeg"]
            return out

        if self.audio_n_bands > 1:
            encs_mb = self._encode_audio_bands(audio)
            t_crop = int(encs_mb[0].shape[2])
            if t_crop != int(brain_enc.shape[1]):
                raise AssertionError(
                    f"Cropped temporal length mismatch: brain={int(brain_enc.shape[1])}, audio={t_crop}"
                )
            couple_logits, band_w = self.couple_from_encoded_audio_bands(brain_enc, encs_mb)
            audio_encs = [torch.einsum("m,bmtd->btd", band_w, e_mb) for e_mb in encs_mb]
            out["band_weights"] = band_w.detach()
        else:
            audio_encs = self.encode_audio(audio)
            for k, a_k in enumerate(audio_encs):
                if int(a_k.shape[1]) != int(brain_enc.shape[1]):
                    raise AssertionError(
                        f"Cropped temporal length mismatch: brain={int(brain_enc.shape[1])}, audio[{k}]={int(a_k.shape[1])}"
                    )
            couple_logits = self.head(brain_enc, audio_encs)
        out["couple_logits"] = couple_logits
        out["audio_encs"] = audio_encs

        if include_spatial_head:
            if spk_of_slot is not None:
                slot_sp = torch.gather(spk_logits["eeg"], 1, spk_of_slot)
            else:
                slot_sp = spk_logits["eeg"]
            out["logits"] = couple_logits + slot_sp
        else:
            out["logits"] = couple_logits

        if self.adversary is not None and self.training:
            out["adv_logits"] = self.adversary(audio_encs, lam=adv_lam)
        return out

    def forward_candidate_coupling(
        self,
        eeg: torch.Tensor,
        audio: list[torch.Tensor],
    ) -> torch.Tensor:
        """Pure location-independent EEG-to-audio compatibility logits `(B, K)` for K candidates."""
        return self.forward(eeg=eeg, audio=audio, include_spatial_head=False)["couple_logits"]
