"""Official MAESTRO attended-talker decoder (EEG-only parity port).

Reference source of truth:
    ASPIRE-OSU/MAESTRO `scripts/model_classification.py`
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.preprocessing.audio_preprocessing import N_SPEAKERS
from src.preprocessing.eeg_preprocessing import N_EEG_CH


class _GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def grad_reverse(x: torch.Tensor, lam: float = 1.0) -> torch.Tensor:
    return _GradientReversal.apply(x, lam)


class DilatedEncoder(nn.Module):
    """Dilated temporal convolution stack (`model_classification.DilatedEncoder`)."""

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
    ):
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
            self.norms.append(nn.GroupNorm(min(4, dilation_filters), dilation_filters))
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
            x = norm(x)
            if i < self.n_layers - 1:
                x = self.drop(F.relu(x))
        return x.transpose(1, 2)


class CouplingHead(nn.Module):
    """Time-centred Pearson correlation head (`model_classification.CouplingHead`)."""

    def __init__(self, d_common: int, init_tau: float = 0.07):
        super().__init__()
        self.w = nn.Linear(d_common, 1, bias=False)
        self.log_tau = nn.Parameter(torch.tensor(math.log(1.0 / init_tau)))

    @staticmethod
    def corr(b: torch.Tensor, a: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        b = b - b.mean(1, keepdim=True)
        a = a - a.mean(1, keepdim=True)
        b = b / (b.norm(dim=1, keepdim=True) + eps)
        a = a / (a.norm(dim=1, keepdim=True) + eps)
        return (b * a).sum(1)

    def score_from_corr(self, c: torch.Tensor) -> torch.Tensor:
        return self.w(c).squeeze(-1) * self.log_tau.exp()

    def forward(self, brain_enc: torch.Tensor, audio_encs: list[torch.Tensor]) -> torch.Tensor:
        s = torch.stack([self.score_from_corr(self.corr(brain_enc, a)) for a in audio_encs], dim=1)
        return s - s.mean(1, keepdim=True)


class SpatialHead(nn.Module):
    """Attended-loudspeaker orientation head (`model_classification.SpatialHead`)."""

    def __init__(self, d_in: int, n_spk: int = N_SPEAKERS, hidden: int = 32, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * d_in, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_spk),
        )

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([emb.mean(1), emb.std(1)], dim=-1))


class AudioOnlyAdversary(nn.Module):
    """Gradient-reversed audio-only adversary (`model_classification.AudioOnlyAdversary`)."""

    def __init__(self, d_common: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * d_common, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, audio_encs: list[torch.Tensor], lam: float = 1.0) -> torch.Tensor:
        f = torch.stack([torch.cat([a.mean(1), a.std(1)], dim=-1) for a in audio_encs], dim=1)
        return self.net(grad_reverse(f, lam)).squeeze(-1)


class AADModel(nn.Module):
    """Official MAESTRO `AADModel` (EEG-only default for Stage 2 reproduction)."""

    def __init__(
        self,
        mode: str = "eeg",
        D_eeg: int = 16,
        D_common: int = 16,
        spatial_filters: int = 8,
        layers: int = 5,
        direction: str = "centred",
        dropout: float = 0.1,
        adversary: bool = True,
        n_classes: int = N_SPEAKERS,
        n_eeg_ch: int = N_EEG_CH,
    ):
        super().__init__()
        if mode != "eeg":
            raise ValueError(f"Stage 2 only supports mode='eeg', got '{mode}'")
        if n_eeg_ch < 1:
            raise ValueError(f"n_eeg_ch must be >= 1, got {n_eeg_ch}")
        self.mode = mode
        self.D_common = D_common
        self.n_classes = n_classes
        self.n_eeg_ch = n_eeg_ch
        self.modalities = ("eeg",)
        self.couple_mod = "eeg"

        self.encoders = nn.ModuleDict({
            "eeg": DilatedEncoder(
                in_channels=n_eeg_ch,
                spatial_filters=spatial_filters,
                dilation_filters=D_eeg,
                layers=layers,
                spatial=True,
                direction=direction,
                dropout=dropout,
            )
        })
        self.projs = nn.ModuleDict({"eeg": nn.Linear(D_eeg, D_common)})
        self.audio_encoder = DilatedEncoder(
            in_channels=1,
            dilation_filters=D_common,
            layers=layers,
            spatial=False,
            direction=direction,
            dropout=dropout,
        )
        self.head = CouplingHead(D_common)
        self.adversary = AudioOnlyAdversary(D_common) if adversary else None
        self.spatial_heads = nn.ModuleDict({"eeg": SpatialHead(D_common, n_spk=n_classes)})

    def encode(self, inputs: dict[str, torch.Tensor | None]) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        x = inputs.get("eeg")
        if x is not None:
            out["eeg"] = self.projs["eeg"](self.encoders["eeg"](x))
        return out

    def encode_audio(self, audio: list[torch.Tensor]) -> list[torch.Tensor]:
        return [self.audio_encoder(a) for a in audio]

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
    ) -> dict:
        embs = self.encode({"eeg": eeg})
        out = {
            "embs": embs,
            "logits": None,
            "couple_logits": None,
            "spk_logits": {},
            "audio_encs": None,
            "brain_enc": None,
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
            slot = torch.gather(out["spk_logits"]["eeg"], 1, spk_of_slot)
            logits = slot if logits is None else logits + slot
        out["logits"] = logits
        return out
