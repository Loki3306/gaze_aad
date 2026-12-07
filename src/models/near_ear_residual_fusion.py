"""E6: Backbone-preserving residual fusion on top of pretrained E0 `AADModel`.

Preserves E0's exact 5-layer `DilatedEncoder`, EEG projection, `audio_encoder`,
`CouplingHead`, `SpatialHead`, and `AudioOnlyAdversary`, adding zero-initialized
bilateral spatial and/or 1-8 Hz spectral residual refinements without applying
dropout to the final EEG embedding entering `CouplingHead`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.models.maestro_classification import AADModel
from src.models.near_ear_fusion import _sinc_bandpass_kernel
from src.preprocessing.audio_preprocessing import N_SPEAKERS

EXPECTED_6CH_CHANNELS: tuple[str, ...] = ("FC5", "T7", "CP5", "FC6", "T8", "CP6")
SPECTRAL_1_8HZ_BANDS: tuple[tuple[float, float], ...] = (
    (1.0, 4.0),  # Delta / low-theta
    (4.0, 8.0),  # Theta
)

E6_EXP_CONFIGS: dict[str, dict[str, Any]] = {
    "E6a": {"use_bilateral": True, "use_spectral": False},
    "E6b": {"use_bilateral": False, "use_spectral": True},
    "E6c": {"use_bilateral": True, "use_spectral": True},
}


def validate_bilateral_channel_order(
    ch_names: Sequence[str],
    expected_channels: Sequence[str] = EXPECTED_6CH_CHANNELS,
) -> list[str]:
    """Ensure channels match expected ordered bilateral layout `[L..., R...]`."""
    actual = [str(c) for c in ch_names]
    expected = [str(c) for c in expected_channels]
    if actual != expected:
        raise ValueError(
            f"Channel order mismatch for E6 residual fusion: expected {expected}, got {actual}"
        )
    if len(actual) % 2 != 0:
        raise ValueError(f"Expected even bilateral channel count, got {len(actual)}")
    return actual


class BilateralResidualBranch(nn.Module):
    """Left/right + homologous `(L-R, L+R)` residual branch -> `(B, T, D_common)`."""

    def __init__(self, in_channels: int = 6, d_common: int = 16, dropout: float = 0.1):
        super().__init__()
        if in_channels % 2 != 0:
            raise ValueError(f"BilateralResidualBranch requires even channels, got {in_channels}")
        self.half = in_channels // 2
        self.left_conv = nn.Conv1d(self.half, 8, kernel_size=1)
        self.right_conv = nn.Conv1d(self.half, 8, kernel_size=1)
        in_mix = 8 + 8 + self.half + self.half
        gn = min(4, d_common)
        self.net = nn.Sequential(
            nn.Conv1d(in_mix, d_common, kernel_size=3, padding=1),
            nn.GroupNorm(gn, d_common),
            nn.ReLU(),
            nn.Dropout(dropout),
            # Final linear projection with NO dropout on the output tensor
            nn.Conv1d(d_common, d_common, kernel_size=1),
        )

    def forward(self, x_ct: torch.Tensor) -> torch.Tensor:
        left = x_ct[:, : self.half]
        right = x_ct[:, self.half :]
        feats = torch.cat(
            [self.left_conv(left), self.right_conv(right), left - right, left + right],
            dim=1,
        )
        return self.net(feats).transpose(1, 2)


class Spectral1to8HzResidualBranch(nn.Module):
    """Learnable 1-8 Hz filterbank residual branch -> `(B, T, D_common)`."""

    def __init__(
        self,
        in_channels: int = 6,
        d_common: int = 16,
        fs: float = 64.0,
        bands_hz: tuple[tuple[float, float], ...] = SPECTRAL_1_8HZ_BANDS,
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
                    kern = _sinc_bandpass_kernel(fl, fh, fs, kernel_size)
                    self.filterbank.weight[ch * n_bands + b_idx, 0].copy_(torch.from_numpy(kern))

        gn = min(4, d_common)
        self.net = nn.Sequential(
            nn.Conv1d(in_channels * n_bands, d_common, kernel_size=1),
            nn.GroupNorm(gn, d_common),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(d_common, d_common, kernel_size=3, padding=1),
            nn.GroupNorm(gn, d_common),
            nn.ReLU(),
            # Final linear projection with NO dropout on the output tensor
            nn.Conv1d(d_common, d_common, kernel_size=1),
        )

    def forward(self, x_ct: torch.Tensor) -> torch.Tensor:
        fb = self.filterbank(x_ct)
        return self.net(fb).transpose(1, 2)


class NearEarResidualFusionAADModel(nn.Module):
    """Pretrained E0 `AADModel` + zero-initialized bilateral / 1-8 Hz spectral residuals."""

    def __init__(
        self,
        n_eeg_ch: int = 6,
        channel_names: Sequence[str] = EXPECTED_6CH_CHANNELS,
        use_bilateral: bool = True,
        use_spectral: bool = False,
        D_eeg: int = 16,
        D_common: int = 16,
        spatial_filters: int = 8,
        layers: int = 5,
        direction: str = "centred",
        dropout: float = 0.1,
        adversary: bool = True,
        n_classes: int = N_SPEAKERS,
        backbone_mode: str = "frozen_backbone",
    ):
        super().__init__()
        if not (use_bilateral or use_spectral):
            raise ValueError("At least one residual branch (use_bilateral or use_spectral) must be enabled.")
        validate_bilateral_channel_order(channel_names)

        self.mode = "eeg"
        self.n_eeg_ch = n_eeg_ch
        self.channel_names = list(channel_names)
        self.D_common = D_common
        self.n_classes = n_classes
        self.modalities = ("eeg",)
        self.couple_mod = "eeg"
        self.use_bilateral = use_bilateral
        self.use_spectral = use_spectral

        self.e0_model = AADModel(
            mode="eeg",
            D_eeg=D_eeg,
            D_common=D_common,
            spatial_filters=spatial_filters,
            layers=layers,
            direction=direction,
            dropout=dropout,
            adversary=adversary,
            n_classes=n_classes,
            n_eeg_ch=n_eeg_ch,
        )

        # Direct aliases for `Evaluator`, `total_loss`, and `_fast_val_contribution`
        self.audio_encoder = self.e0_model.audio_encoder
        self.head = self.e0_model.head
        self.spatial_heads = self.e0_model.spatial_heads
        self.adversary = self.e0_model.adversary

        self.bilateral_branch = (
            BilateralResidualBranch(in_channels=n_eeg_ch, d_common=D_common, dropout=dropout)
            if use_bilateral
            else None
        )
        self.spectral_branch = (
            Spectral1to8HzResidualBranch(in_channels=n_eeg_ch, d_common=D_common, dropout=dropout)
            if use_spectral
            else None
        )
        self.gamma_b = nn.Parameter(torch.zeros(())) if use_bilateral else None
        self.gamma_s = nn.Parameter(torch.zeros(())) if use_spectral else None

        self.backbone_mode = backbone_mode
        self.set_training_mode(backbone_mode)

    def load_e0_checkpoint(self, ckpt_path: str | Path, map_location: Any = None) -> None:
        """Load pretrained E0 state dict strictly into `self.e0_model`."""
        state = torch.load(ckpt_path, map_location=map_location)
        self.e0_model.load_state_dict(state, strict=True)

    def set_training_mode(self, backbone_mode: str) -> None:
        """Configure `frozen_backbone` or `finetune` parameter trainability."""
        if backbone_mode not in ("frozen_backbone", "finetune"):
            raise ValueError(f"Unsupported backbone_mode '{backbone_mode}'. Use 'frozen_backbone' or 'finetune'.")
        self.backbone_mode = backbone_mode
        req_grad = backbone_mode == "finetune"
        for p in self.e0_model.parameters():
            p.requires_grad = req_grad

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.backbone_mode == "frozen_backbone":
            # Keep pretrained E0 deterministic (disable E0 dropout) when backbone is frozen
            self.e0_model.eval()
        return self

    def get_optimizer_param_groups(self, lr: float, backbone_lr_scale: float = 0.1) -> list[dict[str, Any]]:
        """Return differential LR param groups for residual vs pretrained E0 parameters."""
        res_params = []
        for mod in (self.bilateral_branch, self.spectral_branch):
            if mod is not None:
                res_params.extend([p for p in mod.parameters() if p.requires_grad])
        for g in (self.gamma_b, self.gamma_s):
            if g is not None and g.requires_grad:
                res_params.append(g)

        groups: list[dict[str, Any]] = []
        if res_params:
            groups.append({"params": res_params, "lr": lr})
        if self.backbone_mode == "finetune":
            e0_params = [p for p in self.e0_model.parameters() if p.requires_grad]
            if e0_params:
                groups.append({"params": e0_params, "lr": lr * backbone_lr_scale})
        return groups

    def encode_with_parts(self, eeg: torch.Tensor) -> dict[str, torch.Tensor | None]:
        """Compute E0 embedding, individual unscaled residuals, and fused EEG embedding."""
        e0_emb = self.e0_model.encode({"eeg": eeg})["eeg"]
        x_ct = eeg.transpose(1, 2)
        fused = e0_emb
        res_b = None
        res_s = None
        if self.bilateral_branch is not None and self.gamma_b is not None:
            res_b = self.bilateral_branch(x_ct)
            fused = fused + self.gamma_b * res_b
        if self.spectral_branch is not None and self.gamma_s is not None:
            res_s = self.spectral_branch(x_ct)
            fused = fused + self.gamma_s * res_s
        return {
            "e0_emb": e0_emb,
            "res_b": res_b,
            "res_s": res_s,
            "fused": fused,
        }

    def encode(self, inputs: dict) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        x = inputs.get("eeg")
        if x is not None:
            out["eeg"] = self.encode_with_parts(x)["fused"]
        return out

    def encode_audio(self, audio_list: list[torch.Tensor]) -> list[torch.Tensor]:
        return self.e0_model.encode_audio(audio_list)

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
        parts = self.encode_with_parts(eeg) if eeg is not None else None
        embs = {"eeg": parts["fused"]} if parts is not None else {}

        out: dict[str, Any] = {
            "embs": embs,
            "logits": None,
            "couple_logits": None,
            "spk_logits": {},
            "audio_encs": None,
            "brain_enc": None,
            "e0_emb": parts["e0_emb"] if parts is not None else None,
            "res_b": parts["res_b"] if parts is not None else None,
            "res_s": parts["res_s"] if parts is not None else None,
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
