"""Ref-B / E0 wrapper with Channel Reliability Gating (G1) and Temporal Attention Gating (G2)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.models.channel_temporal_gating import (
    ChannelReliabilityGate,
    TemporalAttentionGate,
)
from src.models.e7_e8_residual_model import extract_e0_state_dict
from src.models.maestro_classification import AADModel


class GatedAADModel(nn.Module):
    """Wraps pretrained Ref-B / E0 AADModel with zero-initialized G1 and/or G2 gates."""

    def __init__(
        self,
        use_g1: bool = False,
        use_g2: bool = False,
        n_eeg_ch: int = 6,
        D_eeg: int = 16,
        D_common: int = 16,
        spatial_filters: int = 8,
        layers: int = 5,
        direction: str = "centred",
        dropout: float = 0.1,
        adversary: bool = True,
        n_classes: int = 4,
        gate_hidden: int = 16,
        max_delta: float = 0.5,
    ) -> None:
        super().__init__()
        if not use_g1 and not use_g2:
            raise ValueError("At least one of use_g1 or use_g2 must be True")

        self.mode = "eeg"
        self.modalities = ("eeg",)
        self.couple_mod = "eeg"
        self.use_g1 = bool(use_g1)
        self.use_g2 = bool(use_g2)
        self.n_eeg_ch = int(n_eeg_ch)
        self.D_common = int(D_common)
        self.n_classes = int(n_classes)
        self.training_mode = "frozen_backbone"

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
        self.audio_encoder = self.e0_model.audio_encoder
        self.head = self.e0_model.head
        self.spatial_heads = self.e0_model.spatial_heads
        self.adversary = self.e0_model.adversary

        self.channel_gate: ChannelReliabilityGate | None = (
            ChannelReliabilityGate(
                n_channels=self.n_eeg_ch,
                hidden_dim=int(gate_hidden),
                max_delta=float(max_delta),
            )
            if self.use_g1
            else None
        )
        self.temporal_gate: TemporalAttentionGate | None = (
            TemporalAttentionGate(
                d_common=self.D_common,
                hidden_dim=int(gate_hidden),
                max_delta=float(max_delta),
            )
            if self.use_g2
            else None
        )

    def load_base_checkpoint(self, ckpt_path: str | Path, map_location: Any = None) -> None:
        state = extract_e0_state_dict(torch.load(ckpt_path, map_location=map_location))
        self.e0_model.load_state_dict(state, strict=True)

    def _gate_modules(self) -> list[nn.Module]:
        mods: list[nn.Module] = []
        if self.channel_gate is not None:
            mods.append(self.channel_gate)
        if self.temporal_gate is not None:
            mods.append(self.temporal_gate)
        return mods

    def _gate_params(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for m in self._gate_modules():
            params.extend(m.parameters())
        return params

    def set_training_mode(self, mode: str) -> None:
        if mode not in ("frozen_backbone", "finetune"):
            raise ValueError(f"Unknown training mode: {mode}")
        self.training_mode = mode
        if mode == "frozen_backbone":
            for p in self.e0_model.parameters():
                p.requires_grad_(False)
            self.e0_model.eval()
            for p in self._gate_params():
                p.requires_grad_(True)
            for m in self._gate_modules():
                m.train()
        else:
            for p in self.parameters():
                p.requires_grad_(True)
            self.train()

    def train(self, mode: bool = True) -> "GatedAADModel":
        super().train(mode)
        if mode and self.training_mode == "frozen_backbone":
            self.e0_model.eval()
        return self

    def get_optimizer_param_groups(
        self,
        backbone_lr: float = 5e-5,
        gate_lr: float = 1e-3,
        weight_decay: float = 1e-4,
    ) -> list[dict[str, Any]]:
        g_params = self._gate_params()
        if self.training_mode == "frozen_backbone":
            return [{"params": g_params, "lr": gate_lr, "weight_decay": weight_decay}]
        e0_params = [p for p in self.e0_model.parameters() if p.requires_grad]
        return [
            {"params": e0_params, "lr": backbone_lr, "weight_decay": weight_decay},
            {"params": g_params, "lr": gate_lr, "weight_decay": weight_decay},
        ]

    def encode(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if "eeg" not in inputs:
            return self.e0_model.encode(inputs)
        eeg = inputs["eeg"]
        if self.channel_gate is not None:
            eeg = self.channel_gate(eeg)
        z = self.e0_model.encode({"eeg": eeg})["eeg"]
        if self.temporal_gate is not None:
            z = self.temporal_gate(z)
        return {"eeg": z}

    def encode_audio(self, audio_list: list[torch.Tensor]) -> list[torch.Tensor]:
        return [self.audio_encoder(a) for a in audio_list]

    def forward(
        self,
        eeg: torch.Tensor | None = None,
        video=None,
        gaze=None,
        imu=None,
        audio: list[torch.Tensor] | None = None,
        spk_of_slot: torch.Tensor | None = None,
        brain_override: torch.Tensor | None = None,
        adv_lam: float = 1.0,
    ) -> dict[str, Any]:
        if eeg is None:
            raise ValueError("eeg tensor is required")
        embs = self.encode({"eeg": eeg})
        out: dict[str, Any] = {
            "embs": embs,
            "logits": None,
            "couple_logits": None,
            "spk_logits": {},
            "audio_encs": None,
            "brain_enc": None,
        }
        brain_enc = embs.get("eeg") if brain_override is None else brain_override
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


@torch.no_grad()
def verify_gated_initial_equivalence(
    gated_model: GatedAADModel,
    base_model: AADModel,
    eeg_input: torch.Tensor,
    audio_list: list[torch.Tensor],
    spk_of_slot: torch.Tensor | None = None,
    atol: float = 1e-6,
) -> dict[str, float]:
    """Assert zero-initialized G1/G2 model matches base_model within atol."""
    g_train = gated_model.training
    b_train = base_model.training
    gated_model.eval()
    base_model.eval()
    try:
        out_base = base_model(eeg=eeg_input, audio=audio_list, spk_of_slot=spk_of_slot)
        out_gated = gated_model(eeg=eeg_input, audio=audio_list, spk_of_slot=spk_of_slot)
        brain_diff = float((out_gated["brain_enc"] - out_base["brain_enc"]).abs().max().item())
        couple_diff = float((out_gated["couple_logits"] - out_base["couple_logits"]).abs().max().item())
        if brain_diff > atol or couple_diff > atol:
            raise AssertionError(
                f"Initial equivalence failed: brain_diff={brain_diff:.3e}, "
                f"couple_diff={couple_diff:.3e} > atol={atol:.3e}"
            )
        return {"brain_max_diff": brain_diff, "couple_max_diff": couple_diff}
    finally:
        gated_model.train(g_train)
        base_model.train(b_train)
