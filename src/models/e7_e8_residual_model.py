"""Backbone-preserving E7 (multiband EEG) and E8 (6-node GAT) residual AAD model."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn

from src.models.bilateral_graph_residual import (
    EXPECTED_6CH_CHANNELS,
    SixNodeGraphAttentionResidualBranch,
    validate_6ch_topology,
)
from src.models.maestro_classification import AADModel
from src.models.multiband_eeg_residual import MultibandEEGResidualBranch


class E7E8ResidualAADModel(nn.Module):
    """Wraps a pretrained Ref-B / E0 AADModel with zero-initialized E7 and/or E8 residuals."""

    def __init__(
        self,
        use_e7: bool = False,
        use_e8: bool = False,
        n_eeg_ch: int = 6,
        n_bands: int = 4,
        D_eeg: int = 16,
        D_common: int = 16,
        spatial_filters: int = 8,
        layers: int = 5,
        direction: str = "centred",
        dropout: float = 0.1,
        adversary: bool = True,
        n_classes: int = 4,
        band_width: int = 6,
        graph_node_dim: int = 8,
        graph_heads: int = 2,
        ch_names: Sequence[str] | None = EXPECTED_6CH_CHANNELS,
    ) -> None:
        super().__init__()
        if not use_e7 and not use_e8:
            raise ValueError("At least one of use_e7 or use_e8 must be True")
        if use_e8:
            validate_6ch_topology(ch_names)

        self.mode = "eeg"
        self.modalities = ("eeg",)
        self.couple_mod = "eeg"
        self.use_e7 = bool(use_e7)
        self.use_e8 = bool(use_e8)
        self.n_eeg_ch = int(n_eeg_ch)
        self.n_bands = int(n_bands)
        self.D_common = int(D_common)
        self.n_classes = int(n_classes)
        self.training_mode = "finetune"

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
        # Aliases for Evaluator / loss compatibility
        self.audio_encoder = self.e0_model.audio_encoder
        self.head = self.e0_model.head
        self.spatial_heads = self.e0_model.spatial_heads
        self.adversary = self.e0_model.adversary

        self.spectral_branch: MultibandEEGResidualBranch | None = None
        self.gamma_s: nn.Parameter | None = None
        if self.use_e7:
            self.spectral_branch = MultibandEEGResidualBranch(
                in_channels=self.n_eeg_ch,
                n_bands=self.n_bands,
                d_common=self.D_common,
                band_width=int(band_width),
                dropout=float(dropout),
            )
            self.gamma_s = nn.Parameter(torch.zeros(1))

        self.graph_branch: SixNodeGraphAttentionResidualBranch | None = None
        self.gamma_g: nn.Parameter | None = None
        if self.use_e8:
            self.graph_branch = SixNodeGraphAttentionResidualBranch(
                in_channels=self.n_eeg_ch,
                d_common=self.D_common,
                node_dim=int(graph_node_dim),
                n_heads=int(graph_heads),
                dropout=float(dropout),
            )
            self.gamma_g = nn.Parameter(torch.zeros(1))

    def load_base_checkpoint(self, ckpt_path: str | Path, map_location: Any = None) -> None:
        state = torch.load(ckpt_path, map_location=map_location)
        self.e0_model.load_state_dict(extract_e0_state_dict(state), strict=True)

    def _residual_modules(self) -> list[nn.Module]:
        mods: list[nn.Module] = []
        if self.spectral_branch is not None:
            mods.append(self.spectral_branch)
        if self.graph_branch is not None:
            mods.append(self.graph_branch)
        return mods

    def _residual_params(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        if self.spectral_branch is not None:
            params.extend(self.spectral_branch.parameters())
        if self.gamma_s is not None:
            params.append(self.gamma_s)
        if self.graph_branch is not None:
            params.extend(self.graph_branch.parameters())
        if self.gamma_g is not None:
            params.append(self.gamma_g)
        return params

    def set_training_mode(self, mode: str) -> None:
        if mode not in ("frozen_backbone", "finetune"):
            raise ValueError(f"Unknown training mode: {mode}")
        self.training_mode = mode
        if mode == "frozen_backbone":
            for p in self.e0_model.parameters():
                p.requires_grad_(False)
            self.e0_model.eval()
            for p in self._residual_params():
                p.requires_grad_(True)
            for m in self._residual_modules():
                m.train()
        else:
            for p in self.parameters():
                p.requires_grad_(True)
            self.train()

    def train(self, mode: bool = True) -> "E7E8ResidualAADModel":
        super().train(mode)
        if mode and self.training_mode == "frozen_backbone":
            self.e0_model.eval()
        return self

    def get_optimizer_param_groups(
        self,
        backbone_lr: float = 3e-4,
        residual_lr: float = 1e-3,
        weight_decay: float = 1e-4,
    ) -> list[dict[str, Any]]:
        res_params = self._residual_params()
        if self.training_mode == "frozen_backbone":
            return [{"params": res_params, "lr": residual_lr, "weight_decay": weight_decay}]
        e0_params = [p for p in self.e0_model.parameters() if p.requires_grad]
        return [
            {"params": e0_params, "lr": backbone_lr, "weight_decay": weight_decay},
            {"params": res_params, "lr": residual_lr, "weight_decay": weight_decay},
        ]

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
            raise ValueError("E7 enabled but multiband EEG tensor was not provided")
        return eeg_raw, eeg_bands

    def encode(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if "eeg" not in inputs:
            return self.e0_model.encode(inputs)

        eeg_raw, eeg_bands = self._split_eeg_inputs(
            inputs["eeg"], inputs.get("eeg_bands")
        )
        z_e0 = self.e0_model.encode({"eeg": eeg_raw})["eeg"]
        z = z_e0
        if self.spectral_branch is not None and self.gamma_s is not None:
            assert eeg_bands is not None
            z = z + self.gamma_s * self.spectral_branch(eeg_bands)
        if self.graph_branch is not None and self.gamma_g is not None:
            z = z + self.gamma_g * self.graph_branch(eeg_raw)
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
        eeg_bands: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        if eeg is None:
            raise ValueError("eeg tensor is required")
        embs = self.encode({"eeg": eeg, "eeg_bands": eeg_bands})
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


def extract_e0_state_dict(state: dict[str, Any]) -> dict[str, Any]:
    """Normalize plain AADModel, Wave1AADModel (e0_base.*), or residual (e0_model.*) checkpoints."""
    for prefix in ("e0_base.", "e0_model."):
        if any(k.startswith(prefix) for k in state):
            return {
                k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)
            }
    return state


@torch.no_grad()
def verify_initial_equivalence(
    res_model: E7E8ResidualAADModel,
    base_model: AADModel,
    eeg_input: torch.Tensor,
    audio_list: list[torch.Tensor],
    spk_of_slot: torch.Tensor | None = None,
    atol: float = 1e-6,
) -> dict[str, float]:
    """Assert zero-initialized E7/E8 residual model matches base_model within atol."""
    res_was_training = res_model.training
    base_was_training = base_model.training
    res_model.eval()
    base_model.eval()
    try:
        eeg_raw = eeg_input[..., : res_model.n_eeg_ch]
        out_base = base_model(eeg=eeg_raw, audio=audio_list, spk_of_slot=spk_of_slot)
        out_res = res_model(eeg=eeg_input, audio=audio_list, spk_of_slot=spk_of_slot)

        brain_diff = float((out_res["brain_enc"] - out_base["brain_enc"]).abs().max().item())
        couple_diff = float(
            (out_res["couple_logits"] - out_base["couple_logits"]).abs().max().item()
        )
        if brain_diff > atol or couple_diff > atol:
            raise AssertionError(
                f"Initial equivalence failed: brain_diff={brain_diff:.3e}, "
                f"couple_diff={couple_diff:.3e} > atol={atol:.3e}"
            )
        return {"brain_max_diff": brain_diff, "couple_max_diff": couple_diff}
    finally:
        res_model.train(res_was_training)
        base_model.train(base_was_training)
