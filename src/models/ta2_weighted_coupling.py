"""TA2: EEG-conditioned weighted temporal coupling head on top of Ref-B / E0."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.e7_e8_residual_model import extract_e0_state_dict
from src.models.maestro_classification import AADModel, CouplingHead


class WeightedCouplingHead(nn.Module):
    """EEG-conditioned softmax temporal attention + weighted Pearson correlation.

    At initialization, the attention output layer is zero-initialized so
    alpha_t = 1/T (uniform), reproducing CouplingHead within 1e-6.
    """

    def __init__(
        self,
        d_common: int = 16,
        hidden_dim: int = 16,
        init_tau: float = 0.07,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.d_common = int(d_common)
        self.eps = float(eps)
        self.w = nn.Linear(self.d_common, 1, bias=False)
        self.log_tau = nn.Parameter(torch.tensor(math.log(1.0 / init_tau)))

        self.attn_conv1 = nn.Conv1d(self.d_common, int(hidden_dim), kernel_size=5, padding=2)
        self.attn_act = nn.GELU()
        self.attn_out = nn.Conv1d(int(hidden_dim), 1, kernel_size=1)
        # Critical initialization: uniform alpha_t = 1/T at step 0.
        nn.init.zeros_(self.attn_out.weight)
        nn.init.zeros_(self.attn_out.bias)

        self._last_alpha_entropy: float = 0.0
        self._last_alpha_max: float = 0.0

    def init_from_coupling_head(self, base_head: CouplingHead) -> None:
        with torch.no_grad():
            self.w.weight.copy_(base_head.w.weight)
            self.log_tau.copy_(base_head.log_tau)

    def compute_alpha(self, brain_enc: torch.Tensor) -> torch.Tensor:
        """Compute EEG-only temporal attention weights alpha of shape (B, T, 1)."""
        h = self.attn_act(self.attn_conv1(brain_enc.transpose(1, 2)))
        logits = self.attn_out(h).transpose(1, 2)  # (B, T, 1)
        alpha = F.softmax(logits, dim=1)
        with torch.no_grad():
            p = alpha.squeeze(-1).clamp_min(1e-12)
            self._last_alpha_entropy = float((-(p * p.log()).sum(dim=1)).mean().item())
            self._last_alpha_max = float(p.max(dim=1).values.mean().item())
        return alpha

    @staticmethod
    def corr(b: torch.Tensor, a: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """Unweighted fallback Pearson correlation for maestro_losses.null_hinges."""
        b_c = b - b.mean(1, keepdim=True)
        a_c = a - a.mean(1, keepdim=True)
        b_n = b_c / (b_c.norm(dim=1, keepdim=True) + eps)
        a_n = a_c / (a_c.norm(dim=1, keepdim=True) + eps)
        return (b_n * a_n).sum(1)

    def weighted_corr(
        self, b: torch.Tensor, a: torch.Tensor, alpha: torch.Tensor
    ) -> torch.Tensor:
        """Weighted Pearson correlation over time using EEG-conditioned alpha (B, T, 1).

        Parameterized via delta_alpha = alpha - 1/T around the unweighted mean/norm so
        uniform alpha = 1/T avoids float32 catastrophic cancellation on low-variance channels.
        """
        n_t = float(b.shape[1])
        delta_alpha = alpha - (1.0 / n_t)
        mu_b = b.mean(dim=1, keepdim=True) + (delta_alpha * b).sum(dim=1, keepdim=True)
        mu_a = a.mean(dim=1, keepdim=True) + (delta_alpha * a).sum(dim=1, keepdim=True)
        b_c = b - mu_b
        a_c = a - mu_a
        alpha_s = 1.0 + delta_alpha * n_t
        norm_b = torch.sqrt((alpha_s * b_c.pow(2)).sum(dim=1)) + 1e-6
        norm_a = torch.sqrt((alpha_s * a_c.pow(2)).sum(dim=1)) + 1e-6
        return (alpha_s * (b_c / norm_b.unsqueeze(1)) * (a_c / norm_a.unsqueeze(1))).sum(dim=1)

    def score_from_corr(self, c: torch.Tensor) -> torch.Tensor:
        return self.w(c).squeeze(-1) * self.log_tau.exp()

    def forward(
        self, brain_enc: torch.Tensor, audio_encs: list[torch.Tensor]
    ) -> torch.Tensor:
        alpha = self.compute_alpha(brain_enc)
        s = torch.stack(
            [self.score_from_corr(self.weighted_corr(brain_enc, a, alpha)) for a in audio_encs],
            dim=1,
        )
        return s - s.mean(1, keepdim=True)


class TA2WeightedCouplingAADModel(nn.Module):
    """Wraps pretrained Ref-B / E0 AADModel with TA2 WeightedCouplingHead."""

    def __init__(
        self,
        n_eeg_ch: int = 6,
        D_eeg: int = 16,
        D_common: int = 16,
        spatial_filters: int = 8,
        layers: int = 5,
        direction: str = "centred",
        dropout: float = 0.1,
        adversary: bool = True,
        n_classes: int = 4,
        attn_hidden: int = 16,
    ) -> None:
        super().__init__()
        self.mode = "eeg"
        self.modalities = ("eeg",)
        self.couple_mod = "eeg"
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
        self.spatial_heads = self.e0_model.spatial_heads
        self.adversary = self.e0_model.adversary
        self.head = WeightedCouplingHead(d_common=D_common, hidden_dim=int(attn_hidden))

    def load_base_checkpoint(self, ckpt_path: str | Path, map_location: Any = None) -> None:
        state = extract_e0_state_dict(torch.load(ckpt_path, map_location=map_location))
        self.e0_model.load_state_dict(state, strict=True)
        self.head.init_from_coupling_head(self.e0_model.head)

    def _attn_params(self) -> list[nn.Parameter]:
        return [
            *self.head.attn_conv1.parameters(),
            *self.head.attn_out.parameters(),
        ]

    def set_training_mode(self, mode: str) -> None:
        if mode not in ("frozen_backbone", "finetune"):
            raise ValueError(f"Unknown training mode: {mode}")
        self.training_mode = mode
        if mode == "frozen_backbone":
            for p in self.parameters():
                p.requires_grad_(False)
            self.e0_model.eval()
            for p in self._attn_params():
                p.requires_grad_(True)
            self.head.train()
        else:
            for p in self.parameters():
                p.requires_grad_(True)
            self.train()

    def train(self, mode: bool = True) -> "TA2WeightedCouplingAADModel":
        super().train(mode)
        if mode and self.training_mode == "frozen_backbone":
            self.e0_model.eval()
        return self

    def get_optimizer_param_groups(
        self,
        backbone_lr: float = 5e-5,
        attn_lr: float = 1e-3,
        weight_decay: float = 1e-4,
    ) -> list[dict[str, Any]]:
        attn_p = self._attn_params()
        if self.training_mode == "frozen_backbone":
            return [{"params": attn_p, "lr": attn_lr, "weight_decay": weight_decay}]
        attn_ids = {id(p) for p in attn_p}
        other_p = [p for p in self.parameters() if p.requires_grad and id(p) not in attn_ids]
        return [
            {"params": other_p, "lr": backbone_lr, "weight_decay": weight_decay},
            {"params": attn_p, "lr": attn_lr, "weight_decay": weight_decay},
        ]

    def encode(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return self.e0_model.encode(inputs)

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
def verify_ta2_initial_equivalence(
    ta2_model: TA2WeightedCouplingAADModel,
    base_model: AADModel,
    eeg_input: torch.Tensor,
    audio_list: list[torch.Tensor],
    spk_of_slot: torch.Tensor | None = None,
    atol: float = 1e-6,
) -> dict[str, float]:
    """Assert zero-initialized TA2 model matches base_model within atol."""
    t_train = ta2_model.training
    b_train = base_model.training
    ta2_model.eval()
    base_model.eval()
    try:
        out_base = base_model(eeg=eeg_input, audio=audio_list, spk_of_slot=spk_of_slot)
        out_ta2 = ta2_model(eeg=eeg_input, audio=audio_list, spk_of_slot=spk_of_slot)
        brain_diff = float((out_ta2["brain_enc"] - out_base["brain_enc"]).abs().max().item())

        alpha = ta2_model.head.compute_alpha(out_ta2["brain_enc"])
        corr_diffs = [
            float(
                (
                    ta2_model.head.weighted_corr(out_ta2["brain_enc"], a_enc, alpha)
                    - base_model.head.corr(out_base["brain_enc"], a_enc)
                )
                .abs()
                .max()
                .item()
            )
            for a_enc in out_base["audio_encs"]
        ]
        corr_diff = max(corr_diffs)
        couple_diff = float((out_ta2["couple_logits"] - out_base["couple_logits"]).abs().max().item())
        tau_inv = float(ta2_model.head.log_tau.exp().item())
        couple_atol = max(atol, atol * tau_inv)
        if brain_diff > atol or corr_diff > atol or couple_diff > couple_atol:
            raise AssertionError(
                f"TA2 initial equivalence failed: brain_diff={brain_diff:.3e}, "
                f"corr_diff={corr_diff:.3e} (atol={atol:.3e}), "
                f"couple_diff={couple_diff:.3e} (couple_atol={couple_atol:.3e})"
            )
        return {
            "brain_max_diff": brain_diff,
            "corr_max_diff": corr_diff,
            "couple_max_diff": couple_diff,
        }
    finally:
        ta2_model.train(t_train)
        base_model.train(b_train)
