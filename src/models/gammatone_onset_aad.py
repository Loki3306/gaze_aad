"""Lightweight Multi-Horizon `Gammatone + Causal Onset` EEG-Audio AAD Network (~20k params).

Designed for real-time Fast-Lock (`2s -> 5s -> 10s`) and mobile/iOS deployment with zero
heavy foundation-model overhead (`< 2 ms` per hop):
  - Parallel `gammatone` (8-band ERB) and `onset_flux` (causal half-wave rectified onsets)
    `RefCAAD` experts (`DilatedEncoder` + `SegmentedCouplingHead(n_segments=5)`).
  - Handles arbitrary causal window horizons `T >= 96` (`128=2s`, `320=5s`, `640=10s`).
  - Preserves exact `EEG == 0 -> 0.0` neutrality and drop-in `forward_candidate_coupling`
    compatibility with `RawDynamicAADPipeline`.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from src.models.parallel_multifeature_aad import (
    _CouplingExpertBranch,
    compute_causal_normalized_onsets,
)


class GammatoneOnsetAADNet(nn.Module):
    """Parallel `Gammatone` + `Causal Onset` EEG-Audio decoder for 2s/5s/10s horizons."""

    BRANCH_NAMES: tuple[str, ...] = ("gammatone", "onset_flux")

    def __init__(
        self,
        *,
        n_eeg_ch: int = 6,
        audio_n_bands: int = 8,
        d_common: int = 16,
        n_segments: int = 5,
        dropout: float = 0.1,
        n_classes: int = 4,
        gammatone_weight: float = 0.65,
    ) -> None:
        super().__init__()
        self.gammatone_weight = float(gammatone_weight)
        self.onset_weight = 1.0 - self.gammatone_weight
        self.branches = nn.ModuleDict(
            {
                "gammatone": _CouplingExpertBranch(
                    n_eeg_ch=n_eeg_ch,
                    audio_in_ch=1,
                    audio_n_bands=audio_n_bands,
                    d_common=d_common,
                    n_segments=n_segments,
                    dropout=dropout,
                    n_classes=n_classes,
                ),
                "onset_flux": _CouplingExpertBranch(
                    n_eeg_ch=n_eeg_ch,
                    audio_in_ch=1,
                    audio_n_bands=audio_n_bands,
                    d_common=d_common,
                    n_segments=n_segments,
                    dropout=dropout,
                    n_classes=n_classes,
                ),
            }
        )

    def forward_detailed(
        self,
        eeg_btc: torch.Tensor,
        aud_gam_bkmt: torch.Tensor,
        *,
        spk_of_slot: torch.Tensor | None = None,
        adv_lam: float = 1.0,
        include_train_heads: bool = False,
    ) -> dict[str, Any]:
        aud_ons_bkmt = compute_causal_normalized_onsets(aud_gam_bkmt)
        inputs_map = {"gammatone": aud_gam_bkmt, "onset_flux": aud_ons_bkmt}

        branch_logits: dict[str, torch.Tensor] = {}
        branch_brain: dict[str, torch.Tensor] = {}
        branch_aud: dict[str, torch.Tensor] = {}

        for name in self.BRANCH_NAMES:
            br: _CouplingExpertBranch = self.branches[name]  # type: ignore[assignment]
            b_enc = br.encode_eeg(eeg_btc)
            s_m, a_bktd = br.score_candidates(b_enc, inputs_map[name], return_audio_encs=include_train_heads)
            branch_logits[name] = s_m
            if include_train_heads:
                assert a_bktd is not None
                branch_brain[name] = b_enc
                branch_aud[name] = a_bktd

        couple_logits = (
            self.gammatone_weight * branch_logits["gammatone"]
            + self.onset_weight * branch_logits["onset_flux"]
        )
        out: dict[str, Any] = {
            "couple_logits": couple_logits,
            "branch_logits": branch_logits,
        }
        if include_train_heads and spk_of_slot is not None:
            spk_logits: dict[str, torch.Tensor] = {}
            fused_logits: dict[str, torch.Tensor] = {}
            adv_logits: dict[str, torch.Tensor] = {}
            for name in self.BRANCH_NAMES:
                br = self.branches[name]  # type: ignore[assignment]
                sp_c = br.spatial_head(branch_brain[name])
                sp_slot = torch.gather(sp_c, 1, spk_of_slot)
                spk_logits[name] = sp_c
                fused_logits[name] = branch_logits[name] + sp_slot
                adv_logits[name] = br.adversary(
                    [branch_aud[name][:, k] for k in range(aud_gam_bkmt.shape[1])], lam=adv_lam
                )
            out["branch_brain"] = branch_brain
            out["branch_aud"] = branch_aud
            out["branch_spk_logits"] = spk_logits
            out["branch_fused_logits"] = fused_logits
            out["branch_adv_logits"] = adv_logits
        return out

    def forward(self, eeg_btc: torch.Tensor, aud_gam_bkmt: torch.Tensor) -> torch.Tensor:
        return self.forward_detailed(eeg_btc, aud_gam_bkmt, include_train_heads=False)["couple_logits"]

    def forward_candidate_coupling(self, eeg_btc: torch.Tensor, audio: list[torch.Tensor]) -> torch.Tensor:
        """Drop-in `RefCAADModel.forward_candidate_coupling` compatibility for `RawDynamicAADPipeline`."""
        stacked_bktm = torch.stack(audio, dim=1)  # (B, K, T, M)
        return self.forward(eeg_btc, stacked_bktm.permute(0, 1, 3, 2).contiguous())

    def forward_multihorizon_coupling(
        self,
        eeg_btc: torch.Tensor,
        audio: list[torch.Tensor],
        horizons_64hz: tuple[int, ...] = (128, 320, 640),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One-pass `(s_full [B,K], s_mh [B,K,H])` pooling trailing `2s/5s/10s` without extra TCN passes."""
        aud_gam_bkmt = torch.stack(audio, dim=1).permute(0, 1, 3, 2).contiguous()
        aud_ons_bkmt = compute_causal_normalized_onsets(aud_gam_bkmt)
        inputs_map = {"gammatone": aud_gam_bkmt, "onset_flux": aud_ons_bkmt}

        full_map: dict[str, torch.Tensor] = {}
        mh_map: dict[str, torch.Tensor] = {}
        for name in self.BRANCH_NAMES:
            br: _CouplingExpertBranch = self.branches[name]  # type: ignore[assignment]
            b_enc = br.encode_eeg(eeg_btc)
            sf, smh = br.score_candidates_multihorizon(b_enc, inputs_map[name], horizons_64hz=horizons_64hz)
            full_map[name] = sf
            mh_map[name] = smh

        s_full = self.gammatone_weight * full_map["gammatone"] + self.onset_weight * full_map["onset_flux"]
        s_mh = self.gammatone_weight * mh_map["gammatone"] + self.onset_weight * mh_map["onset_flux"]
        return s_full, s_mh
