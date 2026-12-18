"""Parallel Multi-Feature Dynamic-Contribution Cortical AAD Decoder.

Combines three parallel, independently supervised EEG-audio tracking experts:
  1. `gammatone`  : 8-band ERB Gammatone envelopes (H1b parity branch)
  2. `onset_flux` : strictly causal 8-band half-wave rectified acoustic onsets
  3. `wavlm`      : strictly causal chunked `WavLM` mid-layer speech foundation features (64-dim)

Each branch produces its own zero-mean pure coupling logits `s_m (B, K)` with exact
`EEG == 0 -> 0.0` neutrality. A candidate-permutation-invariant `DynamicFeatureGate`
predicts per-window reliability weights `alpha (B, 3)` (`sum = 1`) from branch margins,
spreads, and signal energies, dynamically weighting each feature's contribution:
    `s_dyn = alpha[:, 0:1]*s_gam + alpha[:, 1:2]*s_ons + alpha[:, 2:3]*s_wav`
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.maestro_classification import AudioOnlyAdversary, DilatedEncoder, SpatialHead
from src.models.ref_c_aad import CroppedAudioEncoder, SegmentedCouplingHead, compute_crop_width


def compute_causal_normalized_onsets(aud_bkmt: torch.Tensor) -> torch.Tensor:
    """Compute strictly causal 1-step half-wave onsets from `(B, K, M, T)` and normalize per window."""
    d1 = F.relu(aud_bkmt[:, :, :, 1:] - aud_bkmt[:, :, :, :-1])
    d1 = F.pad(d1, (1, 0))
    # Candidate-symmetric per-window per-band RMS normalization (zero future leakage)
    rms = torch.sqrt(d1.pow(2).mean(dim=(1, 3), keepdim=True) + 1e-6)
    return d1 / rms


class _CouplingExpertBranch(nn.Module):
    """Single parallel EEG-Audio cortical tracking expert (`DilatedEncoder` + `SegmentedCouplingHead`)."""

    def __init__(
        self,
        *,
        n_eeg_ch: int = 6,
        audio_in_ch: int = 1,
        audio_n_bands: int = 8,
        d_common: int = 16,
        spatial_filters: int = 8,
        layers: int = 5,
        n_segments: int = 5,
        dropout: float = 0.1,
        n_classes: int = 4,
    ) -> None:
        super().__init__()
        self.audio_in_ch = int(audio_in_ch)
        self.audio_n_bands = int(audio_n_bands)
        self.d_common = int(d_common)

        self.eeg_enc = DilatedEncoder(
            in_channels=int(n_eeg_ch),
            spatial_filters=int(spatial_filters),
            dilation_filters=self.d_common,
            layers=int(layers),
            spatial=True,
            direction="centred",
            dropout=float(dropout),
        )
        self.eeg_proj = nn.Linear(self.d_common, self.d_common)

        # If audio_in_ch == 1 and audio_n_bands > 1: shared 1-band encoder + band_logits (H1b style)
        # If audio_in_ch > 1 (e.g. WavLM 64-dim): spatial=True projects audio_in_ch -> 16 before TCN
        aud_base = DilatedEncoder(
            in_channels=self.audio_in_ch,
            spatial_filters=self.d_common,
            dilation_filters=self.d_common,
            layers=int(layers),
            spatial=(self.audio_in_ch > 1),
            direction="centred",
            dropout=float(dropout),
        )
        self.receptive_field = int(aud_base.receptive_field)
        self.audio_encoder = CroppedAudioEncoder(aud_base, self.receptive_field)
        self.band_logits: nn.Parameter | None = (
            nn.Parameter(torch.zeros(self.audio_n_bands, dtype=torch.float32))
            if (self.audio_in_ch == 1 and self.audio_n_bands > 1)
            else None
        )

        self.head = SegmentedCouplingHead(self.d_common, n_segments=int(n_segments))
        self.spatial_head = SpatialHead(self.d_common, n_spk=int(n_classes))
        self.adversary = AudioOnlyAdversary(self.d_common)

    def encode_eeg(self, eeg_btc: torch.Tensor) -> torch.Tensor:
        z = self.eeg_proj(self.eeg_enc(eeg_btc))
        bw = compute_crop_width(int(z.shape[1]), self.receptive_field)
        return z[:, bw:-bw, :].contiguous() if bw > 0 else z

    def score_candidates(
        self,
        brain_enc: torch.Tensor,
        aud_feat: torch.Tensor,
        *,
        return_audio_encs: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Score `(B, K, M, T)` (for M-band) or `(B, K, D_in, T)` (for multi-dim WavLM)."""
        bsz, k_cand, c_dim, n_t = aud_feat.shape
        if self.band_logits is not None:
            # aud_feat: (B, K, M, T) -> run shared 1-band encoder on (B*K*M, T, 1)
            z = self.audio_encoder(aud_feat.reshape(bsz * k_cand * c_dim, n_t, 1))
            a_stack = z.view(bsz, k_cand, c_dim, z.shape[1], z.shape[2])  # (B, K, M, T_c, D)
            band_w = F.softmax(self.band_logits, dim=0)
            b_segs = torch.tensor_split(brain_enc, self.head.n_segments, dim=1)
            a_segs = torch.tensor_split(a_stack, self.head.n_segments, dim=3)
            corrs = [self.head.corr(bs[:, None, None, :, :], asg) for bs, asg in zip(b_segs, a_segs)]
            c_all = torch.cat(corrs, dim=-1)
            band_s = self.head.seg_w(c_all).squeeze(-1) * self.head.log_tau.exp()
            s_raw = (band_s * band_w.view(1, 1, -1)).sum(dim=2)
            audio_bktd = torch.einsum("m,bkmtd->bktd", band_w, a_stack) if return_audio_encs else None
        else:
            # aud_feat: (B, K, D_in, T) -> (B*K, T, D_in)
            z = self.audio_encoder(aud_feat.permute(0, 1, 3, 2).reshape(bsz * k_cand, n_t, c_dim))
            a_bktd = z.view(bsz, k_cand, z.shape[1], z.shape[2])  # (B, K, T_c, D)
            b_segs = torch.tensor_split(brain_enc, self.head.n_segments, dim=1)
            a_segs = torch.tensor_split(a_bktd, self.head.n_segments, dim=2)
            corrs = [self.head.corr(bs[:, None, :, :], asg) for bs, asg in zip(b_segs, a_segs)]
            c_all = torch.cat(corrs, dim=-1)
            s_raw = self.head.seg_w(c_all).squeeze(-1) * self.head.log_tau.exp()
            audio_bktd = a_bktd if return_audio_encs else None

        couple_logits = s_raw - s_raw.mean(dim=1, keepdim=True)
        return couple_logits, audio_bktd

    def score_candidates_multihorizon(
        self,
        brain_enc: torch.Tensor,
        aud_feat: torch.Tensor,
        horizons_64hz: tuple[int, ...] = (128, 320, 640),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One-pass multi-horizon coupling `(s_full [B,K], s_mh [B,K,H])` reusing a single audio encoder pass."""
        bsz, k_cand, c_dim, n_t = aud_feat.shape
        t_c_full = int(brain_enc.shape[1])

        if self.band_logits is not None:
            z = self.audio_encoder(aud_feat.reshape(bsz * k_cand * c_dim, n_t, 1))
            a_stack = z.view(bsz, k_cand, c_dim, z.shape[1], z.shape[2])  # (B, K, M, T_c, D)
            band_w = F.softmax(self.band_logits, dim=0).view(1, 1, -1)

            def _pool_m(b_sl: torch.Tensor, a_sl: torch.Tensor) -> torch.Tensor:
                b_segs = torch.tensor_split(b_sl, self.head.n_segments, dim=1)
                a_segs = torch.tensor_split(a_sl, self.head.n_segments, dim=3)
                corrs = [self.head.corr(bs[:, None, None, :, :], asg) for bs, asg in zip(b_segs, a_segs)]
                band_s = self.head.seg_w(torch.cat(corrs, dim=-1)).squeeze(-1) * self.head.log_tau.exp()
                sr = (band_s * band_w).sum(dim=2)
                return sr - sr.mean(dim=1, keepdim=True)

            s_full = _pool_m(brain_enc, a_stack)
            mh_list: list[torch.Tensor] = []
            for h in horizons_64hz:
                bw_h = compute_crop_width(int(h), self.receptive_field)
                tc_h = min(t_c_full, max(self.head.n_segments * 2, int(h) - 2 * bw_h))
                if tc_h >= t_c_full:
                    mh_list.append(s_full)
                else:
                    mh_list.append(_pool_m(brain_enc[:, -tc_h:], a_stack[:, :, :, -tc_h:, :]))
            return s_full, torch.stack(mh_list, dim=-1)

        z = self.audio_encoder(aud_feat.permute(0, 1, 3, 2).reshape(bsz * k_cand, n_t, c_dim))
        a_bktd = z.view(bsz, k_cand, z.shape[1], z.shape[2])

        def _pool_d(b_sl: torch.Tensor, a_sl: torch.Tensor) -> torch.Tensor:
            b_segs = torch.tensor_split(b_sl, self.head.n_segments, dim=1)
            a_segs = torch.tensor_split(a_sl, self.head.n_segments, dim=2)
            corrs = [self.head.corr(bs[:, None, :, :], asg) for bs, asg in zip(b_segs, a_segs)]
            sr = self.head.seg_w(torch.cat(corrs, dim=-1)).squeeze(-1) * self.head.log_tau.exp()
            return sr - sr.mean(dim=1, keepdim=True)

        s_full = _pool_d(brain_enc, a_bktd)
        mh_list_d: list[torch.Tensor] = []
        for h in horizons_64hz:
            bw_h = compute_crop_width(int(h), self.receptive_field)
            tc_h = min(t_c_full, max(self.head.n_segments * 2, int(h) - 2 * bw_h))
            if tc_h >= t_c_full:
                mh_list_d.append(s_full)
            else:
                mh_list_d.append(_pool_d(brain_enc[:, -tc_h:], a_bktd[:, :, -tc_h:, :]))
        return s_full, torch.stack(mh_list_d, dim=-1)


class DynamicFeatureGate(nn.Module):
    """Candidate-permutation-invariant per-window dynamic reliability gate across `M` branches."""

    def __init__(self, n_branches: int, hidden: int = 24) -> None:
        super().__init__()
        self.n_branches = int(n_branches)
        self.net = nn.Sequential(
            nn.Linear(self.n_branches * 5, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.n_branches),
        )
        # Initialize near uniform across branches
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    @staticmethod
    def branch_stats(s_bk: torch.Tensor, brain_enc: torch.Tensor, aud_bktd: torch.Tensor) -> torch.Tensor:
        """Return `(B, 5)` candidate-permutation-invariant reliability descriptor."""
        s_sorted, _ = torch.sort(s_bk.float(), dim=1, descending=True)
        margin = s_sorted[:, 0] - s_sorted[:, 1]
        s_std = s_bk.float().std(dim=1, unbiased=False)
        s_max = s_bk.float().abs().max(dim=1).values
        b_rms = brain_enc.float().std(dim=1, unbiased=False).mean(dim=-1)
        a_rms = aud_bktd.float().std(dim=2, unbiased=False).mean(dim=(1, 2))
        return torch.stack([margin, s_std, s_max, b_rms, a_rms], dim=-1)

    def forward(self, stats_list: list[torch.Tensor]) -> torch.Tensor:
        x = torch.cat(stats_list, dim=-1)
        return F.softmax(self.net(x), dim=-1)


class ParallelMultiFeatureAADNet(nn.Module):
    """Parallel multi-feature EEG-Audio AAD network with dynamic per-window gating."""

    BRANCH_NAMES: tuple[str, ...] = ("gammatone", "onset_flux", "wavlm")

    def __init__(
        self,
        *,
        n_eeg_ch: int = 6,
        wavlm_dim: int = 64,
        d_common: int = 16,
        n_segments: int = 5,
        dropout: float = 0.1,
        n_classes: int = 4,
    ) -> None:
        super().__init__()
        self.branches = nn.ModuleDict(
            {
                "gammatone": _CouplingExpertBranch(
                    n_eeg_ch=n_eeg_ch, audio_in_ch=1, audio_n_bands=8, d_common=d_common, n_segments=n_segments, dropout=dropout, n_classes=n_classes
                ),
                "onset_flux": _CouplingExpertBranch(
                    n_eeg_ch=n_eeg_ch, audio_in_ch=1, audio_n_bands=8, d_common=d_common, n_segments=n_segments, dropout=dropout, n_classes=n_classes
                ),
                "wavlm": _CouplingExpertBranch(
                    n_eeg_ch=n_eeg_ch, audio_in_ch=int(wavlm_dim), audio_n_bands=1, d_common=d_common, n_segments=n_segments, dropout=dropout, n_classes=n_classes
                ),
            }
        )
        self.gate = DynamicFeatureGate(n_branches=3)

    def forward_detailed(
        self,
        eeg_btc: torch.Tensor,
        aud_gam_bkmt: torch.Tensor,
        aud_wav_bkdt: torch.Tensor,
        *,
        spk_of_slot: torch.Tensor | None = None,
        adv_lam: float = 1.0,
        include_train_heads: bool = False,
        detach_for_gate: bool = False,
    ) -> dict[str, Any]:
        aud_ons_bkmt = compute_causal_normalized_onsets(aud_gam_bkmt)
        inputs_map = {
            "gammatone": aud_gam_bkmt,
            "onset_flux": aud_ons_bkmt,
            "wavlm": aud_wav_bkdt,
        }

        branch_logits: dict[str, torch.Tensor] = {}
        branch_brain: dict[str, torch.Tensor] = {}
        branch_aud: dict[str, torch.Tensor] = {}
        stats_list: list[torch.Tensor] = []

        for name in self.BRANCH_NAMES:
            br: _CouplingExpertBranch = self.branches[name]  # type: ignore[assignment]
            b_enc = br.encode_eeg(eeg_btc)
            s_m, a_bktd = br.score_candidates(b_enc, inputs_map[name], return_audio_encs=True)
            assert a_bktd is not None
            branch_logits[name] = s_m
            branch_brain[name] = b_enc
            branch_aud[name] = a_bktd
            if detach_for_gate:
                stats_list.append(DynamicFeatureGate.branch_stats(s_m.detach(), b_enc.detach(), a_bktd.detach()))
            else:
                stats_list.append(DynamicFeatureGate.branch_stats(s_m, b_enc, a_bktd))

        alpha = self.gate(stats_list)  # (B, 3)
        stacked_s = torch.stack(
            [branch_logits[n].detach() if detach_for_gate else branch_logits[n] for n in self.BRANCH_NAMES], dim=1
        )  # (B, 3, K)
        couple_dyn = (alpha.unsqueeze(-1) * stacked_s).sum(dim=1)  # (B, K)

        out: dict[str, Any] = {
            "couple_logits": couple_dyn,
            "alpha": alpha,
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
            # Joint fused logit uses mean spatial head + couple_dyn
            mean_sp_slot = torch.stack([fused_logits[n] - branch_logits[n] for n in self.BRANCH_NAMES], dim=0).mean(dim=0)
            out["logits"] = couple_dyn + mean_sp_slot
            out["branch_brain"] = branch_brain
            out["branch_aud"] = branch_aud
            out["branch_spk_logits"] = spk_logits
            out["branch_fused_logits"] = fused_logits
            out["branch_adv_logits"] = adv_logits
        return out

    def forward(
        self,
        eeg_btc: torch.Tensor,
        aud_gam_bkmt: torch.Tensor,
        aud_wav_bkdt: torch.Tensor,
    ) -> torch.Tensor:
        return self.forward_detailed(eeg_btc, aud_gam_bkmt, aud_wav_bkdt, include_train_heads=False)["couple_logits"]
