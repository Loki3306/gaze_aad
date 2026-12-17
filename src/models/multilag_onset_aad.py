"""Warm-Anchored Bilateral + Segmented Multi-Lag Cortical AAD Decoder (`MultiLagOnsetAADNet` v3).

Builds directly on `RefCAADModel` (`H1b` parity backbone: `DilatedEncoder` with `GroupNorm`,
`6 -> 8 -> 16` spatial stem, and symmetric boundary-cropped `CroppedAudioEncoder` `640 -> 578`)
with two strictly controlled, warm-anchored upgrades:

  1. Zero-initialized Bilateral Hemispheric Residual Stem (`use_bilateral_residual=True`):
     Applies a shared 3-ch ear-temple `DilatedEncoder` to Left `(FC5, T7, CP5)` and Right
     `(FC6, T8, CP6)`, forming `[h_L - h_R, h_L + h_R]` (contralateral dipole difference +
     diotic common sum) gated by `tanh(gamma_bi)` initialized at `0.0` (exact `H1b` parity at init).
  2. Warm-Anchored `SegmentedMultiLagCouplingHead` (`n_segments=5`, `lags=(0, 4, 8, 12)` =
     `0, +62.5, +125, +187.5 ms` @ 64 Hz):
     - Spans both in-phase `4-8 Hz` speech envelope and `90°` quadrature onset/slope (`62.5 ms`
       quarter-wave lag) across cortical N1/P2 latencies on quantile-matched 8-band audio.
     - Initializes `lag=0` segmented weights identically to `H1b` (`SegmentedCouplingHead`) and
       `lag > 0` cortical residual weights at `0.0` (eliminating multi-cycle boxcar comb-filter
       cancellation at epoch 0 while allowing independent `D`-dim polarity per cortical lag).
     - Provides `pairwise_multilag_scores` and `paired_multilag_score` so trial-disjoint within-
       subject `L3` CLIP contrastive (`w_clip=1.0`) and `null_hinges` (`w_null=0.5`) directly
       supervise all segments and cortical lags (fixing `05_LOSS_AND_TRAINING_AUDIT.md` §3.2).
     - Preserves exact `EEG == 0 -> 0.0` coupling neutrality (`zero_couple_max == 0.0`).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.maestro_classification import (
    AudioOnlyAdversary,
    DilatedEncoder,
    SpatialHead,
)
from src.models.ref_c_aad import CroppedAudioEncoder, compute_crop_width


def compute_causal_onset_audio(aud_bkmt: torch.Tensor) -> torch.Tensor:
    """Backwards-compatible helper expanding `(B, K, 8, T)` -> `(B, K, 16, T)` causal bands."""
    if aud_bkmt.ndim != 4 or aud_bkmt.shape[2] != 8:
        raise ValueError(f"Expected (B, K, 8, T), got {aud_bkmt.shape}")
    d1 = F.relu(aud_bkmt[:, :, :, 1:] - aud_bkmt[:, :, :, :-1])
    d1 = F.pad(d1, (1, 0))
    return torch.cat([aud_bkmt, d1], dim=2)


class SegmentedMultiLagCouplingHead(nn.Module):
    """Warm-anchored segmented multi-lag Pearson coupling head with full CLIP pairwise support."""

    def __init__(
        self,
        d_common: int = 16,
        n_segments: int = 5,
        lags: Sequence[int] = (0, 4, 8, 12),
        init_tau: float = 0.07,
        norm_tol: float = 1e-4,
    ) -> None:
        super().__init__()
        self.d_common = int(d_common)
        self.n_segments = int(n_segments)
        self.lags = tuple(int(l) for l in lags)
        if not self.lags or self.lags[0] != 0 or any(l < 0 for l in self.lags):
            raise ValueError(f"lags must start with 0 and be non-negative, got {self.lags}")
        self.norm_tol = float(norm_tol)

        # Base unsegmented w -> warm-copied into lag-0 seg_w0 (exact SegmentedCouplingHead parity)
        self.w = nn.Linear(self.d_common, 1, bias=False)
        self.seg_w0 = nn.Linear(self.n_segments * self.d_common, 1, bias=False)
        with torch.no_grad():
            self.seg_w0.weight.copy_(self.w.weight.repeat(1, self.n_segments) / float(self.n_segments))

        n_extra = len(self.lags) - 1
        self.lag_res_w: nn.Linear | None = None
        if n_extra > 0:
            self.lag_res_w = nn.Linear(n_extra * self.n_segments * self.d_common, 1, bias=False)
            nn.init.zeros_(self.lag_res_w.weight)

        self.log_tau = nn.Parameter(torch.tensor(math.log(1.0 / float(init_tau)), dtype=torch.float32))

    def _layout(self, t_crop: int) -> tuple[int, int]:
        max_lag = max(self.lags)
        t_avail = t_crop - max_lag
        if t_avail < self.n_segments * 4:
            raise ValueError(f"Cropped length {t_crop} too short for max_lag={max_lag}, n_segments={self.n_segments}")
        seg_len = t_avail // self.n_segments
        return seg_len, seg_len * self.n_segments

    def _norm_segments(self, x: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
        """Time-center and L2-normalize `(..., S, L_seg, D)` along `L_seg` (`dim=-2`) in FP32."""
        xf = x.float()
        xc = xf - xf.mean(dim=-2, keepdim=True)
        nx = xc.norm(dim=-2, keepdim=True)
        valid = nx > self.norm_tol
        x_unit = torch.where(valid, xc / (nx + eps), torch.zeros_like(xc))
        return x_unit, valid.squeeze(-2)

    def candidate_band_scores(self, brain_enc: torch.Tensor, a_stack: torch.Tensor) -> torch.Tensor:
        """Score `(B, T_c, D)` brain against `(B, K, M, T_c, D)` encoded audio -> `(B, K, M)`."""
        with torch.amp.autocast("cuda", enabled=False):
            bsz, t_c, d = brain_enc.shape
            _, k_cand, n_m, _, _ = a_stack.shape
            seg_len, t_use = self._layout(t_c)
            b_start = t_c - t_use

            b_tail = brain_enc[:, b_start:, :].reshape(bsz, self.n_segments, seg_len, d)
            b_unit, b_val = self._norm_segments(b_tail)  # (B, S, L, D), (B, S, D)

            lag_corrs: list[torch.Tensor] = []
            for lag in self.lags:
                a_sl = a_stack[:, :, :, b_start - lag : t_c - lag, :].reshape(
                    bsz, k_cand, n_m, self.n_segments, seg_len, d
                )
                a_unit, a_val = self._norm_segments(a_sl)
                c = (b_unit[:, None, None, :, :, :] * a_unit).sum(dim=-2)  # (B, K, M, S, D)
                c = torch.where(b_val[:, None, None, :, :] & a_val, c, torch.zeros_like(c))
                lag_corrs.append(c.reshape(bsz, k_cand, n_m, self.n_segments * d))

            raw = self.seg_w0(lag_corrs[0]).squeeze(-1)
            if self.lag_res_w is not None and len(lag_corrs) > 1:
                raw = raw + self.lag_res_w(torch.cat(lag_corrs[1:], dim=-1)).squeeze(-1)
            scale = torch.clamp(self.log_tau, max=math.log(50.0)).exp()
            return raw * scale

    def paired_multilag_score(self, brain_enc: torch.Tensor, audio_enc: torch.Tensor) -> torch.Tensor:
        """1-to-1 paired multi-lag segmented score `(B,)` for `null_hinges`."""
        with torch.amp.autocast("cuda", enabled=False):
            bsz, t_c, d = brain_enc.shape
            seg_len, t_use = self._layout(t_c)
            b_start = t_c - t_use

            b_unit, b_val = self._norm_segments(brain_enc[:, b_start:, :].reshape(bsz, self.n_segments, seg_len, d))
            lag_corrs: list[torch.Tensor] = []
            for lag in self.lags:
                a_unit, a_val = self._norm_segments(
                    audio_enc[:, b_start - lag : t_c - lag, :].reshape(bsz, self.n_segments, seg_len, d)
                )
                c = (b_unit * a_unit).sum(dim=-2)
                c = torch.where(b_val & a_val, c, torch.zeros_like(c))
                lag_corrs.append(c.reshape(bsz, self.n_segments * d))

            raw = self.seg_w0(lag_corrs[0]).squeeze(-1)
            if self.lag_res_w is not None and len(lag_corrs) > 1:
                raw = raw + self.lag_res_w(torch.cat(lag_corrs[1:], dim=-1)).squeeze(-1)
            scale = torch.clamp(self.log_tau, max=math.log(50.0)).exp()
            return raw * scale

    def pairwise_multilag_scores(self, brain_enc: torch.Tensor, audio_pos: torch.Tensor) -> torch.Tensor:
        """All-pairs `(B, B)` multi-lag segmented score matrix for `L3` cross-window CLIP InfoNCE."""
        with torch.amp.autocast("cuda", enabled=False):
            bsz, t_c, d = brain_enc.shape
            seg_len, t_use = self._layout(t_c)
            b_start = t_c - t_use

            b_unit, b_val = self._norm_segments(brain_enc[:, b_start:, :].reshape(bsz, self.n_segments, seg_len, d))
            b_unit = torch.where(b_val.unsqueeze(-2), b_unit, torch.zeros_like(b_unit))

            lag_corrs: list[torch.Tensor] = []
            for lag in self.lags:
                a_unit, a_val = self._norm_segments(
                    audio_pos[:, b_start - lag : t_c - lag, :].reshape(bsz, self.n_segments, seg_len, d)
                )
                a_unit = torch.where(a_val.unsqueeze(-2), a_unit, torch.zeros_like(a_unit))
                # (B_i, S, L, D) x (B_j, S, L, D) -> (B_i, B_j, S, D)
                c_ij = torch.einsum("isld,jsld->ijsd", b_unit, a_unit)
                lag_corrs.append(c_ij.reshape(bsz, bsz, self.n_segments * d))

            raw = self.seg_w0(lag_corrs[0]).squeeze(-1)
            if self.lag_res_w is not None and len(lag_corrs) > 1:
                raw = raw + self.lag_res_w(torch.cat(lag_corrs[1:], dim=-1)).squeeze(-1)
            scale = torch.clamp(self.log_tau, max=math.log(50.0)).exp()
            return raw * scale


class MultiLagOnsetAADNet(nn.Module):
    """Ref-C (`H1b`) parity backbone + Bilateral Residual Stem + Warm-Anchored Segmented Multi-Lag Head."""

    def __init__(
        self,
        *,
        n_eeg_ch: int = 6,
        audio_n_bands: int = 8,
        d_common: int = 16,
        spatial_filters: int = 8,
        layers: int = 5,
        n_segments: int = 5,
        lags_samples: Sequence[int] = (0, 4, 8, 12),
        use_bilateral_residual: bool = True,
        dropout: float = 0.1,
        n_classes: int = 4,
    ) -> None:
        super().__init__()
        if n_eeg_ch < 2 or (use_bilateral_residual and n_eeg_ch % 2 != 0):
            raise ValueError(f"Invalid n_eeg_ch={n_eeg_ch} for use_bilateral_residual={use_bilateral_residual}")

        self.n_eeg_ch = int(n_eeg_ch)
        self.audio_n_bands = int(audio_n_bands)
        self.d_common = int(d_common)
        self.n_segments = int(n_segments)
        self.lags = tuple(int(l) for l in lags_samples)
        self.use_bilateral_residual = bool(use_bilateral_residual)

        # 1. Exact H1b primary EEG encoder (6 -> 8 -> 16, GroupNorm, centred, cropped)
        self.eeg_enc = DilatedEncoder(
            in_channels=self.n_eeg_ch,
            spatial_filters=int(spatial_filters),
            dilation_filters=self.d_common,
            layers=int(layers),
            spatial=True,
            direction="centred",
            dropout=float(dropout),
        )
        self.eeg_proj = nn.Linear(self.d_common, self.d_common)

        # 2. Zero-initialized Bilateral Hemispheric Residual Stem ([h_L - h_R, h_L + h_R])
        self.bi_enc: DilatedEncoder | None = None
        self.bi_proj: nn.Linear | None = None
        self.gamma_bi: nn.Parameter | None = None
        if self.use_bilateral_residual:
            hemi_d = 12
            self.bi_enc = DilatedEncoder(
                in_channels=self.n_eeg_ch // 2,
                spatial_filters=6,
                dilation_filters=hemi_d,
                layers=int(layers),
                spatial=True,
                direction="centred",
                dropout=float(dropout),
            )
            self.bi_proj = nn.Linear(2 * hemi_d, self.d_common)
            self.gamma_bi = nn.Parameter(torch.zeros(1, dtype=torch.float32))

        # 3. Exact H1b shared 1-band CroppedAudioEncoder across 8 quantile-matched bands
        aud_base = DilatedEncoder(
            in_channels=1,
            dilation_filters=self.d_common,
            layers=int(layers),
            spatial=False,
            direction="centred",
            dropout=float(dropout),
        )
        self.receptive_field = int(aud_base.receptive_field)
        self.audio_encoder = CroppedAudioEncoder(aud_base, self.receptive_field)
        self.band_logits = nn.Parameter(torch.zeros(self.audio_n_bands, dtype=torch.float32))

        # 4. Warm-anchored Segmented Multi-Lag Coupling Head + H1b training-only regularizers
        self.head = SegmentedMultiLagCouplingHead(
            d_common=self.d_common,
            n_segments=self.n_segments,
            lags=self.lags,
        )
        self.spatial_head = SpatialHead(self.d_common, n_spk=int(n_classes))
        self.adversary = AudioOnlyAdversary(self.d_common)

    def encode_eeg(self, eeg_btc: torch.Tensor) -> torch.Tensor:
        """Encode `(B, T, C)` EEG -> boundary-cropped `(B, T_crop, D)`."""
        z = self.eeg_proj(self.eeg_enc(eeg_btc))
        if self.bi_enc is not None and self.bi_proj is not None and self.gamma_bi is not None:
            half = self.n_eeg_ch // 2
            h_l = self.bi_enc(eeg_btc[..., :half])
            h_r = self.bi_enc(eeg_btc[..., half:])
            z_bi = self.bi_proj(torch.cat([h_l - h_r, h_l + h_r], dim=-1))
            z = z + torch.tanh(self.gamma_bi) * z_bi
        bw = compute_crop_width(int(z.shape[1]), self.receptive_field)
        return z[:, bw:-bw, :].contiguous() if bw > 0 else z

    def encode_audio_bkmt(self, aud_bkmt: torch.Tensor) -> torch.Tensor:
        """Encode `(B, K, M, T)` audio -> `(B, K, M, T_crop, D)`."""
        bsz, k_cand, n_m, n_t = aud_bkmt.shape
        if n_m != self.audio_n_bands:
            raise ValueError(f"Expected {self.audio_n_bands} audio bands, got {n_m}")
        z = self.audio_encoder(aud_bkmt.reshape(bsz * k_cand * n_m, n_t, 1))
        return z.view(bsz, k_cand, n_m, z.shape[1], z.shape[2])

    def forward_train_full(
        self,
        eeg_btc: torch.Tensor,
        aud_bkmt: torch.Tensor,
        spk_of_slot: torch.Tensor,
        adv_lam: float = 1.0,
    ) -> dict[str, Any]:
        """Full `H1b`/`L3` training forward returning pure `couple_logits` + regularizer terms."""
        brain_enc = self.encode_eeg(eeg_btc)  # (B, T_c, D)
        a_stack = self.encode_audio_bkmt(aud_bkmt)  # (B, K, M, T_c, D)
        band_w = F.softmax(self.band_logits, dim=0)

        band_s = self.head.candidate_band_scores(brain_enc, a_stack)  # (B, K, M)
        s_raw = (band_s * band_w.view(1, 1, -1)).sum(dim=2)
        couple_logits = s_raw - s_raw.mean(dim=1, keepdim=True)

        # Band-mixed candidate encodings (B, K, T_c, D) for cross-window CLIP, null_hinges, adversary
        audio_encs_bktd = torch.einsum("m,bkmtd->bktd", band_w, a_stack)
        audio_encs_list = [audio_encs_bktd[:, k] for k in range(aud_bkmt.shape[1])]

        spk_canon = self.spatial_head(brain_enc)  # (B, 4)
        spk_slot = torch.gather(spk_canon, 1, spk_of_slot)
        fused_logits = couple_logits + spk_slot
        adv_logits = self.adversary(audio_encs_list, lam=adv_lam)

        return {
            "logits": fused_logits,
            "couple_logits": couple_logits,
            "spk_logits": spk_canon,
            "adv_logits": adv_logits,
            "brain_enc": brain_enc,
            "audio_encs_bktd": audio_encs_bktd,
        }

    def forward(self, eeg_btc: torch.Tensor, aud_bkmt: torch.Tensor) -> torch.Tensor:
        """Pure EEG-audio coupling logits `(B, K)` (`include_spatial_head=False`, zero spatial shortcut)."""
        brain_enc = self.encode_eeg(eeg_btc)
        a_stack = self.encode_audio_bkmt(aud_bkmt)
        band_w = F.softmax(self.band_logits, dim=0)
        band_s = self.head.candidate_band_scores(brain_enc, a_stack)
        s_raw = (band_s * band_w.view(1, 1, -1)).sum(dim=2)
        return s_raw - s_raw.mean(dim=1, keepdim=True)

    def forward_candidate_coupling(self, eeg_btc: torch.Tensor, audio: list[torch.Tensor]) -> torch.Tensor:
        """Drop-in `RefCAADModel.forward_candidate_coupling` compatibility for `raw_realtime_pipeline`."""
        stacked_bktm = torch.stack(audio, dim=1)  # (B, K, T, M)
        return self.forward(eeg_btc, stacked_bktm.permute(0, 1, 3, 2).contiguous())
