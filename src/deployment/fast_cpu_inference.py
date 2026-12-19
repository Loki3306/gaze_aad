"""Fast CPU TorchScript inference wrappers for V2 AAD models.

Wraps `GammatoneOnsetAADNet`, `CrossModalDynamicAADNet`, and `CausalSwitchGRUHead`
ensembles with `torch.jit.trace(..., check_trace=False)` + `torch.jit.freeze` +
`torch.jit.optimize_for_inference` for low-latency CPU deployment, with automatic
numerical parity verification (`max |d_logit| < 1e-3`) and graceful eager fallback.
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.imu_sequence_builder import FAST_CHANNELS, SLOW_CHANNELS
from src.models.causal_conformer_aad import CausalConformerAADNet
from src.models.causal_switch_gru import CausalSwitchGRUHead
from src.models.cross_modal_dynamic_aad import CrossModalDynamicAADNet
from src.models.gammatone_onset_aad import GammatoneOnsetAADNet
from src.models.parallel_multifeature_aad import compute_causal_normalized_onsets
from src.models.ref_c_aad import compute_crop_width
from src.models.v3_unified_multimodal import V3RichLatentUnifiedNet

_LOG = logging.getLogger(__name__)


def _unwrap_models(models: nn.Module | Sequence[nn.Module]) -> list[nn.Module]:
    if isinstance(models, nn.Module):
        if hasattr(models, "models") and isinstance(models.models, (nn.ModuleList, list, tuple)):
            out = list(models.models)
        else:
            out = [models]
    else:
        out = list(models)
    if not out:
        raise ValueError("Expected at least one model to wrap.")
    for m in out:
        m.to("cpu")
        m.eval()
    return out


def _trace_and_optimize(module: nn.Module, example_inputs: tuple[torch.Tensor, ...]) -> torch.jit.ScriptModule:
    module.eval()
    with torch.no_grad():
        traced = torch.jit.trace(module, example_inputs, check_trace=False)
        traced = torch.jit.freeze(traced.eval())
        traced = torch.jit.optimize_for_inference(traced)
    return traced


# ---------------------------------------------------------------------------
# 1. GammatoneOnsetAADNet
# ---------------------------------------------------------------------------


class _FusedGammatoneBase(nn.Module):
    """Fuses `S` `GammatoneOnsetAADNet` seeds x 2 branches (`G = 2*S` groups) into batched Conv1d+GroupNorm."""

    def __init__(self, models: Sequence[GammatoneOnsetAADNet]) -> None:
        super().__init__()
        self.n_seeds = len(models)
        self.n_groups = 2 * self.n_seeds
        branches = []
        branch_weights = []
        for m in models:
            branches.append(m.branches["gammatone"])
            branches.append(m.branches["onset_flux"])
            branch_weights.append(float(m.gammatone_weight) / self.n_seeds)
            branch_weights.append(float(m.onset_weight) / self.n_seeds)

        b0 = branches[0]
        self.n_segments = int(b0.head.n_segments)
        self.d_common = int(b0.d_common)
        self.receptive_field = int(b0.receptive_field)
        self.norm_tol = float(b0.head.norm_tol)

        # Fuse EEG DilatedEncoder + eeg_proj
        eeg0 = b0.eeg_enc
        in_eeg = int(eeg0.spatial_conv.in_channels)
        sf_eeg = int(eeg0.spatial_conv.out_channels)
        self.eeg_spatial = nn.Conv1d(in_eeg * self.n_groups, sf_eeg * self.n_groups, kernel_size=1, groups=self.n_groups)
        self.eeg_spatial.weight.data.copy_(torch.cat([br.eeg_enc.spatial_conv.weight.data for br in branches], dim=0))
        self.eeg_spatial.bias.data.copy_(torch.cat([br.eeg_enc.spatial_conv.bias.data for br in branches], dim=0))

        self.eeg_convs = nn.ModuleList()
        self.eeg_norms = nn.ModuleList()
        for li in range(len(eeg0.convs)):
            c0 = eeg0.convs[li]
            n0 = eeg0.norms[li]
            c = nn.Conv1d(
                int(c0.in_channels) * self.n_groups,
                int(c0.out_channels) * self.n_groups,
                kernel_size=int(c0.kernel_size[0]),
                dilation=int(c0.dilation[0]),
                padding=int(c0.padding[0]),
                groups=self.n_groups,
            )
            c.weight.data.copy_(torch.cat([br.eeg_enc.convs[li].weight.data for br in branches], dim=0))
            c.bias.data.copy_(torch.cat([br.eeg_enc.convs[li].bias.data for br in branches], dim=0))
            self.eeg_convs.append(c)

            gn = nn.GroupNorm(int(n0.num_groups) * self.n_groups, int(n0.num_channels) * self.n_groups, eps=float(n0.eps))
            gn.weight.data.copy_(torch.cat([br.eeg_enc.norms[li].weight.data for br in branches], dim=0))
            gn.bias.data.copy_(torch.cat([br.eeg_enc.norms[li].bias.data for br in branches], dim=0))
            self.eeg_norms.append(gn)

        self.eeg_proj = nn.Conv1d(
            self.d_common * self.n_groups,
            self.d_common * self.n_groups,
            kernel_size=1,
            groups=self.n_groups,
        )
        self.eeg_proj.weight.data.copy_(
            torch.cat([br.eeg_proj.weight.data.unsqueeze(-1) for br in branches], dim=0)
        )
        self.eeg_proj.bias.data.copy_(torch.cat([br.eeg_proj.bias.data for br in branches], dim=0))

        # Fuse Audio DilatedEncoder
        aud0 = b0.audio_encoder.encoder
        self.aud_convs = nn.ModuleList()
        self.aud_norms = nn.ModuleList()
        for li in range(len(aud0.convs)):
            c0 = aud0.convs[li]
            n0 = aud0.norms[li]
            c = nn.Conv1d(
                int(c0.in_channels) * self.n_groups,
                int(c0.out_channels) * self.n_groups,
                kernel_size=int(c0.kernel_size[0]),
                dilation=int(c0.dilation[0]),
                padding=int(c0.padding[0]),
                groups=self.n_groups,
            )
            c.weight.data.copy_(torch.cat([br.audio_encoder.encoder.convs[li].weight.data for br in branches], dim=0))
            c.bias.data.copy_(torch.cat([br.audio_encoder.encoder.convs[li].bias.data for br in branches], dim=0))
            self.aud_convs.append(c)

            gn = nn.GroupNorm(int(n0.num_groups) * self.n_groups, int(n0.num_channels) * self.n_groups, eps=float(n0.eps))
            gn.weight.data.copy_(torch.cat([br.audio_encoder.encoder.norms[li].weight.data for br in branches], dim=0))
            gn.bias.data.copy_(torch.cat([br.audio_encoder.encoder.norms[li].bias.data for br in branches], dim=0))
            self.aud_norms.append(gn)

        # Combine seg_w * log_tau.exp() -> (G, n_segments * D) and branch_weight * band_w -> (G, M)
        seg_w_list = [br.head.seg_w.weight.data.squeeze(0) * br.head.log_tau.data.exp() for br in branches]
        self.register_buffer("seg_weights", torch.stack(seg_w_list, dim=0))  # (G, S*D)
        band_w_list = [F.softmax(br.band_logits.data, dim=0) * bw for br, bw in zip(branches, branch_weights)]
        self.register_buffer("band_branch_weights", torch.stack(band_w_list, dim=0))  # (G, M)

    def _corr(self, b: torch.Tensor, a: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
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

    def encode_all(self, eeg_btc: torch.Tensor, aud_gam_bkmt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, n_t, _ = eeg_btc.shape
        _, k_cand, n_bands, _ = aud_gam_bkmt.shape
        bw = compute_crop_width(int(n_t), self.receptive_field)

        # EEG: (B, T, C) -> (B, G*C, T)
        xe = eeg_btc.transpose(1, 2).repeat(1, self.n_groups, 1)
        xe = self.eeg_spatial(xe)
        n_el = len(self.eeg_convs)
        for i, (conv, norm) in enumerate(zip(self.eeg_convs, self.eeg_norms)):
            xe = norm(conv(xe))
            if i < n_el - 1:
                xe = F.relu(xe)
        xe = self.eeg_proj(xe)
        if bw > 0:
            xe = xe[:, :, bw:-bw]
        t_c = xe.shape[-1]
        # (B, G, D, T_c) -> (B, G, T_c, D)
        b_enc = xe.view(bsz, self.n_groups, self.d_common, t_c).permute(0, 1, 3, 2).contiguous()

        # Audio: stack [gam, ons] x n_seeds -> (B*K*M, G, T)
        aud_ons_bkmt = compute_causal_normalized_onsets(aud_gam_bkmt)
        xa = torch.stack([aud_gam_bkmt, aud_ons_bkmt], dim=3).reshape(bsz * k_cand * n_bands, 2, n_t)
        xa = xa.repeat(1, self.n_seeds, 1)
        n_al = len(self.aud_convs)
        for i, (conv, norm) in enumerate(zip(self.aud_convs, self.aud_norms)):
            xa = norm(conv(xa))
            if i < n_al - 1:
                xa = F.relu(xa)
        if bw > 0:
            xa = xa[:, :, bw:-bw]
        # (B, K, M, G, D, T_c) -> (B, G, K, M, T_c, D)
        a_enc = (
            xa.view(bsz, k_cand, n_bands, self.n_groups, self.d_common, t_c)
            .permute(0, 3, 1, 2, 5, 4)
            .contiguous()
        )
        return b_enc, a_enc

    def pool_slice(self, b_sl: torch.Tensor, a_sl: torch.Tensor) -> torch.Tensor:
        b_segs = torch.tensor_split(b_sl, self.n_segments, dim=2)
        a_segs = torch.tensor_split(a_sl, self.n_segments, dim=4)
        corrs = [self._corr(bs[:, :, None, None, :, :], asg) for bs, asg in zip(b_segs, a_segs)]
        c_all = torch.cat(corrs, dim=-1)  # (B, G, K, M, S*D)
        # Dot with seg_weights (G, S*D) -> (B, G, K, M)
        band_s = (c_all * self.seg_weights.view(1, self.n_groups, 1, 1, -1)).sum(dim=-1)
        # Weighted sum over G and M -> (B, K)
        sr = (band_s * self.band_branch_weights.view(1, self.n_groups, 1, -1)).sum(dim=(1, 3))
        return sr - sr.mean(dim=1, keepdim=True)


class _FusedGammatoneCouplingModule(nn.Module):
    def __init__(self, models: Sequence[GammatoneOnsetAADNet]) -> None:
        super().__init__()
        self.fused = _FusedGammatoneBase(models)

    def forward(self, eeg_btc: torch.Tensor, aud_gam_bkmt: torch.Tensor) -> torch.Tensor:
        b_enc, a_enc = self.fused.encode_all(eeg_btc, aud_gam_bkmt)
        return self.fused.pool_slice(b_enc, a_enc)


class _FusedGammatoneMultiHorizonModule(nn.Module):
    def __init__(
        self,
        models: Sequence[GammatoneOnsetAADNet],
        horizons_64hz: tuple[int, ...] = (128, 320, 640),
    ) -> None:
        super().__init__()
        self.fused = _FusedGammatoneBase(models)
        self.horizons_64hz = tuple(int(h) for h in horizons_64hz)

    def forward(self, eeg_btc: torch.Tensor, aud_gam_bkmt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b_enc, a_enc = self.fused.encode_all(eeg_btc, aud_gam_bkmt)
        t_c_full = int(b_enc.shape[2])
        s_full = self.fused.pool_slice(b_enc, a_enc)
        mh_list: list[torch.Tensor] = []
        for h in self.horizons_64hz:
            bw_h = compute_crop_width(int(h), self.fused.receptive_field)
            tc_h = min(t_c_full, max(self.fused.n_segments * 2, int(h) - 2 * bw_h))
            if tc_h >= t_c_full:
                mh_list.append(s_full)
            else:
                mh_list.append(self.fused.pool_slice(b_enc[:, :, -tc_h:, :], a_enc[:, :, :, :, -tc_h:, :]))
        return s_full, torch.stack(mh_list, dim=-1)


class _GammatoneCouplingEnsembleModule(nn.Module):
    def __init__(self, models: Sequence[GammatoneOnsetAADNet]) -> None:
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, eeg_btc: torch.Tensor, aud_gam_bkmt: torch.Tensor) -> torch.Tensor:
        outs = [m(eeg_btc, aud_gam_bkmt) for m in self.models]
        return torch.stack(outs, dim=0).mean(dim=0)


class _GammatoneMultiHorizonEnsembleModule(nn.Module):
    def __init__(
        self,
        models: Sequence[GammatoneOnsetAADNet],
        horizons_64hz: tuple[int, ...] = (128, 320, 640),
    ) -> None:
        super().__init__()
        self.models = nn.ModuleList(models)
        self.horizons_64hz = tuple(int(h) for h in horizons_64hz)

    def forward(self, eeg_btc: torch.Tensor, aud_gam_bkmt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        aud_ons_bkmt = compute_causal_normalized_onsets(aud_gam_bkmt)
        s_full_list: list[torch.Tensor] = []
        s_mh_list: list[torch.Tensor] = []
        for m in self.models:
            br_g = m.branches["gammatone"]
            br_o = m.branches["onset_flux"]
            full_g, mh_g = br_g.score_candidates_multihorizon(
                br_g.encode_eeg(eeg_btc), aud_gam_bkmt, horizons_64hz=self.horizons_64hz
            )
            full_o, mh_o = br_o.score_candidates_multihorizon(
                br_o.encode_eeg(eeg_btc), aud_ons_bkmt, horizons_64hz=self.horizons_64hz
            )
            s_full_list.append(m.gammatone_weight * full_g + m.onset_weight * full_o)
            s_mh_list.append(m.gammatone_weight * mh_g + m.onset_weight * mh_o)
        return torch.stack(s_full_list, dim=0).mean(dim=0), torch.stack(s_mh_list, dim=0).mean(dim=0)


class FastCPUGammatoneWrapper(nn.Module):
    """TorchScript-optimized CPU wrapper for `GammatoneOnsetAADNet` ensembles."""

    def __init__(
        self,
        models: Sequence[GammatoneOnsetAADNet] | nn.Module,
        *,
        default_t: int = 640,
        default_horizons: tuple[int, ...] = (128, 320, 640),
        enable_jit: bool = True,
    ) -> None:
        super().__init__()
        raw_models = _unwrap_models(models)
        self.models = nn.ModuleList(raw_models)
        self.default_t = int(default_t)
        self.default_horizons = tuple(int(h) for h in default_horizons)
        self.is_traced = False
        self.parity_max_diff: float = 0.0

        # Infer input dimensions from first model
        first = raw_models[0]
        gam_branch = first.branches["gammatone"]
        self._n_eeg_ch = int(gam_branch.eeg_enc.conv_in.in_channels) if hasattr(gam_branch.eeg_enc, "conv_in") else 6
        self._n_bands = int(gam_branch.audio_n_bands)

        self._jit_coupling_cache: dict[int, torch.jit.ScriptModule] = {}
        self._jit_mh_cache: dict[tuple[int, tuple[int, ...]], torch.jit.ScriptModule] = {}
        self._eager_coupling = _GammatoneCouplingEnsembleModule(raw_models)

        if enable_jit:
            self._pretrace_defaults()

    def _pretrace_defaults(self) -> None:
        try:
            eeg_ex = torch.zeros(1, self.default_t, self._n_eeg_ch, dtype=torch.float32)
            aud_ex = torch.zeros(1, 2, self._n_bands, self.default_t, dtype=torch.float32)
            try:
                coup_mod: nn.Module = _FusedGammatoneCouplingModule(list(self.models))
                mh_mod: nn.Module = _FusedGammatoneMultiHorizonModule(list(self.models), self.default_horizons)
            except Exception:
                coup_mod = _GammatoneCouplingEnsembleModule(list(self.models))
                mh_mod = _GammatoneMultiHorizonEnsembleModule(list(self.models), self.default_horizons)
            self._jit_coupling_cache[self.default_t] = _trace_and_optimize(coup_mod, (eeg_ex, aud_ex))
            self._jit_mh_cache[(self.default_t, self.default_horizons)] = _trace_and_optimize(mh_mod, (eeg_ex, aud_ex))
            self.is_traced = True
        except Exception as exc:  # pragma: no cover - defensive fallback
            _LOG.warning("FastCPUGammatoneWrapper JIT trace failed, falling back to eager: %s", exc)
            self._jit_coupling_cache.clear()
            self._jit_mh_cache.clear()
            self.is_traced = False

    def disable_jit(self) -> None:
        self._jit_coupling_cache.clear()
        self._jit_mh_cache.clear()
        self.is_traced = False

    @torch.no_grad()
    def forward(self, eeg_btc: torch.Tensor, aud_gam_bkmt: torch.Tensor) -> torch.Tensor:
        t_len = int(eeg_btc.shape[1])
        if self.is_traced and t_len in self._jit_coupling_cache:
            return self._jit_coupling_cache[t_len](eeg_btc, aud_gam_bkmt)
        return self._eager_coupling(eeg_btc, aud_gam_bkmt)

    @torch.no_grad()
    def forward_candidate_coupling(self, eeg_btc: torch.Tensor, audio_list: list[torch.Tensor]) -> torch.Tensor:
        stacked_bktm = torch.stack(audio_list, dim=1)  # (B, K, T, M)
        aud_gam_bkmt = stacked_bktm.permute(0, 1, 3, 2).contiguous()
        return self.forward(eeg_btc, aud_gam_bkmt)

    @torch.no_grad()
    def forward_multihorizon_coupling(
        self,
        eeg_btc: torch.Tensor,
        audio_list: list[torch.Tensor],
        horizons_64hz: tuple[int, ...] = (128, 320, 640),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t_len = int(eeg_btc.shape[1])
        hz = tuple(int(h) for h in horizons_64hz)
        key = (t_len, hz)
        if self.is_traced and key in self._jit_mh_cache:
            aud_gam_bkmt = torch.stack(audio_list, dim=1).permute(0, 1, 3, 2).contiguous()
            return self._jit_mh_cache[key](eeg_btc, aud_gam_bkmt)

        pairs = [m.forward_multihorizon_coupling(eeg_btc, audio_list, horizons_64hz=hz) for m in self.models]
        s_full = torch.stack([p[0] for p in pairs], dim=0).mean(dim=0)
        s_mh = torch.stack([p[1] for p in pairs], dim=0).mean(dim=0)
        return s_full, s_mh


# ---------------------------------------------------------------------------
# 2. CrossModalDynamicAADNet
# ---------------------------------------------------------------------------


class _CrossModalEnsembleTraceModule(nn.Module):
    def __init__(
        self,
        models: Sequence[CrossModalDynamicAADNet],
        *,
        use_switch_head: bool,
        use_cand_mask: bool,
        temperature: float,
    ) -> None:
        super().__init__()
        self.models = nn.ModuleList(models)
        self.use_switch_head = bool(use_switch_head)
        self.use_cand_mask = bool(use_cand_mask)
        self.temperature = float(max(temperature, 0.05))

    def forward(
        self,
        rel_feats: torch.Tensor,
        ea_logits: torch.Tensor,
        rel_seq: torch.Tensor,
        imu_rel_seq: torch.Tensor,
        imu_slow: torch.Tensor,
        imu_fast: torch.Tensor,
        has_imu: torch.Tensor,
        ea_logits_mh: torch.Tensor,
        rel_feats_fast: torch.Tensor,
        cand_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        cm_arg = cand_mask if self.use_cand_mask else None
        outs = [
            m(
                rel_feats=rel_feats,
                ea_logits=ea_logits,
                rel_seq=rel_seq,
                imu_rel_seq=imu_rel_seq,
                imu_slow=imu_slow,
                imu_fast=imu_fast,
                has_imu=has_imu,
                cand_mask=cm_arg,
                ea_logits_mh=ea_logits_mh,
                rel_feats_fast=rel_feats_fast,
            )
            for m in self.models
        ]
        logits = torch.stack([o["logits"] for o in outs], dim=0).mean(dim=0)
        probs = F.softmax(logits / self.temperature, dim=-1)
        if self.use_cand_mask:
            probs = probs * cand_mask.to(probs.dtype)
        alpha_gaze = torch.stack([o["alpha_gaze"] for o in outs], dim=0).mean(dim=0)
        alpha_imu = torch.stack([o["alpha_imu"] for o in outs], dim=0).mean(dim=0)
        alpha_ea = torch.stack([o["alpha_ea"] for o in outs], dim=0).mean(dim=0)
        s_gaze = torch.stack([o["s_gaze"] for o in outs], dim=0).mean(dim=0)
        s_imu = torch.stack([o["s_imu"] for o in outs], dim=0).mean(dim=0)
        if self.use_switch_head:
            switch_prob = torch.stack([o["switch_prob"] for o in outs], dim=0).mean(dim=0)
            return logits, probs, alpha_gaze, alpha_imu, alpha_ea, s_gaze, s_imu, switch_prob
        return logits, probs, alpha_gaze, alpha_imu, alpha_ea, s_gaze, s_imu


class FastCPUCrossModalWrapper(nn.Module):
    """TorchScript-optimized CPU wrapper for `CrossModalDynamicAADNet` ensembles."""

    def __init__(
        self,
        models: Sequence[CrossModalDynamicAADNet] | nn.Module,
        *,
        enable_jit: bool = True,
    ) -> None:
        super().__init__()
        raw_models = _unwrap_models(models)
        self.models = nn.ModuleList(raw_models)
        self.is_traced = False
        self.parity_max_diff: float = 0.0

        self._jit_modules: dict[tuple[bool, int, int, int, int], torch.jit.ScriptModule] = {}
        if enable_jit:
            self._pretrace_defaults()

    @property
    def rel_tcn(self) -> nn.Module | None:
        return self.models[0].rel_tcn if len(self.models) > 0 else None

    @property
    def imu_rel_tcn(self) -> nn.Module | None:
        return self.models[0].imu_rel_tcn if len(self.models) > 0 else None

    @property
    def rel_dim(self) -> int:
        return int(self.models[0].rel_dim) if len(self.models) > 0 else 14

    @property
    def use_switch_head(self) -> bool:
        return bool(len(self.models) > 0 and getattr(self.models[0], "use_switch_head", False))

    def get_temperature(self) -> float:
        if len(self.models) > 0 and hasattr(self.models[0], "get_temperature"):
            return float(sum(float(m.get_temperature()) for m in self.models) / len(self.models))
        return 1.0

    def _infer_seq_channels(self) -> tuple[int, int]:
        rs_ch = 11
        im_ch = 8
        if self.rel_tcn is not None and hasattr(self.rel_tcn, "stem"):
            rs_ch = int(self.rel_tcn.stem.in_channels)
        if self.imu_rel_tcn is not None and hasattr(self.imu_rel_tcn, "stem"):
            im_ch = int(self.imu_rel_tcn.stem.in_channels)
        return rs_ch, im_ch

    def _pretrace_defaults(self) -> None:
        try:
            rs_ch, im_ch = self._infer_seq_channels()
            rdim = self.rel_dim
            rf = torch.zeros(1, 2, rdim, dtype=torch.float32)
            rf[:, :, 11:14] = 0.8
            rff = rf.clone()
            ea = torch.zeros(1, 2, dtype=torch.float32)
            rseq = torch.zeros(1, 2, rs_ch, 160, dtype=torch.float32)
            irseq = torch.zeros(1, 2, im_ch, 160, dtype=torch.float32)
            islow = torch.zeros(1, 160, len(SLOW_CHANNELS), dtype=torch.float32)
            ifast = torch.zeros(1, 64, len(FAST_CHANNELS), dtype=torch.float32)
            himu = torch.ones(1, dtype=torch.bool)
            ea_mh = torch.zeros(1, 2, 3, dtype=torch.float32)
            cmask = torch.ones(1, 2, dtype=torch.bool)

            for use_cm in (False, True):
                mod = _CrossModalEnsembleTraceModule(
                    list(self.models),
                    use_switch_head=self.use_switch_head,
                    use_cand_mask=use_cm,
                    temperature=self.get_temperature(),
                )
                self._jit_modules[(use_cm, 160, 160, 160, 64)] = _trace_and_optimize(
                    mod,
                    (rf, ea, rseq, irseq, islow, ifast, himu, ea_mh, rff, cmask),
                )
            self.is_traced = True
        except Exception as exc:
            _LOG.warning("FastCPUCrossModalWrapper JIT trace failed, falling back to eager: %s", exc)
            self._jit_modules.clear()
            self.is_traced = False

    def disable_jit(self) -> None:
        self._jit_modules.clear()
        self.is_traced = False

    def _can_use_jit(self, kwargs: dict[str, Any]) -> tuple[bool, tuple[bool, int, int, int, int] | None]:
        if not self.is_traced:
            return False, None
        rel_feats = kwargs.get("rel_feats")
        ea_logits = kwargs.get("ea_logits")
        rel_seq = kwargs.get("rel_seq")
        imu_rel_seq = kwargs.get("imu_rel_seq")
        imu_slow = kwargs.get("imu_slow")
        imu_fast = kwargs.get("imu_fast")
        has_imu = kwargs.get("has_imu")
        ea_logits_mh = kwargs.get("ea_logits_mh")
        rel_feats_fast = kwargs.get("rel_feats_fast")
        if (
            rel_feats is None
            or ea_logits is None
            or rel_seq is None
            or imu_rel_seq is None
            or imu_slow is None
            or imu_fast is None
            or has_imu is None
            or ea_logits_mh is None
            or rel_feats_fast is None
        ):
            return False, None
        # Ensure dynamic branches match traced path (q_gaze > 0, q_imu > 0, has_imu any)
        if not bool((rel_feats[:, :, 11] > 0).any()):
            return False, None
        if not bool((rel_feats[:, :, 13] > 0).any()):
            return False, None
        if not bool(has_imu.any()):
            return False, None
        use_cm = kwargs.get("cand_mask") is not None
        key = (
            use_cm,
            int(rel_seq.shape[-1]),
            int(imu_rel_seq.shape[-1]),
            int(imu_slow.shape[1]),
            int(imu_fast.shape[1]),
        )
        return (key in self._jit_modules), key

    @torch.no_grad()
    def _forward_eager(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        outs = [m(**kwargs) for m in self.models]
        logits = torch.stack([o["logits"] for o in outs], dim=0).mean(dim=0)
        cand_mask = kwargs.get("cand_mask")
        temp = max(self.get_temperature(), 0.05)
        probs = F.softmax(logits / temp, dim=-1)
        if cand_mask is not None:
            probs = probs * cand_mask.to(probs.device, probs.dtype)
        res: dict[str, torch.Tensor] = {
            "logits": logits,
            "probs": probs,
            "alpha_gaze": torch.stack([o["alpha_gaze"] for o in outs], dim=0).mean(dim=0),
            "alpha_imu": torch.stack([o["alpha_imu"] for o in outs], dim=0).mean(dim=0),
            "alpha_ea": torch.stack([o["alpha_ea"] for o in outs], dim=0).mean(dim=0),
        }
        if len(outs) > 0 and "s_gaze" in outs[0]:
            res["s_gaze"] = torch.stack([o["s_gaze"] for o in outs], dim=0).mean(dim=0)
        if len(outs) > 0 and "s_imu" in outs[0]:
            res["s_imu"] = torch.stack([o["s_imu"] for o in outs], dim=0).mean(dim=0)
        if len(outs) > 0 and "switch_prob" in outs[0]:
            res["switch_prob"] = torch.stack([o["switch_prob"] for o in outs], dim=0).mean(dim=0)
        return res

    @torch.no_grad()
    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        ok, key = self._can_use_jit(kwargs)
        if ok and key is not None:
            rel_feats = kwargs["rel_feats"]
            bsz, n_cand, _ = rel_feats.shape
            cm = kwargs.get("cand_mask")
            if cm is None:
                cm = torch.ones((bsz, n_cand), dtype=torch.bool, device=rel_feats.device)
            tup = self._jit_modules[key](
                rel_feats,
                kwargs["ea_logits"],
                kwargs["rel_seq"],
                kwargs["imu_rel_seq"],
                kwargs["imu_slow"],
                kwargs["imu_fast"],
                kwargs["has_imu"],
                kwargs["ea_logits_mh"],
                kwargs["rel_feats_fast"],
                cm,
            )
            res: dict[str, torch.Tensor] = {
                "logits": tup[0],
                "probs": tup[1],
                "alpha_gaze": tup[2],
                "alpha_imu": tup[3],
                "alpha_ea": tup[4],
                "s_gaze": tup[5],
                "s_imu": tup[6],
            }
            if self.use_switch_head:
                res["switch_prob"] = tup[7]
            return res
        return self._forward_eager(**kwargs)


# ---------------------------------------------------------------------------
# 3. CausalSwitchGRUHead
# ---------------------------------------------------------------------------


class _SwitchGRUStepEnsembleModule(nn.Module):
    def __init__(self, models: Sequence[CausalSwitchGRUHead], *, use_cand_mask: bool) -> None:
        super().__init__()
        self.models = nn.ModuleList(models)
        self.use_cand_mask = bool(use_cand_mask)

    def forward(
        self,
        x_bkd: torch.Tensor,
        h_prev: torch.Tensor,
        cand_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cm_arg = cand_mask if self.use_cand_mask else None
        logits_list: list[torch.Tensor] = []
        sw_logit_list: list[torch.Tensor] = []
        sw_prob_list: list[torch.Tensor] = []
        h_next_list: list[torch.Tensor] = []
        for idx, m in enumerate(self.models):
            out_i, h_next_i = m.step(x_bkd, h_prev[idx], cand_mask=cm_arg)
            logits_list.append(out_i["logits"])
            sw_logit_list.append(out_i["switch_logit"])
            sw_prob_list.append(out_i["switch_prob"])
            h_next_list.append(h_next_i)
        logits = torch.stack(logits_list, dim=0).mean(dim=0)
        probs = F.softmax(logits, dim=-1)
        if self.use_cand_mask:
            probs = probs * cand_mask.to(probs.dtype)
        switch_logit = torch.stack(sw_logit_list, dim=0).mean(dim=0)
        switch_prob = torch.stack(sw_prob_list, dim=0).mean(dim=0)
        h_next = torch.stack(h_next_list, dim=0)
        return logits, probs, switch_logit, switch_prob, h_next


class FastCPUSwitchGRUWrapper(nn.Module):
    """TorchScript-optimized CPU wrapper for `CausalSwitchGRUHead` ensembles."""

    def __init__(
        self,
        models: Sequence[CausalSwitchGRUHead] | nn.Module,
        *,
        enable_jit: bool = True,
    ) -> None:
        super().__init__()
        raw_models = _unwrap_models(models)
        self.models = nn.ModuleList(raw_models)
        self.is_traced = False
        self.parity_max_diff: float = 0.0

        first = raw_models[0]
        self._in_dim = int(first.in_dim)
        self._num_layers = int(first.num_layers)
        self._hidden_size = int(first.hidden_size)
        self._jit_step: dict[bool, torch.jit.ScriptModule] = {}

        if enable_jit:
            self._pretrace_defaults()

    def _pretrace_defaults(self) -> None:
        try:
            x_ex = torch.zeros(1, 2, self._in_dim, dtype=torch.float32)
            h_ex = torch.zeros(len(self.models), self._num_layers, 1, 2, self._hidden_size, dtype=torch.float32)
            cm_ex = torch.ones(1, 2, dtype=torch.bool)
            for use_cm in (False, True):
                mod = _SwitchGRUStepEnsembleModule(list(self.models), use_cand_mask=use_cm)
                self._jit_step[use_cm] = _trace_and_optimize(mod, (x_ex, h_ex, cm_ex))
            self.is_traced = True
        except Exception as exc:  # pragma: no cover - defensive fallback
            _LOG.warning("FastCPUSwitchGRUWrapper JIT trace failed, falling back to eager: %s", exc)
            self._jit_step.clear()
            self.is_traced = False

    def disable_jit(self) -> None:
        self._jit_step.clear()
        self.is_traced = False

    @torch.no_grad()
    def step(
        self,
        x_bkd: torch.Tensor,
        h_prev: torch.Tensor | None = None,
        cand_mask: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        bsz, n_cand, _ = x_bkd.shape
        if h_prev is None:
            h_in = torch.zeros(
                len(self.models),
                self._num_layers,
                bsz,
                n_cand,
                self._hidden_size,
                dtype=x_bkd.dtype,
                device=x_bkd.device,
            )
        else:
            h_in = h_prev

        use_cm = cand_mask is not None
        if self.is_traced and use_cm in self._jit_step:
            cm_arg = cand_mask if cand_mask is not None else torch.ones((bsz, n_cand), dtype=torch.bool, device=x_bkd.device)
            logits, probs, switch_logit, switch_prob, h_next = self._jit_step[use_cm](x_bkd, h_in, cm_arg)
            return {
                "logits": logits,
                "probs": probs,
                "switch_logit": switch_logit,
                "switch_prob": switch_prob,
            }, h_next

        outs: list[dict[str, torch.Tensor]] = []
        h_nexts: list[torch.Tensor] = []
        for idx, m in enumerate(self.models):
            h_i = h_prev[idx] if h_prev is not None else None
            out_i, h_next_i = m.step(x_bkd, h_i, cand_mask=cand_mask)
            outs.append(out_i)
            h_nexts.append(h_next_i)
        logits = torch.stack([o["logits"] for o in outs], dim=0).mean(dim=0)
        probs = F.softmax(logits, dim=-1)
        if cand_mask is not None:
            probs = probs * cand_mask.to(probs.device, probs.dtype)
        switch_logit = torch.stack([o["switch_logit"] for o in outs], dim=0).mean(dim=0)
        switch_prob = torch.stack([o["switch_prob"] for o in outs], dim=0).mean(dim=0)
        return {
            "logits": logits,
            "probs": probs,
            "switch_logit": switch_logit,
            "switch_prob": switch_prob,
        }, torch.stack(h_nexts, dim=0)


# ---------------------------------------------------------------------------
# 4. Compilation helpers with numerical parity verification
# ---------------------------------------------------------------------------


def compile_fast_cpu_gammatone(
    models: Sequence[GammatoneOnsetAADNet] | nn.Module,
    *,
    tol: float = 1e-3,
    default_t: int = 640,
    horizons_64hz: tuple[int, ...] = (128, 320, 640),
) -> FastCPUGammatoneWrapper:
    """Compile and parity-verify a `FastCPUGammatoneWrapper` (`max |d_logit| < tol`)."""
    raw_models = _unwrap_models(models)
    wrapper = FastCPUGammatoneWrapper(raw_models, default_t=default_t, default_horizons=horizons_64hz, enable_jit=True)
    if not wrapper.is_traced:
        return wrapper

    try:
        gen = torch.Generator().manual_seed(0)
        max_diff = 0.0
        for k_cand in (2, 4):
            eeg = torch.randn(1, default_t, wrapper._n_eeg_ch, generator=gen)
            aud_list = [torch.randn(1, default_t, wrapper._n_bands, generator=gen) for _ in range(k_cand)]
            with torch.no_grad():
                eager_pairs = [
                    m.forward_multihorizon_coupling(eeg, aud_list, horizons_64hz=horizons_64hz) for m in raw_models
                ]
                eager_sf = torch.stack([p[0] for p in eager_pairs], dim=0).mean(dim=0)
                eager_smh = torch.stack([p[1] for p in eager_pairs], dim=0).mean(dim=0)
                fast_sf, fast_smh = wrapper.forward_multihorizon_coupling(eeg, aud_list, horizons_64hz=horizons_64hz)
                d_sf = float((fast_sf - eager_sf).abs().max().item())
                d_smh = float((fast_smh - eager_smh).abs().max().item())
                max_diff = max(max_diff, d_sf, d_smh)
        wrapper.parity_max_diff = max_diff
        if max_diff >= tol or not torch.isfinite(torch.tensor(max_diff)):
            _LOG.warning("Gammatone parity check failed (max_diff=%.3e >= %.3e); falling back to eager.", max_diff, tol)
            wrapper.disable_jit()
    except Exception as exc:
        _LOG.warning("Gammatone parity check errored (%s); falling back to eager.", exc)
        wrapper.disable_jit()
    return wrapper


def compile_fast_cpu_crossmodal(
    models: Sequence[CrossModalDynamicAADNet] | nn.Module,
    *,
    tol: float = 1e-3,
) -> FastCPUCrossModalWrapper:
    """Compile and parity-verify a `FastCPUCrossModalWrapper` (`max |d_logit| < tol`)."""
    raw_models = _unwrap_models(models)
    wrapper = FastCPUCrossModalWrapper(raw_models, enable_jit=True)
    if not wrapper.is_traced:
        return wrapper

    try:
        gen = torch.Generator().manual_seed(1)
        rs_ch, im_ch = wrapper._infer_seq_channels()
        rdim = wrapper.rel_dim
        max_diff = 0.0
        for k_cand in (2, 4):
            rf = torch.randn(1, k_cand, rdim, generator=gen)
            rf[:, :, 11:14] = 0.8
            rff = torch.randn(1, k_cand, rdim, generator=gen)
            rff[:, :, 11:14] = 0.8
            kw: dict[str, Any] = {
                "rel_feats": rf,
                "ea_logits": torch.randn(1, k_cand, generator=gen),
                "rel_seq": torch.randn(1, k_cand, rs_ch, 160, generator=gen),
                "imu_rel_seq": torch.randn(1, k_cand, im_ch, 160, generator=gen),
                "imu_slow": torch.randn(1, 160, len(SLOW_CHANNELS), generator=gen),
                "imu_fast": torch.randn(1, 64, len(FAST_CHANNELS), generator=gen),
                "has_imu": torch.ones(1, dtype=torch.bool),
                "ea_logits_mh": torch.randn(1, k_cand, 3, generator=gen),
                "rel_feats_fast": rff,
            }
            with torch.no_grad():
                eager_out = wrapper._forward_eager(**kw)
                fast_out = wrapper(**kw)
                diff = float((fast_out["logits"] - eager_out["logits"]).abs().max().item())
                max_diff = max(max_diff, diff)
        wrapper.parity_max_diff = max_diff
        if max_diff >= tol or not torch.isfinite(torch.tensor(max_diff)):
            _LOG.warning("CrossModal parity check failed (max_diff=%.3e >= %.3e); falling back to eager.", max_diff, tol)
            wrapper.disable_jit()
    except Exception as exc:
        _LOG.warning("CrossModal parity check errored (%s); falling back to eager.", exc)
        wrapper.disable_jit()
    return wrapper


def compile_fast_cpu_switch_gru(
    models: Sequence[CausalSwitchGRUHead] | nn.Module,
    *,
    tol: float = 1e-3,
) -> FastCPUSwitchGRUWrapper:
    """Compile and parity-verify a `FastCPUSwitchGRUWrapper` (`max |d_logit| < tol`)."""
    raw_models = _unwrap_models(models)
    wrapper = FastCPUSwitchGRUWrapper(raw_models, enable_jit=True)
    if not wrapper.is_traced:
        return wrapper

    try:
        gen = torch.Generator().manual_seed(2)
        max_diff = 0.0
        for k_cand in (2, 4):
            x = torch.randn(1, k_cand, wrapper._in_dim, generator=gen)
            with torch.no_grad():
                eager_logits_list = []
                for m in raw_models:
                    o_i, _ = m.step(x, None, cand_mask=None)
                    eager_logits_list.append(o_i["logits"])
                eager_logits = torch.stack(eager_logits_list, dim=0).mean(dim=0)
                fast_out, _ = wrapper.step(x, None, cand_mask=None)
                diff = float((fast_out["logits"] - eager_logits).abs().max().item())
                max_diff = max(max_diff, diff)
        wrapper.parity_max_diff = max_diff
        if max_diff >= tol or not torch.isfinite(torch.tensor(max_diff)):
            _LOG.warning("SwitchGRU parity check failed (max_diff=%.3e >= %.3e); falling back to eager.", max_diff, tol)
            wrapper.disable_jit()
    except Exception as exc:
        _LOG.warning("SwitchGRU parity check errored (%s); falling back to eager.", exc)
        wrapper.disable_jit()
    return wrapper


# ---------------------------------------------------------------------------
# 5. V3 CausalConformerAADNet & V3RichLatentUnifiedNet
# ---------------------------------------------------------------------------


class _ConformerCouplingEnsembleModule(nn.Module):
    def __init__(self, models: Sequence[CausalConformerAADNet]) -> None:
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, eeg_btc: torch.Tensor, aud_gam_bkmt: torch.Tensor) -> torch.Tensor:
        outs = [m(eeg_btc, aud_gam_bkmt) for m in self.models]
        return torch.stack(outs, dim=0).mean(dim=0)


class _ConformerMultiHorizonEnsembleModule(nn.Module):
    def __init__(
        self,
        models: Sequence[CausalConformerAADNet],
        horizons_64hz: tuple[int, ...] = (128, 320, 640),
    ) -> None:
        super().__init__()
        self.models = nn.ModuleList(models)
        self.horizons_64hz = tuple(int(h) for h in horizons_64hz)

    def forward(self, eeg_btc: torch.Tensor, aud_gam_bkmt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        aud_ons_bkmt = compute_causal_normalized_onsets(aud_gam_bkmt)
        s_full_list: list[torch.Tensor] = []
        s_mh_list: list[torch.Tensor] = []
        for m in self.models:
            eeg_feat = m.eeg_frontend(eeg_btc)
            br_g = m.branches["gammatone"]
            br_o = m.branches["onset_flux"]
            sf_g, smh_g = br_g.score_candidates_multihorizon(
                br_g.encode_eeg_branch(eeg_feat),
                aud_gam_bkmt,
                eeg_btc,
                horizons_64hz=self.horizons_64hz,
            )
            sf_o, smh_o = br_o.score_candidates_multihorizon(
                br_o.encode_eeg_branch(eeg_feat),
                aud_ons_bkmt,
                eeg_btc,
                horizons_64hz=self.horizons_64hz,
            )
            s_full_list.append(m.gammatone_weight * sf_g + m.onset_weight * sf_o)
            s_mh_list.append(m.gammatone_weight * smh_g + m.onset_weight * smh_o)
        return torch.stack(s_full_list, dim=0).mean(dim=0), torch.stack(s_mh_list, dim=0).mean(dim=0)


class FastCPUConformerWrapper(nn.Module):
    """TorchScript-optimized CPU wrapper for `CausalConformerAADNet` ensembles."""

    def __init__(
        self,
        models: Sequence[CausalConformerAADNet] | nn.Module,
        *,
        default_t: int = 640,
        default_horizons: tuple[int, ...] = (128, 320, 640),
        enable_jit: bool = True,
    ) -> None:
        super().__init__()
        raw_models = _unwrap_models(models)
        self.models = nn.ModuleList(raw_models)
        self.default_t = int(default_t)
        self.default_horizons = tuple(int(h) for h in default_horizons)
        self.is_traced = False
        self.parity_max_diff: float = 0.0

        first = raw_models[0]
        self._n_eeg_ch = int(getattr(first, "n_eeg_ch", 6))
        self._n_bands = int(getattr(first, "audio_n_bands", 8))

        self._jit_coupling_cache: dict[int, torch.jit.ScriptModule] = {}
        self._jit_mh_cache: dict[tuple[int, tuple[int, ...]], torch.jit.ScriptModule] = {}
        self._eager_coupling = _ConformerCouplingEnsembleModule(raw_models)
        self._eager_mh = _ConformerMultiHorizonEnsembleModule(raw_models, self.default_horizons)

        if enable_jit:
            self._pretrace_defaults()

    def _pretrace_defaults(self) -> None:
        try:
            eeg_ex = torch.zeros(1, self.default_t, self._n_eeg_ch, dtype=torch.float32)
            aud_ex = torch.zeros(1, 2, self._n_bands, self.default_t, dtype=torch.float32)
            coup_mod = _ConformerCouplingEnsembleModule(list(self.models))
            mh_mod = _ConformerMultiHorizonEnsembleModule(list(self.models), self.default_horizons)
            self._jit_coupling_cache[self.default_t] = _trace_and_optimize(coup_mod, (eeg_ex, aud_ex))
            self._jit_mh_cache[(self.default_t, self.default_horizons)] = _trace_and_optimize(mh_mod, (eeg_ex, aud_ex))
            self.is_traced = True
        except Exception as exc:  # pragma: no cover - defensive fallback
            _LOG.warning("FastCPUConformerWrapper JIT trace failed, falling back to eager: %s", exc)
            self._jit_coupling_cache.clear()
            self._jit_mh_cache.clear()
            self.is_traced = False

    def disable_jit(self) -> None:
        self._jit_coupling_cache.clear()
        self._jit_mh_cache.clear()
        self.is_traced = False

    @torch.no_grad()
    def forward(self, eeg_btc: torch.Tensor, aud_gam_bkmt: torch.Tensor) -> torch.Tensor:
        t_len = int(eeg_btc.shape[1])
        if self.is_traced and t_len in self._jit_coupling_cache:
            return self._jit_coupling_cache[t_len](eeg_btc, aud_gam_bkmt)
        return self._eager_coupling(eeg_btc, aud_gam_bkmt)

    @torch.no_grad()
    def forward_candidate_coupling(self, eeg_btc: torch.Tensor, audio_list: list[torch.Tensor]) -> torch.Tensor:
        stacked_bktm = torch.stack(audio_list, dim=1)  # (B, K, T, M)
        aud_gam_bkmt = stacked_bktm.permute(0, 1, 3, 2).contiguous()
        return self.forward(eeg_btc, aud_gam_bkmt)

    @torch.no_grad()
    def forward_multihorizon_coupling(
        self,
        eeg_btc: torch.Tensor,
        audio_list: list[torch.Tensor],
        horizons_64hz: tuple[int, ...] = (128, 320, 640),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t_len = int(eeg_btc.shape[1])
        hz = tuple(int(h) for h in horizons_64hz)
        key = (t_len, hz)
        if self.is_traced and key in self._jit_mh_cache:
            aud_gam_bkmt = torch.stack(audio_list, dim=1).permute(0, 1, 3, 2).contiguous()
            return self._jit_mh_cache[key](eeg_btc, aud_gam_bkmt)

        pairs = [m.forward_multihorizon_coupling(eeg_btc, audio_list, horizons_64hz=hz) for m in self.models]
        s_full = torch.stack([p[0] for p in pairs], dim=0).mean(dim=0)
        s_mh = torch.stack([p[1] for p in pairs], dim=0).mean(dim=0)
        return s_full, s_mh


class _V3UnifiedStepEnsembleModule(nn.Module):
    def __init__(self, models: Sequence[V3RichLatentUnifiedNet], *, use_cand_mask: bool) -> None:
        super().__init__()
        self.models = nn.ModuleList(models)
        self.use_cand_mask = bool(use_cand_mask)

    def forward(
        self,
        x_bkd: torch.Tensor,
        h_prev: torch.Tensor,
        cand_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cm_arg = cand_mask if self.use_cand_mask else None
        logits_list: list[torch.Tensor] = []
        sw_logit_list: list[torch.Tensor] = []
        sw_prob_list: list[torch.Tensor] = []
        h_next_list: list[torch.Tensor] = []
        for idx, m in enumerate(self.models):
            out_i, h_next_i = m.step(x_bkd, h_prev[idx], cand_mask=cm_arg)
            logits_list.append(out_i["logits"])
            sw_logit_list.append(out_i["switch_logit"])
            sw_prob_list.append(out_i["switch_prob"])
            h_next_list.append(h_next_i)
        logits = torch.stack(logits_list, dim=0).mean(dim=0)
        probs = F.softmax(logits, dim=-1)
        if self.use_cand_mask:
            probs = probs * cand_mask.to(probs.dtype)
        switch_logit = torch.stack(sw_logit_list, dim=0).mean(dim=0)
        switch_prob = torch.stack(sw_prob_list, dim=0).mean(dim=0)
        h_next = torch.stack(h_next_list, dim=0)
        return logits, probs, switch_logit, switch_prob, h_next


class FastCPUV3UnifiedWrapper(nn.Module):
    """TorchScript-optimized CPU wrapper for `V3RichLatentUnifiedNet` ensembles."""

    def __init__(
        self,
        models: Sequence[V3RichLatentUnifiedNet] | nn.Module,
        *,
        enable_jit: bool = True,
    ) -> None:
        super().__init__()
        raw_models = _unwrap_models(models)
        self.models = nn.ModuleList(raw_models)
        self.is_traced = False
        self.parity_max_diff: float = 0.0

        first = raw_models[0]
        self._in_dim = int(first.in_dim)
        self._num_layers = int(first.num_layers)
        self._hidden_size = int(first.hidden_size)
        self._jit_step: dict[bool, torch.jit.ScriptModule] = {}

        if enable_jit:
            self._pretrace_defaults()

    def _pretrace_defaults(self) -> None:
        try:
            x_ex = torch.zeros(1, 2, self._in_dim, dtype=torch.float32)
            h_ex = torch.zeros(len(self.models), self._num_layers, 1, 2, self._hidden_size, dtype=torch.float32)
            cm_ex = torch.ones(1, 2, dtype=torch.bool)
            for use_cm in (False, True):
                mod = _V3UnifiedStepEnsembleModule(list(self.models), use_cand_mask=use_cm)
                self._jit_step[use_cm] = _trace_and_optimize(mod, (x_ex, h_ex, cm_ex))
            self.is_traced = True
        except Exception as exc:  # pragma: no cover - defensive fallback
            _LOG.warning("FastCPUV3UnifiedWrapper JIT trace failed, falling back to eager: %s", exc)
            self._jit_step.clear()
            self.is_traced = False

    def disable_jit(self) -> None:
        self._jit_step.clear()
        self.is_traced = False

    @torch.no_grad()
    def step(
        self,
        x_bkd: torch.Tensor,
        h_prev: torch.Tensor | None = None,
        cand_mask: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        bsz, n_cand, _ = x_bkd.shape
        if h_prev is None:
            h_in = torch.zeros(
                len(self.models),
                self._num_layers,
                bsz,
                n_cand,
                self._hidden_size,
                dtype=x_bkd.dtype,
                device=x_bkd.device,
            )
        else:
            h_in = h_prev

        use_cm = cand_mask is not None
        if self.is_traced and use_cm in self._jit_step:
            cm_arg = cand_mask if cand_mask is not None else torch.ones((bsz, n_cand), dtype=torch.bool, device=x_bkd.device)
            logits, probs, switch_logit, switch_prob, h_next = self._jit_step[use_cm](x_bkd, h_in, cm_arg)
            return {
                "logits": logits,
                "probs": probs,
                "switch_logit": switch_logit,
                "switch_prob": switch_prob,
            }, h_next

        outs: list[dict[str, torch.Tensor]] = []
        h_nexts: list[torch.Tensor] = []
        for idx, m in enumerate(self.models):
            h_i = h_prev[idx] if h_prev is not None else None
            out_i, h_next_i = m.step(x_bkd, h_i, cand_mask=cand_mask)
            outs.append(out_i)
            h_nexts.append(h_next_i)
        logits = torch.stack([o["logits"] for o in outs], dim=0).mean(dim=0)
        probs = F.softmax(logits, dim=-1)
        if cand_mask is not None:
            probs = probs * cand_mask.to(probs.device, probs.dtype)
        switch_logit = torch.stack([o["switch_logit"] for o in outs], dim=0).mean(dim=0)
        switch_prob = torch.stack([o["switch_prob"] for o in outs], dim=0).mean(dim=0)
        return {
            "logits": logits,
            "probs": probs,
            "switch_logit": switch_logit,
            "switch_prob": switch_prob,
        }, torch.stack(h_nexts, dim=0)

    @torch.no_grad()
    def forward_sequence(
        self,
        x_bktd: torch.Tensor,
        cand_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        outs = [m.forward_sequence(x_bktd, cand_mask=cand_mask) for m in self.models]
        logits = torch.stack([o["logits"] for o in outs], dim=0).mean(dim=0)
        probs = F.softmax(logits, dim=-1)
        if cand_mask is not None:
            cm = cand_mask.to(probs.device, probs.dtype)
            if cm.ndim == 2:
                cm = cm.unsqueeze(1)
            probs = probs * cm
        return {
            "logits": logits,
            "probs": probs,
            "switch_logit": torch.stack([o["switch_logit"] for o in outs], dim=0).mean(dim=0),
            "switch_prob": torch.stack([o["switch_prob"] for o in outs], dim=0).mean(dim=0),
        }

    @torch.no_grad()
    def forward(
        self,
        x_bktd: torch.Tensor,
        cand_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        return self.forward_sequence(x_bktd, cand_mask=cand_mask)


def compile_fast_cpu_conformer(
    models: Sequence[CausalConformerAADNet] | nn.Module,
    *,
    tol: float = 1e-3,
    default_t: int = 640,
    horizons_64hz: tuple[int, ...] = (128, 320, 640),
) -> FastCPUConformerWrapper:
    """Compile and parity-verify a `FastCPUConformerWrapper` (`max |d_logit| < tol`)."""
    raw_models = _unwrap_models(models)
    wrapper = FastCPUConformerWrapper(raw_models, default_t=default_t, default_horizons=horizons_64hz, enable_jit=True)
    if not wrapper.is_traced:
        return wrapper

    try:
        gen = torch.Generator().manual_seed(3)
        max_diff = 0.0
        for k_cand in (2, 4):
            eeg = torch.randn(1, default_t, wrapper._n_eeg_ch, generator=gen)
            aud_list = [torch.randn(1, default_t, wrapper._n_bands, generator=gen) for _ in range(k_cand)]
            with torch.no_grad():
                eager_pairs = [
                    m.forward_multihorizon_coupling(eeg, aud_list, horizons_64hz=horizons_64hz) for m in raw_models
                ]
                eager_sf = torch.stack([p[0] for p in eager_pairs], dim=0).mean(dim=0)
                eager_smh = torch.stack([p[1] for p in eager_pairs], dim=0).mean(dim=0)
                fast_sf, fast_smh = wrapper.forward_multihorizon_coupling(eeg, aud_list, horizons_64hz=horizons_64hz)
                d_sf = float((fast_sf - eager_sf).abs().max().item())
                d_smh = float((fast_smh - eager_smh).abs().max().item())
                max_diff = max(max_diff, d_sf, d_smh)
        wrapper.parity_max_diff = max_diff
        if max_diff >= tol or not torch.isfinite(torch.tensor(max_diff)):
            _LOG.warning("Conformer parity check failed (max_diff=%.3e >= %.3e); falling back to eager.", max_diff, tol)
            wrapper.disable_jit()
    except Exception as exc:
        _LOG.warning("Conformer parity check errored (%s); falling back to eager.", exc)
        wrapper.disable_jit()
    return wrapper


def compile_fast_cpu_v3_unified(
    models: Sequence[V3RichLatentUnifiedNet] | nn.Module,
    *,
    tol: float = 1e-3,
) -> FastCPUV3UnifiedWrapper:
    """Compile and parity-verify a `FastCPUV3UnifiedWrapper` (`max |d_logit| < tol`)."""
    raw_models = _unwrap_models(models)
    wrapper = FastCPUV3UnifiedWrapper(raw_models, enable_jit=True)
    if not wrapper.is_traced:
        return wrapper

    try:
        gen = torch.Generator().manual_seed(4)
        max_diff = 0.0
        for k_cand in (2, 4):
            for use_cm in (False, True):
                cm = torch.ones(1, k_cand, dtype=torch.bool) if use_cm else None
                if cm is not None and k_cand == 4:
                    cm[:, -1] = False
                h_e: list[torch.Tensor | None] = [None] * len(raw_models)
                h_f: torch.Tensor | None = None
                for _ in range(2):
                    x = torch.randn(1, k_cand, wrapper._in_dim, generator=gen)
                    with torch.no_grad():
                        eager_logits_list: list[torch.Tensor] = []
                        eager_sw_list: list[torch.Tensor] = []
                        for idx, m in enumerate(raw_models):
                            o_i, h_next_i = m.step(x, h_e[idx], cand_mask=cm)
                            h_e[idx] = h_next_i
                            eager_logits_list.append(o_i["logits"])
                            eager_sw_list.append(o_i["switch_prob"])
                        eager_logits = torch.stack(eager_logits_list, dim=0).mean(dim=0)
                        eager_sw = torch.stack(eager_sw_list, dim=0).mean(dim=0)
                        fast_out, h_f = wrapper.step(x, h_f, cand_mask=cm)
                        d_lg = float((fast_out["logits"] - eager_logits).abs().max().item())
                        d_sw = float((fast_out["switch_prob"] - eager_sw).abs().max().item())
                        max_diff = max(max_diff, d_lg, d_sw)
        wrapper.parity_max_diff = max_diff
        if max_diff >= tol or not torch.isfinite(torch.tensor(max_diff)):
            _LOG.warning("V3Unified parity check failed (max_diff=%.3e >= %.3e); falling back to eager.", max_diff, tol)
            wrapper.disable_jit()
    except Exception as exc:
        _LOG.warning("V3Unified parity check errored (%s); falling back to eager.", exc)
        wrapper.disable_jit()
    return wrapper
