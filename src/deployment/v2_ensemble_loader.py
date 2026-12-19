"""Shared V2 & V3 ensemble wrappers & checkpoint loaders.

V2: `GammatoneOnsetAADNet`, `CrossModalDynamicAADNet`, `CausalSwitchGRUHead`.
V3: `CausalConformerAADNet`, `V3RichLatentUnifiedNet`.

Used by offline/online benchmarks (`scripts/92`, `scripts/93`) and the live
MAESTRO replay engine (`src/deployment/maestro_live_runner.py`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, overload

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.causal_conformer_aad import CausalConformerAADNet
from src.models.causal_switch_gru import CausalSwitchGRUHead
from src.models.cross_modal_dynamic_aad import CrossModalDynamicAADNet
from src.models.gammatone_onset_aad import GammatoneOnsetAADNet
from src.models.v3_unified_multimodal import V3_HOP_FEATURE_DIM, V3RichLatentUnifiedNet


class GammatoneOnsetEnsemble(nn.Module):
    """Multi-seed ensemble wrapper exposing `forward_candidate_coupling` & multi-horizon logits."""

    def __init__(self, models: list[GammatoneOnsetAADNet]) -> None:
        super().__init__()
        self.models = nn.ModuleList(models)

    @torch.no_grad()
    def forward_candidate_coupling(self, eeg_btc: torch.Tensor, audio: list[torch.Tensor]) -> torch.Tensor:
        outs = [m.forward_candidate_coupling(eeg_btc, audio) for m in self.models]
        return torch.stack(outs, dim=0).mean(dim=0)

    @torch.no_grad()
    def forward_multihorizon_coupling(
        self,
        eeg_btc: torch.Tensor,
        audio: list[torch.Tensor],
        horizons_64hz: tuple[int, ...] = (128, 320, 640),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pairs = [m.forward_multihorizon_coupling(eeg_btc, audio, horizons_64hz=horizons_64hz) for m in self.models]
        s_full = torch.stack([p[0] for p in pairs], dim=0).mean(dim=0)
        s_mh = torch.stack([p[1] for p in pairs], dim=0).mean(dim=0)
        return s_full, s_mh


class CrossModalEnsemble(nn.Module):
    """Multi-seed `CrossModalDynamicAADNet` ensemble drop-in for `DynamicAADStreamingRuntime`."""

    def __init__(self, models: list[CrossModalDynamicAADNet]) -> None:
        super().__init__()
        self.models = nn.ModuleList(models)

    @property
    def rel_tcn(self) -> nn.Module | None:
        return self.models[0].rel_tcn if len(self.models) > 0 else None

    @property
    def imu_rel_tcn(self) -> nn.Module | None:
        return self.models[0].imu_rel_tcn if len(self.models) > 0 else None

    @property
    def rel_dim(self) -> int:
        return self.models[0].rel_dim if len(self.models) > 0 else 14

    @property
    def use_switch_head(self) -> bool:
        return bool(len(self.models) > 0 and getattr(self.models[0], "use_switch_head", False))

    def get_temperature(self) -> float:
        if len(self.models) > 0 and hasattr(self.models[0], "get_temperature"):
            return float(sum(float(m.get_temperature()) for m in self.models) / len(self.models))
        return 1.0

    @torch.no_grad()
    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        outs = [m(**kwargs) for m in self.models]
        logits = torch.stack([o["logits"] for o in outs], dim=0).mean(dim=0)
        cand_mask = kwargs.get("cand_mask")
        probs = F.softmax(logits, dim=-1)
        if cand_mask is not None:
            probs = probs * cand_mask.to(probs.device, probs.dtype)
        res = {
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


class SwitchGRUEnsemble(nn.Module):
    """Multi-seed `CausalSwitchGRUHead` ensemble exposing `step(...)`."""

    def __init__(self, models: list[CausalSwitchGRUHead]) -> None:
        super().__init__()
        self.models = nn.ModuleList(models)

    @torch.no_grad()
    def step(
        self,
        x_bkd: torch.Tensor,
        h_prev: torch.Tensor | None = None,
        cand_mask: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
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
        switch_prob = torch.stack([o["switch_prob"] for o in outs], dim=0).mean(dim=0)
        return {"logits": logits, "probs": probs, "switch_prob": switch_prob}, torch.stack(h_nexts, dim=0)


class ConformerEnsemble(nn.Module):
    """Multi-seed `CausalConformerAADNet` ensemble exposing `forward_candidate_coupling` & multi-horizon logits."""

    def __init__(self, models: list[CausalConformerAADNet]) -> None:
        super().__init__()
        self.models = nn.ModuleList(models)

    @torch.no_grad()
    def forward(self, eeg_btc: torch.Tensor, aud_gam_bkmt: torch.Tensor) -> torch.Tensor:
        outs = [m(eeg_btc, aud_gam_bkmt) for m in self.models]
        return torch.stack(outs, dim=0).mean(dim=0)

    @torch.no_grad()
    def forward_candidate_coupling(self, eeg_btc: torch.Tensor, audio: list[torch.Tensor]) -> torch.Tensor:
        outs = [m.forward_candidate_coupling(eeg_btc, audio) for m in self.models]
        return torch.stack(outs, dim=0).mean(dim=0)

    @torch.no_grad()
    def forward_multihorizon_coupling(
        self,
        eeg_btc: torch.Tensor,
        audio: list[torch.Tensor],
        horizons_64hz: tuple[int, ...] = (128, 320, 640),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pairs = [m.forward_multihorizon_coupling(eeg_btc, audio, horizons_64hz=horizons_64hz) for m in self.models]
        s_full = torch.stack([p[0] for p in pairs], dim=0).mean(dim=0)
        s_mh = torch.stack([p[1] for p in pairs], dim=0).mean(dim=0)
        return s_full, s_mh


class V3UnifiedEnsemble(nn.Module):
    """Multi-seed `V3RichLatentUnifiedNet` ensemble exposing `step(...)` and `forward_sequence(...)`."""

    def __init__(self, models: list[V3RichLatentUnifiedNet]) -> None:
        super().__init__()
        self.models = nn.ModuleList(models)

    @torch.no_grad()
    def step(
        self,
        x_bkd: torch.Tensor,
        h_prev: torch.Tensor | None = None,
        cand_mask: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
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


def load_v2_fold_models(
    *,
    fold: int,
    go_ckpt_dir: Path,
    cm_ckpt_dir: Path,
    seeds: tuple[int, ...] = (42, 100, 2026),
    fast_cpu: bool = True,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, nn.Module]:
    """Load fold-matched `GammatoneOnsetAADNet` and `CrossModalDynamicAADNet` ensembles."""
    go_models: list[GammatoneOnsetAADNet] = []
    cm_models: list[CrossModalDynamicAADNet] = []
    for sv in seeds:
        p_go = Path(go_ckpt_dir) / f"gammatone_onset_s{sv}_fold{fold:02d}.pt"
        if p_go.is_file():
            m = GammatoneOnsetAADNet()
            m.load_state_dict(torch.load(str(p_go), map_location="cpu", weights_only=True))
            m.eval()
            go_models.append(m)

        p_cm = Path(cm_ckpt_dir) / f"crossmodal_mh_s{sv}_fold{fold}.pt"
        if p_cm.is_file():
            sd = torch.load(str(p_cm), map_location="cpu", weights_only=True)
            rs_ch = int(sd["base.rel_tcn.stem.weight"].shape[1]) if "base.rel_tcn.stem.weight" in sd else 11
            im_ch = int(sd["base.imu_rel_tcn.stem.weight"].shape[1]) if "base.imu_rel_tcn.stem.weight" in sd else 8
            use_sw = "switch_det_mlp.0.weight" in sd
            c = CrossModalDynamicAADNet(
                rel_dim=14,
                rel_seq_ch=rs_ch,
                imu_rel_seq_ch=im_ch,
                use_switch_head=use_sw,
            )
            c.load_state_dict(sd, strict=True)
            c.eval()
            cm_models.append(c)

    if not go_models:
        raise FileNotFoundError(f"No GammatoneOnset checkpoints found for fold {fold} in {go_ckpt_dir}")
    if not cm_models:
        raise FileNotFoundError(f"No CrossModalDynamicAADNet checkpoints found for fold {fold} in {cm_ckpt_dir}")
    if bool(fast_cpu) and torch.device(device).type == "cpu":
        from src.deployment.fast_cpu_inference import (
            compile_fast_cpu_crossmodal,
            compile_fast_cpu_gammatone,
        )

        return compile_fast_cpu_gammatone(go_models), compile_fast_cpu_crossmodal(cm_models)
    return GammatoneOnsetEnsemble(go_models), CrossModalEnsemble(cm_models)


def load_switch_gru_fold_models(
    *,
    fold: int,
    gru_ckpt_dir: Path,
    seeds: tuple[int, ...] = (42, 100, 2026),
    fast_cpu: bool = True,
    device: str | torch.device = "cpu",
) -> nn.Module:
    """Load fold-matched `CausalSwitchGRUHead` ensemble."""
    gru_models: list[CausalSwitchGRUHead] = []
    for sv in seeds:
        p_unified = Path(gru_ckpt_dir) / f"gru_unified_s{sv}_fold{fold}.pt"
        p_legacy = Path(gru_ckpt_dir) / f"gru_sw_s{sv}_fold{fold}.pt"
        p_gru = p_unified if p_unified.is_file() else p_legacy
        if p_gru.is_file():
            m = CausalSwitchGRUHead()
            m.load_state_dict(torch.load(str(p_gru), map_location="cpu", weights_only=True))
            m.eval()
            gru_models.append(m)
    if not gru_models:
        raise FileNotFoundError(f"No CausalSwitchGRUHead checkpoints found for fold {fold} in {gru_ckpt_dir}")
    if bool(fast_cpu) and torch.device(device).type == "cpu":
        from src.deployment.fast_cpu_inference import compile_fast_cpu_switch_gru

        return compile_fast_cpu_switch_gru(gru_models)
    return SwitchGRUEnsemble(gru_models)


def load_conformer_fold_models(
    *,
    fold: int,
    conformer_ckpt_dir: Path,
    seeds: tuple[int, ...] = (42, 100, 2026),
    fast_cpu: bool = True,
    device: str | torch.device = "cpu",
) -> nn.Module:
    """Load fold-matched `CausalConformerAADNet` ensemble (`conformer_s{sv}_fold{fold:02d}.pt`)."""
    conf_models: list[CausalConformerAADNet] = []
    for sv in seeds:
        p_conf = Path(conformer_ckpt_dir) / f"conformer_s{sv}_fold{fold:02d}.pt"
        if p_conf.is_file():
            sd = torch.load(str(p_conf), map_location="cpu", weights_only=True)
            n_eeg_ch = int(sd["eeg_frontend.spatial_conv.weight"].shape[1]) if "eeg_frontend.spatial_conv.weight" in sd else 6
            d_model = int(sd["eeg_frontend.spatial_conv.weight"].shape[0]) if "eeg_frontend.spatial_conv.weight" in sd else 32
            n_bands = (
                int(sd["branches.gammatone.audio_encoder.spatial_conv.weight"].shape[1])
                if "branches.gammatone.audio_encoder.spatial_conv.weight" in sd
                else 8
            )
            n_classes = (
                int(sd["branches.gammatone.spatial_head.net.3.weight"].shape[0])
                if "branches.gammatone.spatial_head.net.3.weight" in sd
                else 4
            )
            n_subjects = int(sd["subj_adv_head.net.3.weight"].shape[0]) if "subj_adv_head.net.3.weight" in sd else 20
            blk_cnt = sum(
                1 for k in sd if k.startswith("eeg_frontend.blocks.") and k.endswith(".conv.pw_in.weight")
            )
            n_blocks = blk_cnt if blk_cnt > 0 else 5
            m = CausalConformerAADNet(
                n_eeg_ch=n_eeg_ch,
                audio_n_bands=n_bands,
                d_model=d_model,
                d_common=d_model,
                n_eeg_blocks=n_blocks,
                n_classes=n_classes,
                n_subjects=n_subjects,
            )
            m.load_state_dict(sd, strict=True)
            m.eval()
            conf_models.append(m)
    if not conf_models:
        raise FileNotFoundError(f"No CausalConformerAADNet checkpoints found for fold {fold} in {conformer_ckpt_dir}")
    if bool(fast_cpu) and torch.device(device).type == "cpu":
        from src.deployment.fast_cpu_inference import compile_fast_cpu_conformer

        return compile_fast_cpu_conformer(conf_models)
    return ConformerEnsemble(conf_models)


def load_v3_unified_fold_models(
    *,
    fold: int,
    v3_unified_ckpt_dir: Path,
    seeds: tuple[int, ...] = (42, 100, 2026),
    fast_cpu: bool = True,
    device: str | torch.device = "cpu",
) -> nn.Module:
    """Load fold-matched `V3RichLatentUnifiedNet` ensemble (`v3_unified_s{sv}_fold{fold}.pt`)."""
    v3_models: list[V3RichLatentUnifiedNet] = []
    for sv in seeds:
        p_exact = Path(v3_unified_ckpt_dir) / f"v3_unified_s{sv}_fold{fold}.pt"
        p_pad = Path(v3_unified_ckpt_dir) / f"v3_unified_s{sv}_fold{fold:02d}.pt"
        p_v3 = p_exact if p_exact.is_file() else p_pad
        if p_v3.is_file():
            sd = torch.load(str(p_v3), map_location="cpu", weights_only=True)
            in_dim = int(sd["tok_in.0.weight"].shape[1]) if "tok_in.0.weight" in sd else V3_HOP_FEATURE_DIM
            d_tok = int(sd["tok_in.0.weight"].shape[0]) if "tok_in.0.weight" in sd else 32
            hidden_size = int(sd["logit_head.weight"].shape[1]) if "logit_head.weight" in sd else 64
            gru_layers = sum(1 for k in sd if k.startswith("gru.weight_ih_l")) or 2
            m = V3RichLatentUnifiedNet(
                in_dim=in_dim,
                d_tok=d_tok,
                hidden_size=hidden_size,
                gru_layers=gru_layers,
            )
            m.load_state_dict(sd, strict=True)
            m.eval()
            v3_models.append(m)
    if not v3_models:
        raise FileNotFoundError(f"No V3RichLatentUnifiedNet checkpoints found for fold {fold} in {v3_unified_ckpt_dir}")
    if bool(fast_cpu) and torch.device(device).type == "cpu":
        from src.deployment.fast_cpu_inference import compile_fast_cpu_v3_unified

        return compile_fast_cpu_v3_unified(v3_models)
    return V3UnifiedEnsemble(v3_models)


def load_v3_fold_models(
    *,
    fold: int,
    conformer_ckpt_dir: Path,
    v3_unified_ckpt_dir: Path,
    seeds: tuple[int, ...] = (42, 100, 2026),
    fast_cpu: bool = True,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, nn.Module]:
    """Load fold-matched `CausalConformerAADNet` and `V3RichLatentUnifiedNet` ensembles."""
    return (
        load_conformer_fold_models(
            fold=fold,
            conformer_ckpt_dir=conformer_ckpt_dir,
            seeds=seeds,
            fast_cpu=fast_cpu,
            device=device,
        ),
        load_v3_unified_fold_models(
            fold=fold,
            v3_unified_ckpt_dir=v3_unified_ckpt_dir,
            seeds=seeds,
            fast_cpu=fast_cpu,
            device=device,
        ),
    )


def auto_discover_v3_paths(
    *,
    models_root: Path | None = None,
    conformer_ckpt_dir: Path | None = None,
    v3_unified_ckpt_dir: Path | None = None,
) -> tuple[Path | None, Path | None]:
    """Locate optional V3 checkpoint directories under `data_cache/models/v3/` if present."""
    m_root = models_root or (Path(__file__).resolve().parents[2] / "data_cache" / "models")
    v3_root = m_root / "v3" if (m_root / "v3").is_dir() else m_root
    if conformer_ckpt_dir is None and v3_root.exists():
        hits = sorted(v3_root.rglob("conformer_s*_fold0*.pt"))
        if not hits and v3_root != m_root and m_root.exists():
            hits = sorted(m_root.rglob("conformer_s*_fold0*.pt"))
        if hits:
            conformer_ckpt_dir = hits[0].parent
    if v3_unified_ckpt_dir is None and v3_root.exists():
        hits = sorted(v3_root.rglob("v3_unified_s*_fold0*.pt"))
        if not hits and v3_root != m_root and m_root.exists():
            hits = sorted(m_root.rglob("v3_unified_s*_fold0*.pt"))
        if hits:
            v3_unified_ckpt_dir = hits[0].parent
    return conformer_ckpt_dir, v3_unified_ckpt_dir


@overload
def auto_discover_v2_paths(
    *,
    models_root: Path | None = None,
    go_ckpt_dir: Path | None = None,
    cm_ckpt_dir: Path | None = None,
    gru_ckpt_dir: Path | None = None,
) -> tuple[Path | None, Path | None, Path | None]: ...


@overload
def auto_discover_v2_paths(
    *,
    models_root: Path | None = None,
    go_ckpt_dir: Path | None = None,
    cm_ckpt_dir: Path | None = None,
    gru_ckpt_dir: Path | None = None,
    conformer_ckpt_dir: Path | None = None,
    v3_unified_ckpt_dir: Path | None = None,
    include_v3: bool = True,
) -> tuple[Path | None, Path | None, Path | None, Path | None, Path | None]: ...


def auto_discover_v2_paths(
    *,
    models_root: Path | None = None,
    go_ckpt_dir: Path | None = None,
    cm_ckpt_dir: Path | None = None,
    gru_ckpt_dir: Path | None = None,
    conformer_ckpt_dir: Path | None = None,
    v3_unified_ckpt_dir: Path | None = None,
    include_v3: bool = False,
) -> tuple[Path | None, ...]:
    """Locate optional V2 (and optionally V3) checkpoint directories under `data_cache/models/`."""
    m_root = models_root or (Path(__file__).resolve().parents[2] / "data_cache" / "models")
    if go_ckpt_dir is None and m_root.exists():
        hits = sorted(m_root.rglob("gammatone_onset_s*_fold0*.pt"))
        if hits:
            go_ckpt_dir = hits[0].parent
    if cm_ckpt_dir is None and m_root.exists():
        hits = sorted(m_root.rglob("crossmodal_mh_s*_fold0.pt"))
        if hits:
            cm_ckpt_dir = hits[0].parent
    if gru_ckpt_dir is None and m_root.exists():
        hits = sorted(m_root.rglob("gru_unified_s*_fold0.pt"))
        if not hits:
            hits = sorted(m_root.rglob("gru_sw_s*_fold0.pt"))
        if hits:
            gru_ckpt_dir = hits[0].parent
    if include_v3:
        conformer_ckpt_dir, v3_unified_ckpt_dir = auto_discover_v3_paths(
            models_root=m_root,
            conformer_ckpt_dir=conformer_ckpt_dir,
            v3_unified_ckpt_dir=v3_unified_ckpt_dir,
        )
        return go_ckpt_dir, cm_ckpt_dir, gru_ckpt_dir, conformer_ckpt_dir, v3_unified_ckpt_dir
    return go_ckpt_dir, cm_ckpt_dir, gru_ckpt_dir
