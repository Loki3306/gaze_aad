"""Shared V2 ensemble wrappers & checkpoint loaders (`GammatoneOnset`, `CrossModal`, `SwitchGRU`).

Used by offline/online benchmarks (`scripts/92`, `scripts/93`) and the live
MAESTRO replay engine (`src/deployment/maestro_live_runner.py`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.causal_switch_gru import CausalSwitchGRUHead
from src.models.cross_modal_dynamic_aad import CrossModalDynamicAADNet
from src.models.gammatone_onset_aad import GammatoneOnsetAADNet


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


def auto_discover_v2_paths(
    *,
    models_root: Path | None = None,
    go_ckpt_dir: Path | None = None,
    cm_ckpt_dir: Path | None = None,
    gru_ckpt_dir: Path | None = None,
) -> tuple[Path | None, Path | None, Path | None]:
    """Locate optional V2 checkpoint directories under `data_cache/models/` if omitted."""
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
    return go_ckpt_dir, cm_ckpt_dir, gru_ckpt_dir
