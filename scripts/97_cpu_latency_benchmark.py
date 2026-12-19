"""CPU latency benchmark: eager 4-candidate vs fast_cpu 2-candidate over 20 hops.

Uses `data_cache/models/v2/` checkpoints if present, else falls back to synthetic
models. Reports p50/p95 latency (ms), speedup, and max |d_logit| numerical parity.
"""

from __future__ import annotations

import statistics
import time
from pathlib import Path
import sys

# Ensure repo root is on sys.path when invoked as `python scripts/97_cpu_latency_benchmark.py`
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch

from src.data.imu_sequence_builder import FAST_CHANNELS, SLOW_CHANNELS
from src.deployment.fast_cpu_inference import (
    compile_fast_cpu_crossmodal,
    compile_fast_cpu_gammatone,
    compile_fast_cpu_switch_gru,
)
from src.deployment.v2_ensemble_loader import (
    CrossModalEnsemble,
    GammatoneOnsetEnsemble,
    SwitchGRUEnsemble,
    auto_discover_v2_paths,
    load_switch_gru_fold_models,
    load_v2_fold_models,
)
from src.models.causal_switch_gru import CausalSwitchGRUHead
from src.models.cross_modal_dynamic_aad import CrossModalDynamicAADNet
from src.models.gammatone_onset_aad import GammatoneOnsetAADNet


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _load_models() -> tuple[GammatoneOnsetEnsemble, CrossModalEnsemble, SwitchGRUEnsemble, str]:
    v2_root = _ROOT / "data_cache" / "models" / "v2"
    go_dir, cm_dir, gru_dir = auto_discover_v2_paths(models_root=v2_root)
    source = "synthetic"
    if go_dir is not None and cm_dir is not None:
        go_ens, cm_ens = load_v2_fold_models(fold=0, go_ckpt_dir=go_dir, cm_ckpt_dir=cm_dir)
        source = f"v2_checkpoints({go_dir.parent.name})"
    else:
        go_ens = GammatoneOnsetEnsemble([GammatoneOnsetAADNet().eval() for _ in range(3)])
        cm_ens = CrossModalEnsemble([CrossModalDynamicAADNet(use_switch_head=True).eval() for _ in range(3)])

    if gru_dir is not None:
        gru_ens = load_switch_gru_fold_models(fold=0, gru_ckpt_dir=gru_dir)
    else:
        gru_ens = SwitchGRUEnsemble([CausalSwitchGRUHead().eval() for _ in range(3)])
    return go_ens, cm_ens, gru_ens, source


def _make_hop_inputs(n_cand: int, *, rel_dim: int, rs_ch: int, im_ch: int, seed: int) -> dict[str, object]:
    g = torch.Generator().manual_seed(seed)
    eeg = torch.randn(1, 640, 6, generator=g)
    audio = [torch.randn(1, 640, 8, generator=g) for _ in range(n_cand)]
    rf = torch.randn(1, n_cand, rel_dim, generator=g)
    rf[:, :, 11:14] = 0.85
    rff = torch.randn(1, n_cand, rel_dim, generator=g)
    rff[:, :, 11:14] = 0.85
    return {
        "eeg": eeg,
        "audio": audio,
        "rel_feats": rf,
        "rel_feats_fast": rff,
        "rel_seq": torch.randn(1, n_cand, rs_ch, 160, generator=g),
        "imu_rel_seq": torch.randn(1, n_cand, im_ch, 160, generator=g),
        "imu_slow": torch.randn(1, 160, len(SLOW_CHANNELS), generator=g),
        "imu_fast": torch.randn(1, 64, len(FAST_CHANNELS), generator=g),
        "has_imu": torch.ones(1, dtype=torch.bool),
    }


@torch.no_grad()
def _run_hop(go_mod, cm_mod, gru_mod, hop: dict[str, object], h_prev: torch.Tensor | None) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    s_full, s_mh = go_mod.forward_multihorizon_coupling(hop["eeg"], hop["audio"], horizons_64hz=(128, 320, 640))
    cm_out = cm_mod(
        rel_feats=hop["rel_feats"],
        ea_logits=s_full,
        rel_seq=hop["rel_seq"],
        imu_rel_seq=hop["imu_rel_seq"],
        imu_slow=hop["imu_slow"],
        imu_fast=hop["imu_fast"],
        has_imu=hop["has_imu"],
        ea_logits_mh=s_mh,
        rel_feats_fast=hop["rel_feats_fast"],
    )
    rf = hop["rel_feats"]
    rff = hop["rel_feats_fast"]
    x_gru = torch.stack(
        [
            s_mh[:, :, 0],
            s_mh[:, :, 1],
            s_full,
            rff[:, :, 0],
            rf[:, :, 0],
            rff[:, :, 5],
            rf[:, :, 11],
            rf[:, :, 12],
            rf[:, :, 13],
        ],
        dim=-1,
    )
    gru_out, h_next = gru_mod.step(x_gru, h_prev=h_prev)
    return {"go": s_full, "cm": cm_out["logits"], "gru": gru_out["logits"]}, h_next


def main() -> None:
    torch.set_num_threads(2)
    go_eager, cm_eager, gru_eager, source = _load_models()
    fast_go = compile_fast_cpu_gammatone(go_eager)
    fast_cm = compile_fast_cpu_crossmodal(cm_eager)
    fast_gru = compile_fast_cpu_switch_gru(gru_eager)

    rs_ch, im_ch = fast_cm._infer_seq_channels()
    rel_dim = fast_cm.rel_dim

    n_hops = 20
    hops_4 = [_make_hop_inputs(4, rel_dim=rel_dim, rs_ch=rs_ch, im_ch=im_ch, seed=100 + i) for i in range(n_hops)]
    hops_2 = [_make_hop_inputs(2, rel_dim=rel_dim, rs_ch=rs_ch, im_ch=im_ch, seed=200 + i) for i in range(n_hops)]

    # Warmup
    h_w = None
    for i in range(3):
        _, h_w = _run_hop(go_eager, cm_eager, gru_eager, hops_4[i], h_w)
    h_w = None
    for i in range(3):
        _, h_w = _run_hop(fast_go, fast_cm, fast_gru, hops_2[i], h_w)

    # Benchmark eager 4-cand
    eager_times_ms: list[float] = []
    h_e = None
    for hop in hops_4:
        t0 = time.perf_counter()
        _, h_e = _run_hop(go_eager, cm_eager, gru_eager, hop, h_e)
        eager_times_ms.append((time.perf_counter() - t0) * 1000.0)

    # Benchmark fast_cpu 2-cand
    fast_times_ms: list[float] = []
    h_f = None
    for hop in hops_2:
        t0 = time.perf_counter()
        _, h_f = _run_hop(fast_go, fast_cm, fast_gru, hop, h_f)
        fast_times_ms.append((time.perf_counter() - t0) * 1000.0)

    # End-to-end parity check on matching 2-cand and 4-cand hops
    max_d_logit = 0.0
    for hop_set in (hops_2[:2], hops_4[:2]):
        he, hf = None, None
        for hop in hop_set:
            oe, he = _run_hop(go_eager, cm_eager, gru_eager, hop, he)
            of, hf = _run_hop(fast_go, fast_cm, fast_gru, hop, hf)
            for k in ("go", "cm", "gru"):
                max_d_logit = max(max_d_logit, float((of[k] - oe[k]).abs().max().item()))

    e_p50 = statistics.median(eager_times_ms)
    e_p95 = _percentile(eager_times_ms, 95.0)
    f_p50 = statistics.median(fast_times_ms)
    f_p95 = _percentile(fast_times_ms, 95.0)
    speedup = e_p50 / max(f_p50, 1e-6)

    print(f"Source: {source}")
    print(f"JIT active: go={fast_go.is_traced}, cm={fast_cm.is_traced}, gru={fast_gru.is_traced}")
    print(f"Eager 4-cand  (20 hops): p50={e_p50:.2f} ms, p95={e_p95:.2f} ms")
    print(f"FastCPU 2-cand(20 hops): p50={f_p50:.2f} ms, p95={f_p95:.2f} ms")
    print(f"Speedup (p50): {speedup:.2f}x")
    print(f"max |d_logit|: {max_d_logit:.3e}")


if __name__ == "__main__":
    main()
