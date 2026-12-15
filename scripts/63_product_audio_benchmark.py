"""Product Audio Enhancement & Oracle Benchmark (Stage 4/5).

Evaluates:
  1. Oracle-selection benchmark (isolates controller + audio-routing path).
  2. Model-driven audio enhancement (`full_spatial_fused`, `ea_fallback_no_doa`, etc.).
  3. SI-SDR, Target-to-Interference Ratio (TIR), separated fallback/safety telemetry,
     switching latency, audio processing latency, and clipping rate.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.deployment.audio_controller import (
    AudioControllerConfig,
    ConfidenceAwareAudioController,
    compute_si_sdr_db,
    compute_target_to_interference_ratio_db,
    make_audio_controller,
)

from src.deployment.audio_renderer import RendererConfig, StreamMixerRenderer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("product_audio_bench")


def benchmark_controller_on_predictions(
    probs_seq: np.ndarray,
    y_true: np.ndarray,
    *,
    n_candidates: int = 4,
    fs: int = 16000,
    hop_sec: float = 1.0,
    has_doa: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Simulate decoupled frame-level audio enhancement steered by `probs_seq`."""
    rng = np.random.default_rng(seed)
    ctrl = ConfidenceAwareAudioController(
        AudioControllerConfig(n_candidates=n_candidates, sample_rate_hz=fs)
    )
    frame_len = int(round(0.02 * fs))  # 20 ms audio frames
    frames_per_hop = max(1, int(round(hop_sec / 0.02)))

    si_sdr_raw_list: list[float] = []
    si_sdr_enh_list: list[float] = []
    tir_raw_list: list[float] = []
    tir_enh_list: list[float] = []
    max_peak = 0.0

    # Aggregate telemetry across all sessions
    agg_target_dbs: list[float] = []
    agg_comp_dbs: list[float] = []
    agg_low_conf = 0
    agg_updates = 0
    agg_switches = 0
    agg_transitions = 0
    agg_latencies: list[float] = []
    agg_audio_ms: list[float] = []
    agg_clip = 0
    agg_samp = 0
    agg_limiter_frames = 0
    agg_audio_frames = 0

    n_hops = len(probs_seq)
    for start in range(0, n_hops, 5):
        end = min(start + 5, n_hops)
        ctrl.reset(n_candidates)
        yt = int(y_true[start])

        total_samp = (end - start) * frames_per_hop * frame_len
        t = np.arange(total_samp, dtype=np.float64) / fs
        srcs = np.zeros((n_candidates, total_samp), dtype=np.float64)
        for k in range(n_candidates):
            f0 = 140.0 + k * 55.0
            env = 0.5 + 0.5 * np.sin(2.0 * np.pi * (2.5 + 0.4 * k) * t + k)
            srcs[k] = env * (0.25 * np.sin(2.0 * np.pi * f0 * t) + 0.08 * rng.normal(size=total_samp))

        enh_chunks = []
        raw_chunks = []
        tgt_enh_chunks = []
        int_enh_chunks = []
        cursor = 0
        for h_idx in range(start, end):
            ctrl.update_attention(probs_seq[h_idx], delta_t=hop_sec, has_doa=has_doa)
            for _ in range(frames_per_hop):
                fr = srcs[:, cursor:cursor + frame_len]
                # Capture per-stream gains actually applied by controller
                enh = ctrl.process_audio_frame(fr)
                gains_cur = np.array([ctrl.current_gains_by_id[k] for k in range(n_candidates)], dtype=np.float64)
                tgt_comp = (fr[yt] * gains_cur[yt]) / n_candidates
                int_comp = np.sum(np.delete(fr, yt, axis=0) * np.delete(gains_cur, yt)[:, None], axis=0) / n_candidates
                tgt_enh_chunks.append(tgt_comp)
                int_enh_chunks.append(int_comp)

                raw = np.mean(fr, axis=0)
                enh_chunks.append(enh)
                raw_chunks.append(raw)
                max_peak = max(max_peak, float(np.max(np.abs(enh))))
                cursor += frame_len

        enh_sig = np.concatenate(enh_chunks)
        raw_sig = np.concatenate(raw_chunks)
        tgt_sig = srcs[yt, :len(enh_sig)]
        int_raw_sig = np.mean(np.delete(srcs[:, :len(enh_sig)], yt, axis=0), axis=0) * (n_candidates - 1) / n_candidates
        tgt_raw_sig = tgt_sig / n_candidates

        si_sdr_raw_list.append(compute_si_sdr_db(raw_sig, tgt_sig))
        si_sdr_enh_list.append(compute_si_sdr_db(enh_sig, tgt_sig))
        tir_raw_list.append(compute_target_to_interference_ratio_db(tgt_raw_sig, int_raw_sig))
        tir_enh_list.append(
            compute_target_to_interference_ratio_db(
                np.concatenate(tgt_enh_chunks),
                np.concatenate(int_enh_chunks),
            )
        )

        agg_target_dbs.extend(ctrl.applied_target_gains_db)
        agg_comp_dbs.extend(ctrl.applied_competitor_gains_db)
        agg_low_conf += ctrl.n_low_conf_neutral
        agg_updates += ctrl.n_updates
        agg_switches += ctrl.source_switch_count
        agg_transitions += ctrl.gain_transition_count
        agg_latencies.extend(ctrl.switching_latencies)
        agg_audio_ms.extend(ctrl.audio_processing_times_ms)
        agg_clip += ctrl.n_clipped_samples
        agg_samp += ctrl.n_total_samples
        agg_limiter_frames += ctrl.n_safety_limiter_frames
        agg_audio_frames += ctrl.n_audio_frames

    raw_m = float(np.mean(si_sdr_raw_list))
    enh_m = float(np.mean(si_sdr_enh_list))
    tir_raw_m = float(np.mean(tir_raw_list))
    tir_enh_m = float(np.mean(tir_enh_list))
    lats = np.asarray(agg_latencies, dtype=np.float64)

    return {
        "n_sessions": len(si_sdr_enh_list),
        "si_sdr_raw_db": raw_m,
        "si_sdr_enhanced_db": enh_m,
        "si_sdr_gain_db": enh_m - raw_m,
        "tir_raw_db": tir_raw_m,
        "tir_enhanced_db": tir_enh_m,
        "tir_gain_db": tir_enh_m - tir_raw_m,
        "max_output_peak": max_peak,
        "safety_peak_limit": float(ctrl.cfg.safety_peak),
        "low_confidence_neutral_frac": float(agg_low_conf / max(agg_updates, 1)),
        "no_doa_fallback_frac": 0.0 if has_doa else 1.0,
        "invalid_sensor_fallback_frac": 0.0,
        "safety_limiter_activation_frac": float(agg_limiter_frames / max(agg_audio_frames, 1)),
        "clipping_rate": float(agg_clip / max(agg_samp, 1)),
        "mean_target_gain_db": float(np.mean(agg_target_dbs)) if agg_target_dbs else 0.0,
        "mean_competitor_gain_db": float(np.mean(agg_comp_dbs)) if agg_comp_dbs else 0.0,
        "source_switch_count": int(agg_switches),
        "gain_transition_count": int(agg_transitions),
        "mean_switching_latency": float(np.mean(lats)) if len(lats) else 0.0,
        "p95_switching_latency": float(np.percentile(lats, 95.0)) if len(lats) else 0.0,
        "mean_audio_processing_ms": float(np.mean(agg_audio_ms)) if agg_audio_ms else 0.0,
    }



# ---------------------------------------------------------------------------
# Dynamic-K_t episodes: Controllers A/B/C on 4-speaker mixtures (Topology A)
# ---------------------------------------------------------------------------
CONTROLLER_MODES = ("A_conf", "B_heintz", "C_hybrid")
SYNTHETIC_LABEL = "SYNTHETIC_CI_SMOKE_ONLY_NOT_REAL_AUDIO"
REAL_LABEL = "maestro_flac_4speaker_oracle_selection_or_noisy_probs"
FS = 16000


def make_episodes(n_hops: int = 12) -> dict[str, dict[str, Any]]:
    """Per-hop active source sets and attended source (indices into 4 streams)."""
    h = n_hops
    third = h // 3
    half = h // 2
    return {
        "static_k4": {"active": [[0, 1, 2, 3]] * h, "target": [0] * h},
        "arrival": {
            "active": [[0, 1] if i < third else ([0, 1, 2] if i < 2 * third else [0, 1, 2, 3]) for i in range(h)],
            "target": [0] * h,
        },
        "removal": {
            "active": [[0, 1, 2, 3] if i < third else ([0, 1, 2] if i < 2 * third else [0, 2]) for i in range(h)],
            "target": [0] * h,
        },
        "switch": {"active": [[0, 1, 2, 3]] * h, "target": [0 if i < half else 1 for i in range(h)]},
    }


def make_probs(
    active: Sequence[int], target: int, *, kind: str, rng: np.random.Generator
) -> np.ndarray:
    """Oracle (0.97 on target) or noisy-model probabilities over the active set."""
    k = len(active)
    ti = list(active).index(target)
    if kind == "oracle":
        p = np.full(k, 0.03 / max(k - 1, 1))
        p[ti] = 0.97
        return p if k > 1 else np.ones(1)
    z = rng.normal(0.0, 0.5, size=k)
    z[ti] += 1.2
    e = np.exp(z - z.max())
    return e / e.sum()


def run_episode(
    streams: np.ndarray,
    episode: dict[str, Any],
    mode: str,
    *,
    prob_kind: str,
    hop_sec: float = 1.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Run one controller on one K_t episode; metrics vs the attended stream."""
    rng = np.random.default_rng(seed)
    n_hops = len(episode["active"])
    frame_len = int(round(0.02 * FS))
    fph = int(round(hop_sec / 0.02))
    cfg = AudioControllerConfig(n_candidates=streams.shape[0], sample_rate_hz=FS)
    ctrl = make_audio_controller(mode, cfg)
    ctrl.reset(streams.shape[0])
    rcfg = RendererConfig(sample_rate_hz=FS, safety_peak=cfg.safety_peak, mix_reference_k=cfg.mix_reference_k)
    rend = StreamMixerRenderer(rcfg)
    raw_rend = StreamMixerRenderer(rcfg)
    k_ref = float(rcfg.mix_reference_k)

    enh, raw, tgt_c, int_c, tgt_ref = [], [], [], [], []
    ids_ok = True
    nan_free = True
    cursor = 0
    for h in range(n_hops):
        act = list(episode["active"][h])
        tgt = int(episode["target"][h])
        sids = [f"spk{i}" for i in act]
        p = make_probs(act, tgt, kind=prob_kind, rng=rng)
        info = ctrl.update_attention(p, delta_t=hop_sec, source_ids=sids)
        ids_ok &= set(ctrl.ema_by_id) == set(sids)
        ids_ok &= ctrl.active_source_id is None or ctrl.active_source_id in sids
        for _ in range(fph):
            sl = slice(cursor, cursor + frame_len)
            chunk = {f"spk{i}": streams[i, sl] for i in act}
            y = rend.render(chunk, ctrl.target_gains_by_id)
            y_raw = raw_rend.render(chunk, {s: 1.0 for s in chunk})
            nan_free &= bool(np.all(np.isfinite(y)))
            g = rend.current_gains_by_id
            tname = f"spk{tgt}"
            tgt_c.append(g[tname] * streams[tgt, sl] / k_ref)
            others = [s for s in chunk if s != tname]
            int_c.append(
                sum((g[s] * chunk[s] / k_ref for s in others), np.zeros(frame_len)) if others else np.zeros(frame_len)
            )
            enh.append(y)
            raw.append(y_raw)
            tgt_ref.append(streams[tgt, sl])
            cursor += frame_len
    enh_s, raw_s, ref_s = np.concatenate(enh), np.concatenate(raw), np.concatenate(tgt_ref)
    tgt_u = ref_s / k_ref
    # unity-gain interference = raw mix - target component (limiter-free approximation)
    raw_int = (raw_s - tgt_u)
    tel = ctrl.get_telemetry()
    rt = rend.get_telemetry()
    return {
        "si_sdr_raw_db": compute_si_sdr_db(raw_s, ref_s),
        "si_sdr_enhanced_db": compute_si_sdr_db(enh_s, ref_s),
        "si_sdr_gain_db": compute_si_sdr_db(enh_s, ref_s) - compute_si_sdr_db(raw_s, ref_s),
        "tir_raw_db": compute_target_to_interference_ratio_db(tgt_u, raw_int),
        "tir_enhanced_db": compute_target_to_interference_ratio_db(np.concatenate(tgt_c), np.concatenate(int_c)),
        "max_output_peak": rt["max_output_peak"],
        "clipping_rate": rt["clipping_rate"],
        "safety_limiter_activation_frac": rt["safety_limiter_activation_frac"],
        "mean_audio_processing_ms": rt["mean_audio_processing_ms"],
        "source_switch_count": tel["source_switch_count"],
        "gain_transition_count": tel["gain_transition_count"],
        "mean_switching_latency": tel["mean_switching_latency"],
        "no_stale_ids": bool(ids_ok),
        "finite_output": bool(nan_free),
    }


def run_dynamic_benchmark(streams: np.ndarray, *, seed: int = 0, n_hops: int = 12) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for ep_name, ep in make_episodes(n_hops).items():
        out[ep_name] = {}
        for prob_kind in ("oracle", "noisy_model"):
            out[ep_name][prob_kind] = {
                mode: run_episode(streams, ep, mode, prob_kind=prob_kind, seed=seed) for mode in CONTROLLER_MODES
            }
    return out


def _fit_rms(x: np.ndarray, rms: float = 0.1) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x * (rms / max(float(np.sqrt(np.mean(x ** 2))), 1e-8))


def synthetic_streams(n_samples: int, seed: int = 42) -> np.ndarray:
    """Harmonic+noise stand-ins. SYNTHETIC: for CI smoke only, never real audio."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples) / FS
    out = np.zeros((4, n_samples))
    for k in range(4):
        env = 0.5 + 0.5 * np.sin(2.0 * np.pi * (2.5 + 0.4 * k) * t + k)
        out[k] = _fit_rms(env * (0.25 * np.sin(2 * np.pi * (140 + 55 * k) * t) + 0.08 * rng.normal(size=n_samples)))
    return out


def load_real_streams(
    flac_paths: Sequence[Path], n_samples: int, offset_sec: float = 5.0
) -> np.ndarray:
    """Load 4 MAESTRO clean per-speaker .flac tracks -> (4, n_samples) at 16 kHz, RMS-matched."""
    import soundfile as sf
    from math import gcd
    from scipy.signal import resample_poly

    if len(flac_paths) < 4:
        raise ValueError(f"Need >= 4 .flac speaker tracks, got {len(flac_paths)}")
    rows = []
    for pth in list(flac_paths)[:4]:
        wav, sr = sf.read(str(pth), dtype="float64", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != FS:
            g = gcd(int(sr), FS)
            wav = resample_poly(wav, FS // g, int(sr) // g)
        start = int(offset_sec * FS)
        seg = wav[start:start + n_samples]
        if len(seg) < n_samples:
            raise ValueError(f"{pth} too short for {n_samples} samples at offset {offset_sec}s")
        rows.append(_fit_rms(seg))
    return np.stack(rows)


def resolve_flacs(args: argparse.Namespace) -> list[Path]:
    if args.flac_dir is not None:
        files = sorted(Path(args.flac_dir).glob("*.flac"))
        if len(files) < 4:
            raise SystemExit(f"--flac-dir needs >= 4 .flac files, found {len(files)}")
        return files[:4]
    if args.trial_id:
        from src.data.audio_loader import load_trial_audio_files
        from src.data.dataset_access import fetch_json_file
        from src.data.hf_streaming import DEFAULT_REPO_ID, download_hf_file, get_default_cache_dir

        cdir = get_default_cache_dir(None)
        manifest = fetch_json_file("metadata/audio_manifest.json", repo_id=DEFAULT_REPO_ID, cache_dir=cdir)
        spk = sorted(manifest[args.trial_id].items(), key=lambda kv: int(kv[0]))[:4]
        return [
            Path(download_hf_file(f"media/audio/{args.trial_id}/{fn}", repo_id=DEFAULT_REPO_ID, cache_dir=cdir))
            for _, fn in spk
        ]
    raise SystemExit("Provide --flac-dir or --trial-id for real-audio mode, or --synthetic-smoke.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Product Audio Enhancement & Oracle Benchmark")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "product_benchmark")
    parser.add_argument("--oof-npz", type=Path, default=None, help="Legacy static-K4 OOF-probability benchmark")
    parser.add_argument("--synthetic-smoke", action="store_true", help="SYNTHETIC CI smoke only; not real audio")
    parser.add_argument("--flac-dir", type=Path, default=None, help="Dir with >=4 MAESTRO clean speaker .flac files")
    parser.add_argument("--trial-id", type=str, default=None, help="MAESTRO trial id (downloads 4 speaker flacs via HF)")
    parser.add_argument("--n-hops", type=int, default=12)
    parser.add_argument("--offset-sec", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    res: dict[str, Any]
    if args.oof_npz is not None and not args.synthetic_smoke:
        with np.load(args.oof_npz, allow_pickle=False) as z:
            y = z["y_all"].astype(np.int64)
            oracle_p = np.full((len(y), 4), 0.01, dtype=np.float64)
            oracle_p[np.arange(len(y)), y] = 0.97
            res = {
                "data_source": "oof_npz_probs_with_synthetic_audio",
                "oracle_selection": benchmark_controller_on_predictions(oracle_p, y),
            }
            for key, doa_flag in (
                ("probs_ea_only", False),
                ("probs_ea_gaze", True),
                ("probs_full", True),
                ("probs_ea_fallback", False),
            ):
                if key in z.files:
                    res[key] = benchmark_controller_on_predictions(z[key].astype(np.float64), y, has_doa=doa_flag)
    else:
        n_samples = int(args.n_hops * FS)
        if args.synthetic_smoke:
            streams = synthetic_streams(n_samples, args.seed)
            label = SYNTHETIC_LABEL
        else:
            streams = load_real_streams(resolve_flacs(args), n_samples, args.offset_sec)
            label = REAL_LABEL
        res = {
            "data_source": label,
            "note": (
                "SYNTHETIC CI SMOKE: validates plumbing only; numbers are NOT audio-quality evidence."
                if args.synthetic_smoke
                else "Topology A on clean separated MAESTRO tracks; oracle/noisy probabilities, "
                "no real DOA estimator, no beamforming; mix_reference_k fixed."
            ),
            "controllers": list(CONTROLLER_MODES),
            "episodes": run_dynamic_benchmark(streams, seed=args.seed, n_hops=args.n_hops),
        }

    (args.out_dir / "product_audio_benchmark_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    logger.info("Product audio benchmark complete (%s)", res.get("data_source"))


if __name__ == "__main__":
    main()
