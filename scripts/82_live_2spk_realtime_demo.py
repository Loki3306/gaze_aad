"""Live 1.0x Real-Time 2-Speaker Neural AAD Telemetry Runner.

Streams a 2-speaker trial (real MAESTRO or synthetic smoke) at 20 ms tick cadence,
printing live hop-by-hop latency, DOA, posterior probabilities, margin, certainty,
and gain-controller telemetry every 0.5 s, then saving output WAVs and JSON summary.
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

s67 = importlib.import_module("scripts.67_dynamic_aad_raw_realtime_e2e")
s68 = importlib.import_module("scripts.68_batch_raw_realtime_eval")
s71 = importlib.import_module("scripts.71_realtime_neural_aad_e2e")
s78 = importlib.import_module("scripts.78_two_speaker_lr_benchmark")
from src.deployment.neural_separator import (
    CausalNeuralSeparatorConfig,
    CausalOverlapNeuralSeparator,
    make_speechbrain_sepformer_fn,
)
from src.models.dynamic_candidate_aad import DynamicCandidateAADNet
from src.models.ref_c_aad import RefCAADModel


def make_live_telemetry_printer() -> Any:
    """Return a hop callback that prints live real-time latency and AAD metrics."""
    header_printed = {"done": False}

    def _on_hop(ev: dict[str, Any]) -> None:
        if not header_printed["done"]:
            print(
                f"{'t_strm':>6s} | {'t_wall':>6s} | {'phase':>6s} | "
                f"{'sep_ms':>6s} | {'eeg+aud+gi':>12s} | {'ref+sel':>9s} | {'e2e_aud':>7s} | "
                f"{'est_az':>13s} | {'s_ea':>13s} | {'aG':>4s} | {'probs':>11s} | {'margin':>6s} | {'gains_dB':>13s}",
                flush=True,
            )
            print("-" * 150, flush=True)
            header_printed["done"] = True

        phase = "ACTIVE" if ev["warmed_up"] else "WARMUP"
        az_s = str(ev["est_azs"]) if ev["est_azs"] is not None else "[-]"
        probs = ev.get("probs") or []
        p_s = f"[{probs[0]:.2f},{probs[1]:.2f}]" if len(probs) >= 2 else "[ - , - ]"
        sea = ev.get("s_ea") or []
        sea_s = f"[{sea[0]:+5.2f},{sea[1]:+5.2f}]" if len(sea) >= 2 else "[  -  ,  -  ]"
        ag = ev.get("alpha_gaze") or []
        ag_s = f"{max(ag):.2f}" if ag else " - "
        g = ev.get("gains_db") or {}
        g_s = f"[{g.get('sep_0', 0.0):+5.1f},{g.get('sep_1', 0.0):+5.1f}]"
        dsp_s = f"{ev.get('eeg_dsp_ms',0.0):3.0f}+{ev.get('aud_dsp_ms',0.0):3.0f}+{ev.get('gi_dsp_ms',0.0):2.0f}"
        nn_s = f"{ev.get('ref_ms',0.0):4.1f}+{ev.get('sel_ms',0.0):3.1f}"
        e2e_aud = float(ev["algo_buf_ms"]) + float(ev["sep_last_ms"]) + 20.0
        print(
            f"{ev['t_sec']:5.1f}s | {ev['wall_sec']:5.2f}s | {phase:>6s} | "
            f"{ev['sep_last_ms']:5.1f}  | {dsp_s:>12s} | {nn_s:>9s} | {e2e_aud:6.1f}  | "
            f"{az_s:>13s} | {sea_s:>13s} | {ag_s:>4s} | {p_s:>11s} | {ev['margin']:6.3f} | {g_s:>13s}",
            flush=True,
        )

    return _on_hop


def run_live_demo(
    *,
    ref_model: RefCAADModel,
    selector: DynamicCandidateAADNet,
    separator: CausalOverlapNeuralSeparator,
    trial_data: dict[str, Any],
    azimuths_deg: list[float],
    out_dir: Path,
    device: str = "cpu",
    pace_realtime: bool = True,
    save_wav: bool = True,
    data_label: str = "LIVE_2SPK_REALTIME",
    window_sec: float = 10.0,
    fast_lock_min_sec: float | None = None,
    gain_profile: str = "sharp",
    quiet_hops: bool = False,
) -> dict[str, Any]:
    """Execute one 2-speaker live streaming trial with real-time hop telemetry."""
    ctrl_overrides = None
    if gain_profile == "sharp":
        ctrl_overrides = {
            "tau_sec": 0.75,
            "moderate_margin": 0.12,
            "high_margin": 0.22,
            "moderate_certainty": 0.04,
            "high_certainty": 0.12,
            "moderate_target_gain_db": 2.5,
            "moderate_competitor_gain_db": -14.0,
            "high_target_gain_db": 3.0,
            "high_competitor_gain_db": -24.0,
            "competitor_floor_db": -24.0,
        }
    t_wall_start = time.perf_counter()
    summary = s71.run_realtime_neural_aad_e2e(
        ref_model=ref_model,
        selector=selector,
        separator=separator,
        trial_data=trial_data,
        out_dir=out_dir,
        n_sources=2,
        azimuths_deg=azimuths_deg,
        hop_sec=0.5,
        frame_ms=20.0,
        equal_rms=True,
        align_sensors_to_separator=True,
        device=device,
        save_wav=save_wav,
        data_label=data_label,
        pace_realtime=pace_realtime,
        on_hop_callback=None if quiet_hops else make_live_telemetry_printer(),
        window_sec=window_sec,
        fast_lock_min_sec=fast_lock_min_sec,
        controller_cfg_overrides=ctrl_overrides,
    )
    summary["total_wall_sec"] = float(time.perf_counter() - t_wall_start)
    summary["e2e_audio_p50_ms"] = float(summary["separator_algorithmic_latency_ms"]) + float(summary["separator_step_ms_p50"]) + 20.0
    summary["e2e_audio_p99_ms"] = float(summary["separator_algorithmic_latency_ms"]) + float(summary["separator_step_ms_p99"]) + 20.0
    (out_dir / "telemetry_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Live 1.0x real-time 2-speaker AAD + SepFormer demo.")
    p.add_argument("--synthetic-smoke", action="store_true")
    p.add_argument("--hf-root", type=Path, default=None)
    p.add_argument("--h1b-dir", type=Path, default=None)
    p.add_argument("--selector-dir", type=Path, default=None)
    p.add_argument("--oof-npz", type=Path, default=None)
    p.add_argument("--split-manifest", type=Path, default=None)
    p.add_argument("--sep-dir", type=Path, default=ROOT / "outputs" / "sepformer_cache")
    p.add_argument("--sep-model", type=str, default="speechbrain/sepformer-libri2mix", help="HuggingFace SpeechBrain SepFormer model ID (e.g. speechbrain/sepformer-whamr16k).")
    p.add_argument("--sep-context-sec", type=float, default=None, help="Separator context window in seconds (default: 1.0 for 16kHz, 1.6 for 8kHz).")
    p.add_argument("--trial-id", type=str, default="S02/eval_007")
    p.add_argument("--mode", choices=["lr_45", "real_az"], default="lr_45")
    p.add_argument("--drop-gaze", action="store_true")
    p.add_argument("--duration-sec", type=float, default=30.0)
    p.add_argument("--window-sec", type=float, default=10.0)
    p.add_argument("--fast-lock-sec", type=float, default=None, help="Enable Gaze+IMU fast-lock starting at this many seconds, growing EEG to --window-sec.")
    p.add_argument("--gain-profile", choices=["default", "sharp"], default="sharp", help="Controller gain profile: sharp (+6/-24 dB) or default (+5.5/-16 dB).")
    p.add_argument("--window-sweep", type=str, default="", help="Comma-separated window lengths in seconds, e.g. 1,2,5,7,10")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-pace", action="store_true", help="Run as fast as possible without 1.0x wall-clock sleep.")
    p.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "live_2spk_demo")
    args = p.parse_args(argv)

    if args.synthetic_smoke:
        ref = RefCAADModel(n_eeg_ch=6, n_segments=1, audio_n_bands=8, direction="centred").eval()
        sel = DynamicCandidateAADNet(rel_dim=14, use_imu_encoder=True).eval()
        sep = CausalOverlapNeuralSeparator(
            lambda x: np.stack([x * 0.7, x * 0.3], axis=0),
            CausalNeuralSeparatorConfig(n_sources=2, input_sr_hz=16000, model_sr_hz=16000, context_sec=1.0, step_sec=0.25),
        )
        td = s67._make_synthetic_raw_trial(duration_sec=args.duration_sec, target_idx=0, seed=42)
        summary = run_live_demo(
            ref_model=ref,
            selector=sel,
            separator=sep,
            trial_data=td,
            azimuths_deg=[-45.0, 45.0],
            out_dir=args.out_dir,
            device="cpu",
            pace_realtime=not args.no_pace,
            save_wav=False,
            data_label="SYNTHETIC_LIVE_2SPK_DEMO",
            window_sec=args.window_sec,
            fast_lock_min_sec=args.fast_lock_sec,
            gain_profile=args.gain_profile,
        )
    else:
        if not (args.hf_root and args.h1b_dir and args.selector_dir and args.oof_npz):
            raise SystemExit("Provide --hf-root, --h1b-dir, --selector-dir, --oof-npz (or use --synthetic-smoke).")
        manifest = args.split_manifest or (args.oof_npz.parent / "split_manifest_52_12_16_20.json")
        trials = s68.select_stratified_outer_trials(oof_npz=args.oof_npz, split_manifest=manifest, n_trials=100)
        subj_str, trial_str = args.trial_id.split("/", 1)
        tr = next((t for t in trials if t["subject_str"] == subj_str and t["trial_str"] == trial_str), trials[0])
        ref_m, sel_m = s68._load_fold_models(fold=tr["fold"], h1b_ckpt_dir=args.h1b_dir, selector_ckpt_dir=args.selector_dir)
        base_td = s68._extract_raw_trial_from_hf(
            hf_root=args.hf_root,
            subj_str=tr["subject_str"],
            trial_str=tr["trial_str"],
            target_idx=tr["target_idx"],
            duration_sec=args.duration_sec,
        )
        td = s78.prepare_2spk_lr_trial(base_td, drop_gaze=bool(args.drop_gaze))
        if args.mode == "lr_45":
            azs = [-45.0, 45.0]
        else:
            all_az = [-67.5, -22.5, 22.5, 67.5]
            tgt = int(base_td.get("target_idx", 0))
            comp = next(i for i in range(base_td["aud_16khz"].shape[0]) if i != tgt)
            azs = [all_az[i] for i in sorted([tgt, comp])]

        is_16k = "16k" in args.sep_model.lower()
        model_sr = 16000 if is_16k else 8000
        ctx_sec = float(args.sep_context_sec) if args.sep_context_sec is not None else (1.0 if is_16k else 1.6)
        model_cache_dir = args.sep_dir / args.sep_model.replace("/", "__")
        sep_fn = make_speechbrain_sepformer_fn(model_id=args.sep_model, savedir=str(model_cache_dir), device=args.device)
        sep = CausalOverlapNeuralSeparator(
            sep_fn,
            CausalNeuralSeparatorConfig(n_sources=2, input_sr_hz=16000, model_sr_hz=model_sr, context_sec=ctx_sec, step_sec=0.25),
        )
        print(f"=== LIVE 2-SPEAKER REAL-TIME RUN: {tr['subject_str']}/{tr['trial_str']} | mode={args.mode} az={azs} | device={args.device} ===", flush=True)
        if args.window_sweep.strip():
            win_list = [float(x.strip()) for x in args.window_sweep.split(",") if x.strip()]
            sweep_rows: list[dict[str, Any]] = []
            print(f"\n{'win_s':>5s} | {'hops':>4s} | {'hop_acc':>7s} | {'first_boost':>11s} | {'seg_1s':>8s} | {'post_boost':>10s} | {'global':>8s} | {'aad_note'}", flush=True)
            print("-" * 88, flush=True)
            for ws in win_list:
                sep.reset()
                s_out = args.out_dir / f"win_{ws:g}s"
                s_res = run_live_demo(
                    ref_model=ref_m,
                    selector=sel_m,
                    separator=sep,
                    trial_data=td,
                    azimuths_deg=azs,
                    out_dir=s_out,
                    device=args.device,
                    pace_realtime=False,
                    save_wav=True,
                    data_label=f"LIVE_2SPK_{args.mode.upper()}_W{ws:g}S",
                    window_sec=ws,
                    quiet_hops=True,
                )
                fb = f"{s_res['first_boost_t_ms']/1000.0:5.2f}s" if s_res["first_boost_t_ms"] is not None else "   none"
                note = "RF=63 eats 62/64 smp (EEG=0)" if ws <= 1.05 else "ok"
                print(
                    f"{ws:5.2f} | {s_res['n_active_hops']:4d} | {s_res['hop_acc_vs_target']:7.3f} | {fb:>11s} | "
                    f"{s_res['seg_si_sdr_gain_active_db']:+6.2f}dB | {s_res['si_sdr_gain_post_boost_db']:+8.2f}dB | "
                    f"{s_res['si_sdr_gain_active_db']:+6.2f}dB | {note}",
                    flush=True,
                )
                sweep_rows.append({"window_sec": ws, **{k: s_res[k] for k in ("n_active_hops", "hop_acc_vs_target", "first_boost_t_ms", "seg_si_sdr_gain_active_db", "si_sdr_gain_post_boost_db", "si_sdr_gain_active_db")}})
            (args.out_dir / "window_sweep_summary.json").write_text(json.dumps(sweep_rows, indent=2), encoding="utf-8")
            return 0

        summary = run_live_demo(
            ref_model=ref_m,
            selector=sel_m,
            separator=sep,
            trial_data=td,
            azimuths_deg=azs,
            out_dir=args.out_dir,
            device=args.device,
            pace_realtime=not args.no_pace,
            save_wav=True,
            data_label=f"LIVE_2SPK_{args.mode.upper()}",
            window_sec=args.window_sec,
            fast_lock_min_sec=args.fast_lock_sec,
            gain_profile=args.gain_profile,
        )

    print("\n=== FINAL REAL-TIME SUMMARY ===", flush=True)
    print(json.dumps({
        "trial": args.trial_id if not args.synthetic_smoke else "synthetic",
        "true_sep_idx": summary["true_sep_idx"],
        "hop_acc_vs_target": round(float(summary["hop_acc_vs_target"]), 4),
        "first_boost_t_ms": summary["first_boost_t_ms"],
        "seg_1s_gain_db": round(float(summary["seg_si_sdr_gain_active_db"]), 2),
        "post_boost_gain_db": round(float(summary["si_sdr_gain_post_boost_db"]), 2),
        "global_20s_gain_db": round(float(summary["si_sdr_gain_active_db"]), 2),
        "oracle_sep_gain_db": round(float(summary["oracle_sep_gain_active_db"]), 2),
        "sep_step_p50_ms": round(float(summary["separator_step_ms_p50"]), 2),
        "sep_step_p99_ms": round(float(summary["separator_step_ms_p99"]), 2),
        "e2e_audio_p50_ms": round(float(summary["e2e_audio_p50_ms"]), 2),
        "sep_frame_p99_ms": round(float(summary["sep_frame_p99_ms"]), 2),
        "total_wall_sec": round(float(summary["total_wall_sec"]), 2),
        "out_dir": str(args.out_dir),
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
