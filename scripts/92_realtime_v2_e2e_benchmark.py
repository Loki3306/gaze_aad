"""Real-Time End-to-End 2-Speaker Fast-Lock Benchmark: Baseline (`H1b + stage2_dynamic_core`) vs `v2`.

Evaluates the full raw-sensor streaming stack (500 Hz raw EEG, 16 kHz raw audio mix ->
Causal SepFormer, raw Tobii Gaze, raw 125 Hz IMU -> VQF6D) across N stratified `outer_test`
trials on both T4 GPUs in parallel:
  1. Prefetches raw MAESTRO trial files in parallel.
  2. Runs Causal `SepFormer` ONCE per trial on GPU and caches step outputs.
  3. Replays Baseline (`H1b + stage2_dynamic_core`) and New `v2` (`GammatoneOnset 3-seed +
     CrossModalDynamicAADNet 3-seed`) side-by-side on the exact same separated streams.
  4. Reports all real-time metrics: `hop_acc`, `first_boost_t_ms`, `seg_1s_gain_db`,
     `post_boost_gain_db`, `global_20s_gain_db`, `sep_p50_ms`, `aad_p50_ms`, `e2e_audio_p50_ms`.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import importlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.deployment.neural_separator import (
    CausalNeuralSeparatorConfig,
    CausalOverlapNeuralSeparator,
    make_speechbrain_sepformer_fn,
)
from src.deployment.v2_ensemble_loader import (
    CrossModalEnsemble as _CrossModalEnsemble,
    GammatoneOnsetEnsemble as _GammatoneOnsetEnsemble,
    SwitchGRUEnsemble as _SwitchGRUEnsemble,
    load_switch_gru_fold_models,
    load_v2_fold_models,
)

s68 = importlib.import_module("scripts.68_batch_raw_realtime_eval")
s71 = importlib.import_module("scripts.71_realtime_neural_aad_e2e")
s78 = importlib.import_module("scripts.78_two_speaker_lr_benchmark")
s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")


def make_row(tr: dict[str, Any], res: dict[str, Any], aad_ms_log: list[float]) -> dict[str, Any]:
    """Extract normalized real-time metrics row from `s71.run_realtime_neural_aad_e2e` summary."""
    sep_p50 = float(res["separator_step_ms_p50"])
    sep_p99 = float(res["separator_step_ms_p99"])
    e2e_aud = float(res["separator_algorithmic_latency_ms"]) + sep_p50 + 20.0
    return {
        "trial": f"{tr['subject_str']}/{tr['trial_str']}",
        "fold": int(tr["fold"]),
        "hop_acc_vs_target": float(res["hop_acc_vs_target"]),
        "first_boost_t_ms": res["first_boost_t_ms"],
        "seg_1s_gain_db": float(res["seg_si_sdr_gain_active_db"]),
        "si_sdr_gain_post_boost_db": float(res["si_sdr_gain_post_boost_db"]),
        "si_sdr_gain_global_20s_db": float(res["si_sdr_gain_active_db"]),
        "oracle_sep_gain_db": float(res["oracle_sep_gain_active_db"]),
        "sep_step_p50_ms": sep_p50,
        "sep_step_p99_ms": sep_p99,
        "separator_realtime_ok": bool(res.get("separator_realtime_ok", False)),
        "aad_step_p50_ms": float(np.percentile(aad_ms_log, 50)) if aad_ms_log else 0.0,
        "aad_step_p99_ms": float(np.percentile(aad_ms_log, 99)) if aad_ms_log else 0.0,
        "e2e_audio_p50_ms": e2e_aud,
    }


def _summarize_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def _mean(k: str) -> float:
        vals = [float(r[k]) for r in rows if r.get(k) is not None and np.isfinite(float(r[k]))]
        return float(np.mean(vals)) if vals else float("nan")

    return {
        "n_trials": len(rows),
        "n_boosted": sum(1 for r in rows if r.get("first_boost_t_ms") is not None),
        "hop_acc_mean": _mean("hop_acc_vs_target"),
        "first_boost_mean_ms": _mean("first_boost_t_ms"),
        "seg_1s_gain_mean_db": _mean("seg_1s_gain_db"),
        "post_boost_gain_mean_db": _mean("si_sdr_gain_post_boost_db"),
        "global_20s_gain_mean_db": _mean("si_sdr_gain_global_20s_db"),
        "sep_p50_mean_ms": _mean("sep_step_p50_ms"),
        "aad_p50_mean_ms": _mean("aad_step_p50_ms"),
        "aad_p99_mean_ms": _mean("aad_step_p99_ms"),
        "e2e_audio_p50_mean_ms": _mean("e2e_audio_p50_ms"),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Real-Time E2E 2-Speaker Benchmark: Baseline vs v2")
    p.add_argument("--hf-root", type=Path, default=Path("/kaggle/working/hf_maestro_raw_cache"))
    p.add_argument("--oof-npz", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--h1b-dir", type=Path, required=True)
    p.add_argument("--selector-dir", type=Path, required=True)
    p.add_argument("--go-ckpt-dir", type=Path, required=True)
    p.add_argument("--cm-ckpt-dir", type=Path, required=True)
    p.add_argument("--bocpd", action="store_true", help="Also benchmark Arm 1 (CausalBOCPDAttentionFilter)")
    p.add_argument("--gru-ckpt-dir", type=Path, default=None, help="Optional CausalSwitchGRUHead checkpoint dir (Arm 2)")
    p.add_argument("--n-trials", type=int, default=10)
    p.add_argument("--sep-step-sec", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "realtime_v2_e2e")
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    prev_th = torch.get_num_threads()
    torch.set_num_threads(1)

    try:
        cand_trials = s68.select_stratified_outer_trials(
            oof_npz=args.oof_npz, split_manifest=args.manifest, n_trials=int(args.n_trials) + 4, seed=int(args.seed)
        )
        from huggingface_hub import snapshot_download

        patterns: list[str] = ["metadata/audio_layout.json", "metadata/audio_manifest.json"]
        for tr in cand_trials:
            s_str, t_str = tr["subject_str"], tr["trial_str"]
            patterns.extend(
                [
                    f"data/eeg/subject={s_str}/trial={t_str}.parquet",
                    f"data/gaze/subject={s_str}/trial={t_str}.parquet",
                    f"data/imu/subject={s_str}/trial={t_str}.parquet",
                    f"media/timing/subject={s_str}/trial={t_str}.json",
                    f"media/audio/{t_str}/*.flac",
                ]
            )
        hf_root = Path(
            snapshot_download(
                repo_id="aspire-osu/maestro-eeg-dataset",
                repo_type="dataset",
                allow_patterns=patterns,
                local_dir=str(args.hf_root),
                max_workers=16,
                token=os.environ.get("HF_TOKEN") or None,
            )
        )

        # Load trials & filter to valid 2-speaker mixtures (exact s82 real_az pipeline)
        all_az = [-67.5, -22.5, 22.5, 67.5]
        picked: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for tr in cand_trials:
            if len(picked) >= int(args.n_trials):
                break
            try:
                base_td = s68._extract_raw_trial_from_hf(
                    hf_root=hf_root,
                    subj_str=tr["subject_str"],
                    trial_str=tr["trial_str"],
                    target_idx=tr["target_idx"],
                    duration_sec=30.0,
                )
                td = s78.prepare_2spk_lr_trial(base_td, drop_gaze=False)
                tgt = int(base_td.get("target_idx", 0))
                comp = next(i for i in range(base_td["aud_16khz"].shape[0]) if i != tgt)
                td["azimuths_deg"] = [all_az[i] for i in sorted([tgt, comp])]
                picked.append((tr, td))
            except Exception as exc:
                s80._log(f"[SKIP] {tr['subject_str']}/{tr['trial_str']}: {exc}")

        if not picked:
            raise RuntimeError("No valid trials loaded.")

        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]
        sep_cfg = CausalNeuralSeparatorConfig(
            n_sources=2, input_sr_hz=16000, model_sr_hz=8000, context_sec=1.6, step_sec=float(args.sep_step_sec)
        )
        sep_fns = {
            d: make_speechbrain_sepformer_fn(
                model_id="speechbrain/sepformer-libri2mix",
                savedir=str(args.out_dir / "sep_cache" / d.replace(":", "_")),
                device=d,
            )
            for d in devices
        }

        # 1. Pass 1: Run Baseline across GPUs while recording exact bit-accurate SepFormer steps
        n_tr = len(picked)
        recorded_steps: list[tuple[np.ndarray, ...] | None] = [None] * n_tr
        base_rows: list[dict[str, Any] | None] = [None] * n_tr
        sep_slots = [(d, None) for d in devices]

        def _base_and_record_job(i: int, dev_str: str, _: Any) -> None:
            tr, td = picked[i]
            fold = int(tr["fold"])
            t0 = time.perf_counter()
            if dev_str.startswith("cuda"):
                torch.cuda.set_device(torch.device(dev_str))
            ref_m, sel_m = s68._load_fold_models(fold=fold, h1b_ckpt_dir=args.h1b_dir, selector_ckpt_dir=args.selector_dir)
            rec = s80._RecordSepFn(sep_fns[dev_str])
            aad_ms_log: list[float] = []
            res = s71.run_realtime_neural_aad_e2e(
                ref_model=ref_m,
                selector=sel_m,
                separator=CausalOverlapNeuralSeparator(rec, sep_cfg),
                trial_data=td,
                out_dir=args.out_dir / "baseline_h1b" / f"{tr['subject_str']}_{tr['trial_str']}",
                n_sources=2,
                azimuths_deg=td["azimuths_deg"],
                device=dev_str,
                save_wav=False,
                window_sec=10.0,
                fast_lock_min_sec=1.5,
                on_hop_callback=lambda ev: aad_ms_log.append(float(ev.get("aad_hop_ms", 0.0))),
                data_label="BASELINE_H1B",
            )
            recorded_steps[i] = tuple(rec.steps)
            row = make_row(tr, res, aad_ms_log)
            base_rows[i] = row
            s80._log(
                f"Baseline+Sep {i+1:2d}/{n_tr} {tr['subject_str']}/{tr['trial_str']} ({dev_str}, {time.perf_counter()-t0:.1f}s) | "
                f"hop_acc={row['hop_acc_vs_target']:.3f} boost={row['first_boost_t_ms']} post={row['si_sdr_gain_post_boost_db']:+.2f}dB"
            )

        s80._log(f"Pass 1/2: Running Baseline + recording Causal SepFormer across {devices}...")
        s80._run_jobs_lockfree(n_tr, sep_slots, _base_and_record_job)
        del sep_fns

        # 2. Pass 2: Replay exact same separated streams across v2 (and optional Arm 1 bocpd / Arm 2 gru)
        replay_slots = [(d, torch.cuda.Stream(device=torch.device(d)) if d.startswith("cuda") else None) for d in devices]

        replay_arms: list[tuple[str, str, str, bool]] = [
            ("v2", "New v2 (Gam+Ons + CrossModal)", "hmm", False),
        ]
        if args.bocpd:
            replay_arms.append(("bocpd", "Arm 1 (BOCPD + CrossModal)   ", "bocpd", False))
        if args.gru_ckpt_dir is not None:
            replay_arms.append(("gru", "Arm 2 (CausalSwitchGRU)      ", "hmm", True))

        arm_rows: dict[str, list[dict[str, Any] | None]] = {
            arm_key: [None] * n_tr for arm_key, _, _, _ in replay_arms
        }

        for arm_key, arm_label, arm_filter_mode, use_gru in replay_arms:
            def _make_replay_job(ak: str, al: str, fm: str, ug: bool):
                def _replay_job(i: int, dev_str: str, stream_obj: Any) -> None:
                    tr, td = picked[i]
                    fold = int(tr["fold"])
                    t0 = time.perf_counter()
                    if dev_str.startswith("cuda"):
                        torch.cuda.set_device(torch.device(dev_str))
                    ref_m, sel_m = load_v2_fold_models(
                        fold=fold, go_ckpt_dir=args.go_ckpt_dir, cm_ckpt_dir=args.cm_ckpt_dir
                    )
                    gru_m = (
                        load_switch_gru_fold_models(fold=fold, gru_ckpt_dir=args.gru_ckpt_dir)
                        if ug and args.gru_ckpt_dir is not None
                        else None
                    )
                    steps = recorded_steps[i]
                    assert steps is not None
                    aad_ms_log: list[float] = []
                    use_cuda = dev_str.startswith("cuda")
                    s_ctx = torch.cuda.stream(stream_obj) if (use_cuda and stream_obj is not None) else nullcontext()
                    with s_ctx:
                        res = s71.run_realtime_neural_aad_e2e(
                            ref_model=ref_m,
                            selector=sel_m,
                            separator=CausalOverlapNeuralSeparator(s80._ReplaySepFn(steps), sep_cfg),
                            trial_data=td,
                            out_dir=args.out_dir / f"{ak}_crossmodal" / f"{tr['subject_str']}_{tr['trial_str']}",
                            n_sources=2,
                            azimuths_deg=td["azimuths_deg"],
                            device=dev_str,
                            save_wav=False,
                            window_sec=10.0,
                            fast_lock_min_sec=1.5,
                            on_hop_callback=lambda ev: aad_ms_log.append(float(ev.get("aad_hop_ms", 0.0))),
                            data_label=f"{ak.upper()}_CROSSMODAL",
                            filter_mode=fm,
                            switch_gru=gru_m,
                        )
                    if use_cuda and stream_obj is not None:
                        stream_obj.synchronize()
                    row = make_row(tr, res, aad_ms_log)
                    arm_rows[ak][i] = row
                    s80._log(
                        f"{al} {i+1:2d}/{n_tr} {tr['subject_str']}/{tr['trial_str']} ({dev_str}, {time.perf_counter()-t0:.1f}s) | "
                        f"hop_acc={row['hop_acc_vs_target']:.3f} boost={row['first_boost_t_ms']} post={row['si_sdr_gain_post_boost_db']:+.2f}dB"
                    )

                return _replay_job

            s80._log(f"Pass 2: Replaying {arm_key} across {len(replay_slots)} GPU stream slots...")
            s80._run_jobs_lockfree(n_tr, replay_slots, _make_replay_job(arm_key, arm_label, arm_filter_mode, use_gru))

        base_clean = [r for r in base_rows if r is not None]
        sum_base = _summarize_arm(base_clean)
        rep: dict[str, Any] = {
            "baseline": sum_base,
            "baseline_rows": base_clean,
        }
        print_arms: list[tuple[str, dict[str, Any]]] = [("Baseline (H1b + DynamicCore) ", sum_base)]
        for arm_key, arm_label, _, _ in replay_arms:
            clean = [r for r in arm_rows[arm_key] if r is not None]
            sm = _summarize_arm(clean)
            rep[arm_key] = sm
            rep[f"{arm_key}_rows"] = clean
            print_arms.append((arm_label, sm))
        rep["elapsed_sec"] = round(time.perf_counter() - t_all, 1)
        (args.out_dir / "realtime_v2_e2e_summary.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

        print(f"\n=== REAL-TIME E2E 2-SPEAKER BENCHMARK ({n_tr} TRIALS, RAW EEG+GAZE+IMU+AUDIO) ===")
        for name, sm in print_arms:
            print(
                f"{name} | boosted={sm['n_boosted']}/{sm['n_trials']} | hop_acc={sm['hop_acc_mean']:.4f} | "
                f"first_boost={sm['first_boost_mean_ms']:.0f}ms | seg_1s={sm['seg_1s_gain_mean_db']:+.2f}dB | "
                f"post_boost={sm['post_boost_gain_mean_db']:+.2f}dB | global={sm['global_20s_gain_mean_db']:+.2f}dB | "
                f"aad_p50={sm['aad_p50_mean_ms']:.1f}ms | e2e_aud={sm['e2e_audio_p50_mean_ms']:.1f}ms"
            )
    finally:
        torch.set_num_threads(prev_th)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
