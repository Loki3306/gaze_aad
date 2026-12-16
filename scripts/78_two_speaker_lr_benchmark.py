"""Benchmark 2-Speaker Left/Right (-45 deg vs +45 deg) presentation setup.

Evaluates all 4 combinations on real MAESTRO outer_test_20 trials (or --synthetic-smoke):
  1. CPU 2-Mic MVDR+IPD (`scripts/70`) WITH Gaze (EEG + Gaze + IMU)
  2. CPU 2-Mic MVDR+IPD (`scripts/70`) WITHOUT Gaze (EEG + IMU only, gaze_valid=False)
  3. Neural SepFormer (`scripts/71`) WITH Gaze (EEG + Gaze + IMU)
  4. Neural SepFormer (`scripts/71`) WITHOUT Gaze (EEG + IMU only, gaze_valid=False)

Note: In `scripts/70`, candidate tracks are ordered by sorted GCC-PHAT azimuths, so
setting `azimuths_deg = [-45.0, +45.0]` ensures `src_0 == Left (-45 deg)` and
`src_1 == Right (+45 deg)`, matching `target_idx` in `{0, 1}`.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT := REPO_ROOT))

from src.deployment.neural_separator import (
    CausalNeuralSeparatorConfig,
    CausalOverlapNeuralSeparator,
    make_speechbrain_sepformer_fn,
)

s67 = importlib.import_module("scripts.67_dynamic_aad_raw_realtime_e2e")
s68 = importlib.import_module("scripts.68_batch_raw_realtime_eval")
s70 = importlib.import_module("scripts.70_step1b_2mic_beamformer_e2e")
s71 = importlib.import_module("scripts.71_realtime_neural_aad_e2e")


def prepare_2spk_lr_trial(trial_data: dict[str, Any], *, drop_gaze: bool = False) -> dict[str, Any]:
    """Slice a 4-speaker trial down to [target, 1st_competitor] at Left/Right."""
    td = copy.deepcopy(trial_data)
    tgt = int(td.get("target_idx", 0))
    comp = next(i for i in range(td["aud_16khz"].shape[0]) if i != tgt)
    order = sorted([tgt, comp])
    td["aud_16khz"] = np.asarray(td["aud_16khz"][order], dtype=np.float32)
    td["target_idx"] = order.index(tgt)
    if drop_gaze:
        td["gaze_valid"] = np.zeros_like(td["gaze_valid"], dtype=bool)
    return td


def _mvdr_hop_acc(out_dir: Path, target_idx: int) -> float:
    """Read `metrics.csv` or `events.jsonl`? Use `s70` summary? Compute from `hop_timeline` via s70 wrapper."""
    # `s70` writes MELT files in `out_dir`, or we can inspect `events.jsonl` if present.
    # For clean exactness without modifying `s70`, we use `s70.run_step1b_2mic_e2e` return + events.
    return float("nan")


def run_benchmark(
    *,
    trials_data: list[tuple[str, Any, Any, dict[str, Any]]],
    sep_fn: Any | None,
    out_dir: Path,
    device: str = "cpu",
    save_wav: bool = False,
) -> dict[str, Any]:
    """Run 2-speaker Left/Right benchmark across MVDR (CPU) and optional SepFormer."""
    out_dir.mkdir(parents=True, exist_ok=True)
    azs = [-45.0, 45.0]
    rows: list[dict[str, Any]] = []

    for label, ref_m, sel_m, base_td in trials_data:
        for gaze_mode, drop_gaze in [("eeg_gaze_imu", False), ("eeg_imu_only", True)]:
            td = prepare_2spk_lr_trial(base_td, drop_gaze=drop_gaze)
            mvdr_dir = out_dir / f"{label}_mvdr_{gaze_mode}"
            res_mvdr = s70.run_step1b_2mic_e2e(
                ref_model=ref_m,
                selector=sel_m,
                trial_data=td,
                azimuths_deg=azs,
                out_dir=mvdr_dir,
                device=device,
                save_wav=save_wav,
                data_label=f"LR_2SPK_MVDR_{gaze_mode.upper()}",
            )
            row: dict[str, Any] = {
                "trial": label,
                "gaze_mode": gaze_mode,
                "target_idx": int(td["target_idx"]),
                "mvdr_hop_acc": float(res_mvdr.get("hop_acc_vs_target", float("nan"))),
                "mvdr_si_sdr_gain_db": float(res_mvdr["si_sdr_gain_active_db"]),
                "mvdr_cb_p99_ms": float(res_mvdr["cb_p99_ms"]),
                "mvdr_doa_est": res_mvdr["final_gcc_phat_azimuths_deg"],
            }

            if sep_fn is not None:
                sep = CausalOverlapNeuralSeparator(
                    sep_fn,
                    CausalNeuralSeparatorConfig(
                        n_sources=2, input_sr_hz=16000, model_sr_hz=8000, context_sec=1.6, step_sec=0.25
                    ),
                )
                sep_dir = out_dir / f"{label}_sepformer_{gaze_mode}"
                res_sep = s71.run_realtime_neural_aad_e2e(
                    ref_model=ref_m,
                    selector=sel_m,
                    separator=sep,
                    trial_data=td,
                    out_dir=sep_dir,
                    n_sources=2,
                    azimuths_deg=azs,
                    device=device,
                    save_wav=save_wav,
                    data_label=f"LR_2SPK_SEPFORMER_{gaze_mode.upper()}",
                )
                row.update(
                    {
                        "sep_hop_acc": float(res_sep["hop_acc_vs_target"]),
                        "sep_seg_1s_db": float(res_sep["seg_si_sdr_gain_active_db"]),
                        "sep_post_boost_db": float(res_sep["si_sdr_gain_post_boost_db"]),
                        "sep_oracle_db": float(res_sep["oracle_sep_gain_active_db"]),
                        "sep_p99_ms": float(res_sep["separator_step_ms_p99"]),
                    }
                )
            rows.append(row)

    summary_by_mode: dict[str, Any] = {}
    for gm in ("eeg_gaze_imu", "eeg_imu_only"):
        sub = [r for r in rows if r["gaze_mode"] == gm]
        agg = {
            "n_trials": len(sub),
            "mvdr_hop_acc_mean": float(np.nanmean([r["mvdr_hop_acc"] for r in sub])),
            "mvdr_si_sdr_gain_mean_db": float(np.nanmean([r["mvdr_si_sdr_gain_db"] for r in sub])),
            "mvdr_cb_p99_max_ms": float(np.nanmax([r["mvdr_cb_p99_ms"] for r in sub])),
        }
        if sep_fn is not None:
            agg.update(
                {
                    "sep_hop_acc_mean": float(np.nanmean([r["sep_hop_acc"] for r in sub])),
                    "sep_seg_1s_mean_db": float(np.nanmean([r["sep_seg_1s_db"] for r in sub])),
                    "sep_post_boost_mean_db": float(np.nanmean([r["sep_post_boost_db"] for r in sub])),
                    "sep_oracle_mean_db": float(np.nanmean([r["sep_oracle_db"] for r in sub])),
                    "sep_p99_max_ms": float(np.nanmax([r["sep_p99_ms"] for r in sub])),
                }
            )
        summary_by_mode[gm] = agg

    report = {"summary_by_mode": summary_by_mode, "rows": rows}
    (out_dir / "lr_2spk_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="2-Speaker Left/Right (-45/+45 deg) presentation benchmark.")
    ap.add_argument("--synthetic-smoke", action="store_true")
    ap.add_argument("--n-trials", type=int, default=10)
    ap.add_argument("--skip-sepformer", action="store_true", help="Benchmark CPU MVDR+IPD only (Pi 5 mode)")
    ap.add_argument("--save-wav", action="store_true")
    ap.add_argument("--hf-root", type=Path, default=Path("/kaggle/working/hf_maestro_raw_cache"))
    ap.add_argument(
        "--oof-npz",
        type=Path,
        default=Path("/kaggle/input/datasets/lowk1ee/stage3-6-confirmatory-freeze-bundle/stage3_6_confirmatory_freeze/stage3_6_oof_predictions.npz"),
    )
    ap.add_argument("--split-manifest", type=Path, default=None)
    ap.add_argument("--h1b-dir", type=Path, default=None)
    ap.add_argument("--selector-dir", type=Path, default=None)
    ap.add_argument("--sep-dir", type=Path, default=Path("/kaggle/working/sb_2spk"))
    ap.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/lr_2spk_benchmark"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    if args.synthetic_smoke:
        import torch
        from src.models.dynamic_candidate_aad import DynamicCandidateAADNet
        from src.models.ref_c_aad import RefCAADModel

        torch.manual_seed(7)
        ref_m = RefCAADModel(n_eeg_ch=6, n_segments=1, audio_n_bands=8, direction="centred").eval()
        sel_m = DynamicCandidateAADNet(rel_dim=16, use_imu_encoder=True, use_rel_tcn=True, rel_seq_ch=8).eval()
        td = s67._make_synthetic_raw_trial(duration_sec=13.0, target_idx=0, seed=7)
        trials_data = [("SYNTH_0", ref_m, sel_m, td)]
        sep_fn = None if args.skip_sepformer else (lambda x: np.stack([0.65 * x, 0.35 * x], axis=0))
        rep = run_benchmark(
            trials_data=trials_data,
            sep_fn=sep_fn,
            out_dir=args.out_dir,
            device="cpu",
            save_wav=args.save_wav,
        )
        print(json.dumps(rep["summary_by_mode"], indent=2))
        return 0

    if args.h1b_dir is None or args.selector_dir is None:
        raise SystemExit("--h1b-dir and --selector-dir are required for real MAESTRO evaluation.")

    import os
    from huggingface_hub import snapshot_download

    manifest_p = args.split_manifest or (args.h1b_dir.parent.parent / "split_manifest_52_12_16_20.json")
    if not manifest_p.exists():
        raise SystemExit(f"Could not find split_manifest_52_12_16_20.json at {manifest_p}")

    # Request extra candidates in case any trial is missing a modality parquet on HF
    cand_trials = s68.select_stratified_outer_trials(
        oof_npz=args.oof_npz,
        split_manifest=manifest_p,
        n_trials=int(args.n_trials) + 10,
        seed=42,
    )
    patterns: list[str] = []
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

    fold_models: dict[int, tuple[Any, Any]] = {}
    trials_data = []
    for tr in cand_trials:
        if len(trials_data) >= int(args.n_trials):
            break
        fold = int(tr["fold"])
        if fold not in fold_models:
            fold_models[fold] = s68._load_fold_models(
                fold=fold, h1b_ckpt_dir=args.h1b_dir, selector_ckpt_dir=args.selector_dir
            )
        ref_m, sel_m = fold_models[fold]
        try:
            td = s68._extract_raw_trial_from_hf(
                hf_root=hf_root,
                subj_str=tr["subject_str"],
                trial_str=tr["trial_str"],
                target_idx=int(tr["target_idx"]),
                duration_sec=30.0,
            )
        except FileNotFoundError:
            continue
        trials_data.append((f"{tr['subject_str']}_{tr['trial_str']}", ref_m, sel_m, td))

    sep_fn = None
    if not args.skip_sepformer:
        sb_dev = "cuda:0" if args.device == "cuda" else args.device
        sep_fn = make_speechbrain_sepformer_fn(
            model_id="speechbrain/sepformer-libri2mix",
            savedir=str(args.sep_dir),
            device=sb_dev,
        )

    rep = run_benchmark(
        trials_data=trials_data,
        sep_fn=sep_fn,
        out_dir=args.out_dir,
        device=args.device,
        save_wav=args.save_wav,
    )
    print(json.dumps(rep["summary_by_mode"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
