"""Adversarial cheat-detection audit for the 2-speaker Left/Right benchmark.

Tests whether `eeg_imu_only` (79.25% hop_acc, +4.10 dB) is genuine EEG+IMU
attention decoding or an artifact/leakage by running:
  1. Per-trial breakdown (target_idx balance, per-trial hop_acc & SI-SDR)
  2. Zero-EEG control (eeg_500hz = 0 -> must collapse to ~50% chance)
  3. Mismatched-EEG control (EEG from next trial -> must collapse to ~50% chance)
  4. Zero-IMU control (eeg-only without IMU)
  5. Swapped L/R azimuths ([+45, -45] instead of [-45, +45]) -> checks side bias
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import importlib
import json
from pathlib import Path
import sys
import threading
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.deployment.neural_separator import (
    CausalNeuralSeparatorConfig,
    CausalOverlapNeuralSeparator,
    make_speechbrain_sepformer_fn,
)

s67 = importlib.import_module("scripts.67_dynamic_aad_raw_realtime_e2e")
s68 = importlib.import_module("scripts.68_batch_raw_realtime_eval")
s71 = importlib.import_module("scripts.71_realtime_neural_aad_e2e")
s78 = importlib.import_module("scripts.78_two_speaker_lr_benchmark")


class _StepCachedSepFn:
    """Caches exact deterministic SepFormer step outputs for identical audio inputs."""

    def __init__(self, inner_fn: Any) -> None:
        self.inner_fn = inner_fn
        self._cache: list[np.ndarray] = []
        self._step = 0
        self._recording = True

    def start_replay(self) -> None:
        self._step = 0
        self._recording = False

    def __call__(self, x_1d: np.ndarray) -> np.ndarray:
        if self._recording:
            out = self.inner_fn(x_1d)
            self._cache.append(out.copy())
            return out
        idx = self._step
        self._step += 1
        return self._cache[idx]


def run_adversarial_audit(
    *,
    trials_data: list[tuple[str, Any, Any, dict[str, Any]]],
    sep_fn: Any,
    out_dir: Path,
    device: str = "cpu",
    sep_fns_by_device: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(trials_data)
    conditions = [
        ("baseline_eeg_imu_only", [-45.0, 45.0], "normal"),
        ("control_zero_eeg", [-45.0, 45.0], "zero_eeg"),
        ("control_mismatched_eeg", [-45.0, 45.0], "mismatch_eeg"),
        ("control_zero_imu", [-45.0, 45.0], "zero_imu"),
        ("control_swapped_lr_az", [45.0, -45.0], "normal"),
    ]

    # Parallelize across all available GPUs (each trial runs all 5 conditions, reusing cached SepFormer!)
    dev_list = list(sep_fns_by_device.keys()) if sep_fns_by_device else [device]
    n_workers = max(1, len(dev_list))
    dev_locks = {d: threading.Lock() for d in dev_list}
    rows_by_cond: dict[str, list[dict[str, Any]]] = {c[0]: [None] * n for c in conditions}  # type: ignore[list-item]

    def _run_trial(idx: int) -> None:
        label, ref_m, sel_m, base_td = trials_data[idx]
        w_dev = dev_list[idx % n_workers]
        w_sep_fn = sep_fns_by_device[w_dev] if sep_fns_by_device else sep_fn
        # Deepcopy models onto worker device so parallel GPUs never contend
        with dev_locks[w_dev]:
            local_ref = copy.deepcopy(ref_m)
            local_sel = copy.deepcopy(sel_m)
        sep_cache: dict[tuple[float, ...], _StepCachedSepFn] = {}

        for cond_name, azs, perturb in conditions:
            td = s78.prepare_2spk_lr_trial(base_td, drop_gaze=True)
            if perturb == "zero_eeg":
                td["eeg_500hz"] = np.zeros_like(td["eeg_500hz"])
            elif perturb == "mismatch_eeg":
                donor_td = trials_data[(idx + 1) % n][3]
                donor_eeg = np.asarray(donor_td["eeg_500hz"], dtype=np.float32)
                m = min(len(td["eeg_500hz"]), len(donor_eeg))
                td["eeg_500hz"] = copy.deepcopy(donor_eeg[:m])
                if n == 1:
                    td["eeg_500hz"] = td["eeg_500hz"][::-1].copy()
            elif perturb == "zero_imu":
                td["imu_acc"] = np.zeros_like(td["imu_acc"])
                td["imu_gyro"] = np.zeros_like(td["imu_gyro"])

            az_key = tuple(azs)
            if az_key not in sep_cache:
                cached_fn = _StepCachedSepFn(w_sep_fn)
                sep_cache[az_key] = cached_fn
            else:
                cached_fn = sep_cache[az_key]
                cached_fn.start_replay()

            sep = CausalOverlapNeuralSeparator(
                cached_fn,
                CausalNeuralSeparatorConfig(
                    n_sources=2, input_sr_hz=16000, model_sr_hz=8000, context_sec=1.6, step_sec=0.25
                ),
            )
            with dev_locks[w_dev]:
                res = s71.run_realtime_neural_aad_e2e(
                    ref_model=local_ref,
                    selector=local_sel,
                    separator=sep,
                    trial_data=td,
                    out_dir=out_dir / cond_name / label,
                    n_sources=2,
                    azimuths_deg=azs,
                    device=w_dev,
                    save_wav=False,
                    data_label=cond_name.upper(),
                )
            rows_by_cond[cond_name][idx] = {
                "trial": label,
                "target_idx": int(td["target_idx"]),
                "true_sep_idx": int(res["true_sep_idx"]),
                "hop_acc": float(res["hop_acc_vs_target"]),
                "seg_1s_db": float(res["seg_si_sdr_gain_active_db"]),
                "post_boost_db": float(res["si_sdr_gain_post_boost_db"]),
                "oracle_db": float(res["oracle_sep_gain_active_db"]),
            }

    if n_workers > 1 and n > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            list(pool.map(_run_trial, range(n)))
    else:
        for i in range(n):
            _run_trial(i)

    results: dict[str, Any] = {}
    for cond_name, _, _ in conditions:
        rows = rows_by_cond[cond_name]
        accs = [r["hop_acc"] for r in rows]
        pbs = [r["post_boost_db"] for r in rows if np.isfinite(r["post_boost_db"])]
        results[cond_name] = {
            "n_trials": len(rows),
            "hop_acc_mean": float(np.nanmean(accs)),
            "hop_acc_median": float(np.nanmedian(accs)),
            "hop_acc_min": float(np.nanmin(accs)),
            "hop_acc_max": float(np.nanmax(accs)),
            "post_boost_mean_db": float(np.mean(pbs)) if pbs else float("nan"),
            "seg_1s_mean_db": float(np.nanmean([r["seg_1s_db"] for r in rows])),
            "rows": rows,
        }

    (out_dir / "audit_report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Adversarial cheat-detection audit for 2-speaker L/R AAD.")
    ap.add_argument("--synthetic-smoke", action="store_true")
    ap.add_argument("--n-trials", type=int, default=10)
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
    ap.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/lr_2spk_audit"))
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
        rep = run_adversarial_audit(
            trials_data=[("SYNTH_0", ref_m, sel_m, td)],
            sep_fn=lambda x: np.stack([0.65 * x, 0.35 * x], axis=0),
            out_dir=args.out_dir,
            device="cpu",
        )
        summary = {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in rep.items()}
        print(json.dumps(summary, indent=2))
        return 0

    if args.h1b_dir is None or args.selector_dir is None:
        raise SystemExit("--h1b-dir and --selector-dir are required.")

    import os
    from huggingface_hub import snapshot_download

    manifest_p = args.split_manifest or (args.h1b_dir.parent.parent / "split_manifest_52_12_16_20.json")
    cand_trials = s68.select_stratified_outer_trials(
        oof_npz=args.oof_npz, split_manifest=manifest_p, n_trials=int(args.n_trials) + 10, seed=42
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

    import torch

    n_gpus = torch.cuda.device_count() if args.device.startswith("cuda") and torch.cuda.is_available() else 0
    if n_gpus >= 2:
        sep_fns_by_device = {
            f"cuda:{g}": make_speechbrain_sepformer_fn(
                model_id="speechbrain/sepformer-libri2mix", savedir=str(args.sep_dir), device=f"cuda:{g}"
            )
            for g in range(n_gpus)
        }
        sep_fn = sep_fns_by_device["cuda:0"]
        print(f"Using {n_gpus} GPUs in parallel: {list(sep_fns_by_device.keys())}")
    else:
        sb_dev = "cuda:0" if args.device == "cuda" else args.device
        sep_fn = make_speechbrain_sepformer_fn(
            model_id="speechbrain/sepformer-libri2mix", savedir=str(args.sep_dir), device=sb_dev
        )
        sep_fns_by_device = None
    rep = run_adversarial_audit(
        trials_data=trials_data,
        sep_fn=sep_fn,
        out_dir=args.out_dir,
        device=args.device,
        sep_fns_by_device=sep_fns_by_device,
    )
    print("\n=== ADVERSARIAL AUDIT SUMMARY ===")
    for k, v in rep.items():
        print(
            f"{k:24s} | acc_mean={v['hop_acc_mean']:.3f} (med={v['hop_acc_median']:.3f}, "
            f"min={v['hop_acc_min']:.3f}, max={v['hop_acc_max']:.3f}) | "
            f"post_boost={v['post_boost_mean_db']:+.2f} dB"
        )
    print("\n=== PER-TRIAL BASELINE (eeg_imu_only) ===")
    for r in rep["baseline_eeg_imu_only"]["rows"]:
        print(
            f"  {r['trial']:14s} | tgt={r['target_idx']} sep={r['true_sep_idx']} | "
            f"hop_acc={r['hop_acc']:.3f} | seg_1s={r['seg_1s_db']:+.2f} dB | "
            f"post_boost={r['post_boost_db']:+.2f} dB | oracle={r['oracle_db']:+.2f} dB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
