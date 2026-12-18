"""Real-Time Dynamic Attention Switch Benchmark: Baseline (`H1b + stage2_dynamic_core`) vs `v2`.

Evaluates causal 2-speaker dynamic attention switching (speaker 0 -> speaker 1 at `t_switch_sec`)
across stratified `outer_test` MAESTRO trial pairs (or a fast CPU `--synthetic-smoke` trial):
  1. Pass 1: Runs Baseline (`H1b + stage2_dynamic_core`) with `s80._RecordSepFn` (Causal SepFormer
     or dummy separator in smoke mode) and records bit-accurate separator outputs.
  2. Pass 2: Replays the exact same separated streams through New `v2` (`GammatoneOnset 3-seed +
     CrossModalDynamicAADNet 3-seed` via `s92.load_v2_fold_models`) with `s80._ReplaySepFn`.
  3. Collects hop events via `on_hop_callback` in `s71.run_realtime_neural_aad_e2e` and calls
     `compute_switch_metrics(...)` to report `pre_switch_hop_acc`, `post_switch_hop_acc`,
     `switch_detect_latency_ms`, `switch_reboost_latency_ms`, `pre_switch_si_sdr_gain_db`,
     `post_switch_si_sdr_gain_db`, and `aad_p50_ms`.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import copy
from contextlib import nullcontext
import importlib
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.deployment.attention_switch_sim import (
    build_spliced_switch_trial,
    compute_switch_metrics,
    infer_pre_post_target_speakers,
    make_synthetic_switch_trial,
)
from src.deployment.neural_separator import (
    CausalNeuralSeparatorConfig,
    CausalOverlapNeuralSeparator,
    make_speechbrain_sepformer_fn,
)
from src.models.causal_switch_gru import CausalSwitchGRUHead
from src.models.cross_modal_dynamic_aad import CrossModalDynamicAADNet
from src.models.dynamic_candidate_aad import DynamicCandidateAADNet
from src.models.gammatone_onset_aad import GammatoneOnsetAADNet

s68 = importlib.import_module("scripts.68_batch_raw_realtime_eval")
s71 = importlib.import_module("scripts.71_realtime_neural_aad_e2e")
s78 = importlib.import_module("scripts.78_two_speaker_lr_benchmark")
s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")
s92 = importlib.import_module("scripts.92_realtime_v2_e2e_benchmark")

_MAESTRO_AZIMUTHS = (-67.5, -22.5, 22.5, 67.5)
_VALID_ARMS = ("baseline", "v2", "bocpd", "gru")
_ARM_LABELS = {
    "baseline": "Baseline (H1b + DynamicCore) ",
    "v2": "Steady v2 (HMM + CrossModal) ",
    "bocpd": "Arm 1 (BOCPD + CrossModal)   ",
    "gru": "Arm 2 (CausalSwitchGRU)      ",
}


def _resolve_arms(arms_arg: str | None, gru_ckpt_dir: Path | None) -> list[str]:
    if arms_arg is None or not str(arms_arg).strip():
        arms = ["baseline", "v2", "bocpd"]
        if gru_ckpt_dir is not None:
            arms.append("gru")
        return arms
    out: list[str] = []
    for tok in str(arms_arg).split(","):
        name = tok.strip().lower()
        if not name:
            continue
        if name not in _VALID_ARMS:
            raise SystemExit(f"Unknown arm {name!r}; valid arms are: {', '.join(_VALID_ARMS)}")
        if name not in out:
            out.append(name)
    if not out:
        raise SystemExit("At least one arm must be selected via --arms.")
    return out


def _print_switch_table(title: str, arm_summaries: list[tuple[str, dict[str, Any]]]) -> None:
    print(f"\n=== {title} ===")
    for name, sm in arm_summaries:
        print(
            f"{name} | det={sm['n_switch_detected']}/{sm['n_trials']} | "
            f"pre_acc={sm['pre_switch_hop_acc']} | post_acc={sm['post_switch_hop_acc']} | "
            f"det_lat={sm['switch_detect_latency_ms']}ms | reboost_lat={sm['switch_reboost_latency_ms']}ms | "
            f"pre_sdr={sm['pre_switch_si_sdr_gain_db']}dB | post_sdr={sm['post_switch_si_sdr_gain_db']}dB | "
            f"aad_p50={sm['aad_p50_ms']}ms"
        )


def _finite_or_none(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _normalize_role_trial(td: dict[str, Any], desired_target_idx: int) -> tuple[dict[str, Any], float]:
    """Ensure `td['aud_16khz']` places the attended speaker at `desired_target_idx`."""
    out = copy.deepcopy(td)
    cur_tgt = int(out.get("target_idx", 0))
    azs = list(out.get("azimuths_deg", [-45.0, 45.0]))
    tgt_az = float(azs[cur_tgt])
    if cur_tgt != int(desired_target_idx):
        out["aud_16khz"] = np.asarray(out["aud_16khz"][[1, 0]], dtype=np.float32)
        out["target_idx"] = int(desired_target_idx)
        out["azimuths_deg"] = [float(azs[1]), float(azs[0])]
    return out, tgt_az


def _pair_outer_trials(
    loaded: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    n_pairs: int,
    t_switch_sec: float,
    crossfade_ms: float,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Pair loaded 2-speaker `outer_test` trials into `(trial_a, trial_b)` switch trials."""
    by_fold: dict[int, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for tr, td in loaded:
        by_fold.setdefault(int(tr["fold"]), []).append((tr, td))

    raw_pairs: list[tuple[tuple[dict[str, Any], dict[str, Any]], tuple[dict[str, Any], dict[str, Any]]]] = []
    leftovers: list[tuple[dict[str, Any], dict[str, Any]]] = []

    for fold_items in by_fold.values():
        used = [False] * len(fold_items)
        for i in range(len(fold_items)):
            if used[i]:
                continue
            tr_a, td_a = fold_items[i]
            az_a = float(td_a["azimuths_deg"][int(td_a["target_idx"])])
            best_j = -1
            for j in range(i + 1, len(fold_items)):
                if used[j]:
                    continue
                _, td_b = fold_items[j]
                az_b = float(td_b["azimuths_deg"][int(td_b["target_idx"])])
                if best_j < 0:
                    best_j = j
                if abs(az_a - az_b) >= 45.0:
                    best_j = j
                    break
            if best_j >= 0:
                used[i] = True
                used[best_j] = True
                raw_pairs.append((fold_items[i], fold_items[best_j]))
        for i, item in enumerate(fold_items):
            if not used[i]:
                leftovers.append(item)

    for i in range(0, len(leftovers) - 1, 2):
        raw_pairs.append((leftovers[i], leftovers[i + 1]))

    switch_trials: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for (tr_a, td_a), (tr_b, td_b) in raw_pairs[:n_pairs]:
        td_a_pre, az_pre = _normalize_role_trial(td_a, 0)
        td_b_post, az_post = _normalize_role_trial(td_b, 1)
        sw_td = build_spliced_switch_trial(
            td_a_pre,
            td_b_post,
            t_switch_sec=float(t_switch_sec),
            crossfade_ms=float(crossfade_ms),
        )
        if abs(az_pre - az_post) < 1e-3:
            az_post = -az_pre if abs(az_pre) > 1e-3 else 45.0
        sw_td["azimuths_deg"] = [float(az_pre), float(az_post)]
        meta = {
            "pair_id": f"{tr_a['subject_str']}_{tr_a['trial_str']}__to__{tr_b['subject_str']}_{tr_b['trial_str']}",
            "fold": int(tr_a["fold"]),
            "post_fold": int(tr_b["fold"]),
            "azimuths_deg": sw_td["azimuths_deg"],
        }
        switch_trials.append((meta, sw_td))
    return switch_trials


def _evaluate_switch_run(
    *,
    meta: dict[str, Any],
    td: dict[str, Any],
    res: dict[str, Any],
    hop_events: list[dict[str, Any]],
    run_out_dir: Path,
    t_switch_sec: float,
) -> dict[str, Any]:
    """Compute switch metrics and latency stats from a completed `s71` run."""
    raw_audio, sr_raw = sf.read(str(run_out_dir / "raw_mix_30s.wav"), dtype="float64")
    enh_audio, sr_enh = sf.read(str(run_out_dir / "neural_aad_enhanced_30s.wav"), dtype="float64")
    if sr_raw != 16000 or sr_enh != 16000:
        raise RuntimeError(f"Expected 16 kHz wav outputs, got raw={sr_raw}, enh={sr_enh}")

    warm_hops = [ev for ev in hop_events if ev.get("warmed_up")]
    eval_hops = warm_hops if warm_hops else hop_events
    aad_ms_log = [float(ev.get("aad_hop_ms", 0.0)) for ev in eval_hops]

    t_sw_ms = float(td.get("switch_t_ms", float(t_switch_sec) * 1000.0))
    tgt0 = np.asarray(td["aud_16khz"][0], dtype=np.float64)
    tgt1 = np.asarray(td["aud_16khz"][1], dtype=np.float64)

    sep_wav_path = run_out_dir / "sep_streams_30s.wav"
    if sep_wav_path.exists():
        sep_raw, sr_sep = sf.read(str(sep_wav_path), dtype="float64")
        if sr_sep != 16000:
            raise RuntimeError(f"Expected 16 kHz sep_streams_30s.wav, got {sr_sep}")
        sep_streams = sep_raw.T if sep_raw.ndim == 2 else sep_raw[None, :]
        pre_spk, post_spk = infer_pre_post_target_speakers(
            sep_streams=sep_streams,
            tgt0_audio=tgt0,
            tgt1_audio=tgt1,
            t_switch_ms=t_sw_ms,
            sr_hz=16000,
        )
    else:
        pre_idx = int(res.get("true_sep_idx", 0))
        pre_spk = f"sep_{pre_idx}"
        post_spk = f"sep_{1 - pre_idx}"

    sw_metrics = compute_switch_metrics(
        hop_events=eval_hops,
        raw_audio=np.asarray(raw_audio, dtype=np.float64),
        enh_audio=np.asarray(enh_audio, dtype=np.float64),
        tgt0_audio=tgt0,
        tgt1_audio=tgt1,
        t_switch_ms=t_sw_ms,
        sr_hz=16000,
        pre_target_speaker=pre_spk,
        post_target_speaker=post_spk,
    )

    return {
        "pair_id": meta["pair_id"],
        "fold": int(meta["fold"]),
        "pre_target_speaker": pre_spk,
        "post_target_speaker": post_spk,
        "pre_switch_hop_acc": _finite_or_none(sw_metrics["pre_switch_hop_acc"]),
        "post_switch_hop_acc": _finite_or_none(sw_metrics["post_switch_hop_acc"]),
        "switch_detect_latency_ms": _finite_or_none(sw_metrics["switch_detect_latency_ms"]),
        "switch_reboost_latency_ms": _finite_or_none(sw_metrics["switch_reboost_latency_ms"]),
        "pre_switch_si_sdr_gain_db": _finite_or_none(sw_metrics["pre_switch_si_sdr_gain_db"]),
        "post_switch_si_sdr_gain_db": _finite_or_none(sw_metrics["post_switch_si_sdr_gain_db"]),
        "aad_p50_ms": float(np.percentile(aad_ms_log, 50)) if aad_ms_log else 0.0,
        "aad_p99_ms": float(np.percentile(aad_ms_log, 99)) if aad_ms_log else 0.0,
        "sep_p50_ms": float(res.get("separator_step_ms_p50", 0.0)),
    }


def _summarize_switch_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def _mean(k: str) -> float | None:
        vals = [float(r[k]) for r in rows if r.get(k) is not None and math.isfinite(float(r[k]))]
        return float(np.mean(vals)) if vals else None

    return {
        "n_trials": len(rows),
        "n_switch_detected": sum(1 for r in rows if r.get("switch_detect_latency_ms") is not None),
        "n_switch_reboosted": sum(1 for r in rows if r.get("switch_reboost_latency_ms") is not None),
        "pre_switch_hop_acc": _mean("pre_switch_hop_acc"),
        "post_switch_hop_acc": _mean("post_switch_hop_acc"),
        "switch_detect_latency_ms": _mean("switch_detect_latency_ms"),
        "switch_reboost_latency_ms": _mean("switch_reboost_latency_ms"),
        "pre_switch_si_sdr_gain_db": _mean("pre_switch_si_sdr_gain_db"),
        "post_switch_si_sdr_gain_db": _mean("post_switch_si_sdr_gain_db"),
        "aad_p50_ms": _mean("aad_p50_ms"),
        "aad_p99_ms": _mean("aad_p99_ms"),
        "sep_p50_ms": _mean("sep_p50_ms"),
    }


def _run_synthetic_smoke(args: argparse.Namespace) -> dict[str, Any]:
    """Fast local CPU smoke run comparing selected arms on a synthetic switch trial."""
    t0 = time.perf_counter()
    arms = _resolve_arms(args.arms, args.gru_ckpt_dir)
    smoke_dur = 10.0
    smoke_switch = float(args.t_switch_sec) if float(args.t_switch_sec) < smoke_dur else 5.0
    td = make_synthetic_switch_trial(duration_sec=smoke_dur, t_switch_sec=smoke_switch, seed=42)
    meta = {"pair_id": "synthetic_switch_seed42", "fold": 0, "azimuths_deg": td["azimuths_deg"]}

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        go_dir = tmp_dir / "go"
        cm_dir = tmp_dir / "cm"
        go_dir.mkdir(parents=True, exist_ok=True)
        cm_dir.mkdir(parents=True, exist_ok=True)
        torch.save(GammatoneOnsetAADNet().state_dict(), go_dir / "gammatone_onset_s42_fold00.pt")
        torch.save(CrossModalDynamicAADNet().state_dict(), cm_dir / "crossmodal_mh_s42_fold0.pt")

        gru_dir = args.gru_ckpt_dir
        if "gru" in arms and gru_dir is None:
            gru_dir = tmp_dir / "gru"
            gru_dir.mkdir(parents=True, exist_ok=True)
            torch.save(CausalSwitchGRUHead().state_dict(), gru_dir / "gru_sw_s42_fold0.pt")

        base_ref = s68.s64.build_h1b_model(n_eeg_ch=6, n_segments=1, audio_n_bands=8).eval()
        base_sel = DynamicCandidateAADNet().eval()
        v2_ref, v2_sel = s92.load_v2_fold_models(fold=0, go_ckpt_dir=go_dir, cm_ckpt_dir=cm_dir, seeds=(42,))
        gru_m = (
            s92.load_switch_gru_fold_models(fold=0, gru_ckpt_dir=gru_dir, seeds=(42, 100, 2026))
            if "gru" in arms and gru_dir is not None
            else None
        )

        sep_cfg = CausalNeuralSeparatorConfig(
            n_sources=2, input_sr_hz=16000, model_sr_hz=16000, context_sec=0.5, step_sec=0.25
        )
        rec = s80._RecordSepFn(lambda x: np.stack([x * 0.7, x * 0.3], axis=0))
        recorded_steps: tuple[np.ndarray, ...] | None = None

        ordered_arms = (["baseline"] + [a for a in arms if a != "baseline"]) if "baseline" in arms else list(arms)
        arm_rows_map: dict[str, list[dict[str, Any]]] = {}

        for idx, arm in enumerate(ordered_arms):
            hops: list[dict[str, Any]] = []
            run_out = tmp_dir / arm
            if idx == 0:
                sep_fn: Any = rec
            else:
                assert recorded_steps is not None
                sep_fn = s80._ReplaySepFn(recorded_steps)

            if arm == "baseline":
                ref_m, sel_m, fm, sg, lbl = base_ref, base_sel, "hmm", None, "SYNTH_BASELINE_H1B"
            elif arm == "v2":
                ref_m, sel_m, fm, sg, lbl = v2_ref, v2_sel, "hmm", None, "SYNTH_V2_CROSSMODAL"
            elif arm == "bocpd":
                ref_m, sel_m, fm, sg, lbl = v2_ref, v2_sel, "bocpd", None, "SYNTH_BOCPD_CROSSMODAL"
            else:
                ref_m, sel_m, fm, sg, lbl = v2_ref, v2_sel, "hmm", gru_m, "SYNTH_GRU_CROSSMODAL"

            res = s71.run_realtime_neural_aad_e2e(
                ref_model=ref_m,
                selector=sel_m,
                separator=CausalOverlapNeuralSeparator(sep_fn, sep_cfg),
                trial_data=td,
                out_dir=run_out,
                n_sources=2,
                azimuths_deg=td["azimuths_deg"],
                device="cpu",
                save_wav=True,
                window_sec=10.0,
                fast_lock_min_sec=1.5,
                on_hop_callback=hops.append,
                data_label=lbl,
                filter_mode=fm,
                switch_gru=sg,
            )
            if idx == 0:
                recorded_steps = tuple(rec.steps)
            row = _evaluate_switch_run(
                meta=meta,
                td=td,
                res=res,
                hop_events=hops,
                run_out_dir=run_out,
                t_switch_sec=float(args.t_switch_sec),
            )
            arm_rows_map[arm] = [row]

    rep: dict[str, Any] = {
        "mode": "synthetic_smoke",
        "t_switch_sec": float(args.t_switch_sec),
        "arms": arms,
    }
    print_arms: list[tuple[str, dict[str, Any]]] = []
    for arm in arms:
        sm = _summarize_switch_arm(arm_rows_map[arm])
        rep[arm] = sm
        rep[f"{arm}_rows"] = arm_rows_map[arm]
        print_arms.append((_ARM_LABELS[arm], sm))
    rep["elapsed_sec"] = round(time.perf_counter() - t0, 2)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "realtime_switch_benchmark_summary.json").write_text(
        json.dumps(rep, indent=2), encoding="utf-8"
    )
    _print_switch_table(f"SYNTHETIC SWITCH SMOKE (t_switch={args.t_switch_sec:.1f}s)", print_arms)
    print(json.dumps(rep, indent=2))
    return rep


def _run_maestro_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Run multi-trial MAESTRO spliced-switch benchmark across GPUs."""
    arms = _resolve_arms(args.arms, args.gru_ckpt_dir)
    req_args: list[tuple[str, Any]] = [
        ("--oof-npz", args.oof_npz),
        ("--manifest", args.manifest),
    ]
    if "baseline" in arms:
        req_args.extend([("--h1b-dir", args.h1b_dir), ("--selector-dir", args.selector_dir)])
    if any(a in arms for a in ("v2", "bocpd", "gru")):
        req_args.extend([("--go-ckpt-dir", args.go_ckpt_dir), ("--cm-ckpt-dir", args.cm_ckpt_dir)])
    if "gru" in arms:
        req_args.append(("--gru-ckpt-dir", args.gru_ckpt_dir))

    missing = [name for name, val in req_args if val is None]
    if missing:
        raise SystemExit(f"Real MAESTRO mode requires: {', '.join(missing)}")

    t_all = time.perf_counter()
    cand_trials = s68.select_stratified_outer_trials(
        oof_npz=args.oof_npz,
        split_manifest=args.manifest,
        n_trials=2 * int(args.n_trials) + 8,
        seed=int(args.seed),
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

    loaded: list[tuple[dict[str, Any], dict[str, Any]]] = []
    need_raw = 2 * int(args.n_trials) + 4
    for tr in cand_trials:
        if len(loaded) >= need_raw:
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
            td["azimuths_deg"] = [_MAESTRO_AZIMUTHS[i] for i in sorted([tgt, comp])]
            loaded.append((tr, td))
        except Exception as exc:
            s80._log(f"[SKIP] {tr['subject_str']}/{tr['trial_str']}: {exc}")

    switch_trials = _pair_outer_trials(
        loaded,
        n_pairs=int(args.n_trials),
        t_switch_sec=float(args.t_switch_sec),
        crossfade_ms=float(args.crossfade_ms),
    )
    if not switch_trials:
        raise RuntimeError("No valid spliced switch trial pairs could be constructed.")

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

    n_sw = len(switch_trials)
    recorded_steps: list[tuple[np.ndarray, ...] | None] = [None] * n_sw
    arm_rows: dict[str, list[dict[str, Any] | None]] = {arm: [None] * n_sw for arm in arms}
    sep_slots = [(d, None) for d in devices]

    ordered_arms = (["baseline"] + [a for a in arms if a != "baseline"]) if "baseline" in arms else list(arms)
    pass1_arm = ordered_arms[0]
    pass2_arms = ordered_arms[1:]

    def _load_arm_models(arm: str, fold: int) -> tuple[Any, Any, str, Any]:
        if arm == "baseline":
            ref_m, sel_m = s68._load_fold_models(
                fold=fold, h1b_ckpt_dir=args.h1b_dir, selector_ckpt_dir=args.selector_dir
            )
            return ref_m, sel_m, "hmm", None
        ref_m, sel_m = s92.load_v2_fold_models(
            fold=fold, go_ckpt_dir=args.go_ckpt_dir, cm_ckpt_dir=args.cm_ckpt_dir
        )
        if arm == "v2":
            return ref_m, sel_m, "hmm", None
        if arm == "bocpd":
            return ref_m, sel_m, "bocpd", None
        assert args.gru_ckpt_dir is not None
        gru_m = s92.load_switch_gru_fold_models(fold=fold, gru_ckpt_dir=args.gru_ckpt_dir)
        return ref_m, sel_m, "hmm", gru_m

    def _pass1_and_record_job(i: int, dev_str: str, _: Any) -> None:
        meta, td = switch_trials[i]
        fold = int(meta["fold"])
        t0 = time.perf_counter()
        if dev_str.startswith("cuda"):
            torch.cuda.set_device(torch.device(dev_str))
        ref_m, sel_m, fm, gru_m = _load_arm_models(pass1_arm, fold)
        rec = s80._RecordSepFn(sep_fns[dev_str])
        hop_events: list[dict[str, Any]] = []
        run_out = args.out_dir / f"{pass1_arm}_pass1" / meta["pair_id"]
        res = s71.run_realtime_neural_aad_e2e(
            ref_model=ref_m,
            selector=sel_m,
            separator=CausalOverlapNeuralSeparator(rec, sep_cfg),
            trial_data=td,
            out_dir=run_out,
            n_sources=2,
            azimuths_deg=td["azimuths_deg"],
            device=dev_str,
            save_wav=True,
            window_sec=10.0,
            fast_lock_min_sec=1.5,
            on_hop_callback=hop_events.append,
            data_label=f"SWITCH_{pass1_arm.upper()}",
            filter_mode=fm,
            switch_gru=gru_m,
        )
        recorded_steps[i] = tuple(rec.steps)
        row = _evaluate_switch_run(
            meta=meta,
            td=td,
            res=res,
            hop_events=hop_events,
            run_out_dir=run_out,
            t_switch_sec=float(args.t_switch_sec),
        )
        arm_rows[pass1_arm][i] = row
        s80._log(
            f"{_ARM_LABELS[pass1_arm]} {i+1:2d}/{n_sw} {meta['pair_id']} ({dev_str}, {time.perf_counter()-t0:.1f}s) | "
            f"pre_acc={row['pre_switch_hop_acc']} post_acc={row['post_switch_hop_acc']} "
            f"det={row['switch_detect_latency_ms']}ms reboost={row['switch_reboost_latency_ms']}ms"
        )

    s80._log(f"Pass 1: Running {pass1_arm} + recording Causal SepFormer across {devices}...")
    s80._run_jobs_lockfree(n_sw, sep_slots, _pass1_and_record_job)
    del sep_fns

    replay_slots = [
        (d, torch.cuda.Stream(device=torch.device(d)) if d.startswith("cuda") else None)
        for d in devices
    ]

    for arm in pass2_arms:
        def _make_replay_job(arm_name: str):
            def _replay_job(i: int, dev_str: str, stream_obj: Any) -> None:
                meta, td = switch_trials[i]
                fold = int(meta["fold"])
                t0 = time.perf_counter()
                if dev_str.startswith("cuda"):
                    torch.cuda.set_device(torch.device(dev_str))
                ref_m, sel_m, fm, gru_m = _load_arm_models(arm_name, fold)
                steps = recorded_steps[i]
                assert steps is not None
                hop_events: list[dict[str, Any]] = []
                run_out = args.out_dir / f"{arm_name}_crossmodal" / meta["pair_id"]
                use_cuda = dev_str.startswith("cuda")
                s_ctx = torch.cuda.stream(stream_obj) if (use_cuda and stream_obj is not None) else nullcontext()
                with s_ctx:
                    res = s71.run_realtime_neural_aad_e2e(
                        ref_model=ref_m,
                        selector=sel_m,
                        separator=CausalOverlapNeuralSeparator(s80._ReplaySepFn(steps), sep_cfg),
                        trial_data=td,
                        out_dir=run_out,
                        n_sources=2,
                        azimuths_deg=td["azimuths_deg"],
                        device=dev_str,
                        save_wav=True,
                        window_sec=10.0,
                        fast_lock_min_sec=1.5,
                        on_hop_callback=hop_events.append,
                        data_label=f"SWITCH_{arm_name.upper()}",
                        filter_mode=fm,
                        switch_gru=gru_m,
                    )
                if use_cuda and stream_obj is not None:
                    stream_obj.synchronize()
                row = _evaluate_switch_run(
                    meta=meta,
                    td=td,
                    res=res,
                    hop_events=hop_events,
                    run_out_dir=run_out,
                    t_switch_sec=float(args.t_switch_sec),
                )
                arm_rows[arm_name][i] = row
                s80._log(
                    f"{_ARM_LABELS[arm_name]} {i+1:2d}/{n_sw} {meta['pair_id']} ({dev_str}, {time.perf_counter()-t0:.1f}s) | "
                    f"pre_acc={row['pre_switch_hop_acc']} post_acc={row['post_switch_hop_acc']} "
                    f"det={row['switch_detect_latency_ms']}ms reboost={row['switch_reboost_latency_ms']}ms"
                )

            return _replay_job

        s80._log(f"Pass 2: Replaying {arm} across {len(replay_slots)} GPU stream slots...")
        s80._run_jobs_lockfree(n_sw, replay_slots, _make_replay_job(arm))

    rep: dict[str, Any] = {
        "mode": "maestro_spliced",
        "t_switch_sec": float(args.t_switch_sec),
        "arms": arms,
    }
    print_arms: list[tuple[str, dict[str, Any]]] = []
    for arm in arms:
        clean = [r for r in arm_rows[arm] if r is not None]
        sm = _summarize_switch_arm(clean)
        rep[arm] = sm
        rep[f"{arm}_rows"] = clean
        print_arms.append((_ARM_LABELS[arm], sm))
    rep["elapsed_sec"] = round(time.perf_counter() - t_all, 1)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "realtime_switch_benchmark_summary.json").write_text(
        json.dumps(rep, indent=2), encoding="utf-8"
    )

    _print_switch_table(
        f"REAL-TIME DYNAMIC ATTENTION SWITCH BENCHMARK ({n_sw} PAIRS, t_switch={args.t_switch_sec:.1f}s)",
        print_arms,
    )
    return rep


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Real-Time Dynamic Attention Switch Benchmark: Baseline vs v2")
    p.add_argument("--synthetic-smoke", action="store_true", help="Run fast local CPU smoke benchmark with dummy separator")
    p.add_argument("--hf-root", type=Path, default=Path("/kaggle/working/hf_maestro_raw_cache"))
    p.add_argument("--oof-npz", type=Path, default=None)
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--h1b-dir", type=Path, default=None)
    p.add_argument("--selector-dir", type=Path, default=None)
    p.add_argument("--go-ckpt-dir", type=Path, default=None)
    p.add_argument("--cm-ckpt-dir", type=Path, default=None)
    p.add_argument("--gru-ckpt-dir", type=Path, default=None)
    p.add_argument(
        "--arms",
        type=str,
        default=None,
        help="Comma-separated arms to run (default: baseline,v2,bocpd, plus gru if --gru-ckpt-dir is set)",
    )
    p.add_argument("--n-trials", type=int, default=10)
    p.add_argument("--sep-step-sec", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--t-switch-sec", type=float, default=15.0)
    p.add_argument("--crossfade-ms", type=float, default=50.0)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "realtime_switch_benchmark")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    prev_th = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        if args.synthetic_smoke:
            _run_synthetic_smoke(args)
        else:
            _run_maestro_benchmark(args)
    finally:
        torch.set_num_threads(prev_th)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
