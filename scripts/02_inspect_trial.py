"""Stage 1 / Iteration 2: Inspect a single MAESTRO trial and generate diagnostic plots."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.audio_loader import extract_official_envelope, load_trial_audio_files
from src.data.dataset_access import fetch_json_file
from src.data.hf_streaming import DEFAULT_REPO_ID, get_default_cache_dir
from src.data.trial_loader import load_eeg_trial, load_metadata_bundle, load_timing_json
from src.synchronization.clock_alignment import map_eeg_to_unix
from src.synchronization.synchronization_audit import audit_trial_synchronization
from src.synchronization.timing_parser import parse_timing_json
from src.utils.logging import get_logger

logger = get_logger("inspect_trial")


def _generate_trial_plots(
    subject_id: str,
    trial_id: str,
    eeg_data: dict[str, Any],
    audio_files: dict[int, dict[str, Any]],
    timing_json: dict[str, Any],
    sync_report: dict[str, Any],
    attended_speaker: int,
    bad_channels_meta: list[str],
    plot_dir: Path,
) -> list[str]:
    plot_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    timing = parse_timing_json(timing_json)
    anchor = timing.anchor_unix
    end_u = anchor + timing.overlap_sec
    eeg_rel_t = map_eeg_to_unix(eeg_data["t_sec"], timing) - anchor
    eeg_raw = eeg_data["eeg_raw"]
    ch_names = eeg_data["ch_names"]

    # 1. EEG waveforms (subset of 8 representative channels across scalp)
    pick_names = ["Fp1", "F3", "Fz", "C3", "Cz", "Pz", "O1", "M1"]
    pick_idx = [ch_names.index(c) for c in pick_names if c in ch_names]
    fig, axes = plt.subplots(len(pick_idx), 1, figsize=(13, 9), sharex=True)
    for ax, idx in zip(axes, pick_idx):
        sig = eeg_raw[:, idx] - np.mean(eeg_raw[:, idx])
        ax.plot(eeg_rel_t, sig, lw=0.6, color="steelblue")
        ax.axvline(0.0, color="green", ls="--", lw=1.0, label="anchor" if idx == pick_idx[0] else None)
        ax.axvline(timing.overlap_sec, color="red", ls="--", lw=1.0, label="end" if idx == pick_idx[0] else None)
        ax.set_ylabel(ch_names[idx], fontsize=8)
        ax.grid(alpha=0.2)
    axes[0].legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Time relative to anchor_unix (s)")
    fig.suptitle(f"{subject_id} / {trial_id} — EEG Waveforms (DC-removed, raw ADC)")
    fig.tight_layout()
    p1 = plot_dir / f"{subject_id}_{trial_id}_eeg_waveforms.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(str(p1))

    # 2. EEG channel variance
    variances = np.var(eeg_raw, axis=0)
    colors = ["crimson" if ch in bad_channels_meta else "steelblue" for ch in ch_names]
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.bar(range(len(ch_names)), variances, color=colors)
    ax.set_xticks(range(len(ch_names)))
    ax.set_xticklabels(ch_names, rotation=60, fontsize=8)
    ax.set_yscale("log")
    ax.set_ylabel("Variance (log scale)")
    ax.set_title(f"{subject_id} / {trial_id} — EEG Channel Variance (red = bad_channels.csv)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p2 = plot_dir / f"{subject_id}_{trial_id}_eeg_variance.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2))

    # 3. EEG amplitude distributions (boxplot per channel)
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.boxplot([eeg_raw[:, i] for i in range(len(ch_names))], tick_labels=ch_names, showfliers=False)
    ax.tick_params(axis="x", labelrotation=60, labelsize=8)
    ax.set_ylabel("Raw ADC Amplitude")
    ax.set_title(f"{subject_id} / {trial_id} — EEG Channel Amplitude Distributions (outliers hidden)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p3 = plot_dir / f"{subject_id}_{trial_id}_eeg_amplitudes.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(str(p3))

    # 4. Six audio envelopes aligned to anchor_unix
    fig, axes = plt.subplots(6, 1, figsize=(13, 9), sharex=True)
    for spk in range(1, 7):
        ax = axes[spk - 1]
        ainfo = audio_files[spk]
        sa = sync_report["audio"][spk]
        i0, i1 = sa["slice_i0"], sa["slice_i1"]
        wav_slice = ainfo["waveform"][i0:i1]
        env = extract_official_envelope(wav_slice, ainfo["sample_rate"], 64)
        t_env = np.arange(len(env)) / 64.0
        role = "ATTENDED" if spk == attended_speaker else ("DISTRACTOR" if spk >= 5 else "competitor")
        col = "darkgreen" if spk == attended_speaker else ("gray" if spk >= 5 else "royalblue")
        ax.plot(t_env, env, lw=0.7, color=col)
        ax.set_ylabel(f"Spk {spk}\n({role})", fontsize=8)
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel("Aligned time relative to anchor_unix (s)")
    fig.suptitle(f"{subject_id} / {trial_id} — 6 Speaker Envelopes (64 Hz, z-scored; attended=Spk {attended_speaker})")
    fig.tight_layout()
    p4 = plot_dir / f"{subject_id}_{trial_id}_audio_envelopes.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(str(p4))

    # 5. Synchronization timeline
    fig, ax = plt.subplots(figsize=(12, 4))
    eeg_s = sync_report["eeg"]["eeg_start_unix"] - anchor
    eeg_e = sync_report["eeg"]["eeg_end_unix"] - anchor
    ax.barh(6, eeg_e - eeg_s, left=eeg_s, height=0.5, color="steelblue", label="EEG")
    for spk in range(1, 7):
        sa = sync_report["audio"][spk]
        a_s = sa["playback_start_unix"] - anchor
        a_e = sa["playback_end_unix"] - anchor
        col = "darkgreen" if spk == attended_speaker else ("gray" if spk >= 5 else "orange")
        ax.barh(6 - spk, a_e - a_s, left=a_s, height=0.5, color=col)
    ax.axvline(0.0, color="green", ls="--", lw=1.5, label="anchor_unix (0.0 s)")
    ax.axvline(end_u - anchor, color="red", ls="--", lw=1.5, label=f"end_unix ({timing.overlap_sec:.3f} s)")
    ax.set_yticks(list(range(7)))
    ax.set_yticklabels(["Spk 6 (dist)", "Spk 5 (dist)", "Spk 4", "Spk 3", "Spk 2", "Spk 1", "EEG"])
    ax.set_xlabel("Time relative to anchor_unix (s)")
    ax.set_title(f"{subject_id} / {trial_id} — Stream Coverage & Common Valid Interval")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    p5 = plot_dir / f"{subject_id}_{trial_id}_sync_timeline.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(str(p5))

    return saved


def inspect_single_trial(
    subject_id: str = "S01",
    trial_id: str = "eval_001",
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | None = None,
    output_path: Path | None = None,
    plot_dir: Path | None = None,
) -> dict[str, Any]:
    cdir = get_default_cache_dir(cache_dir)
    meta = load_metadata_bundle(repo_id=repo_id, cache_dir=cdir)
    audio_manifest = fetch_json_file("metadata/audio_manifest.json", repo_id=repo_id, cache_dir=cdir)

    eeg_data = load_eeg_trial(subject_id, trial_id, repo_id=repo_id, cache_dir=cdir)
    timing_json = load_timing_json(subject_id, trial_id, repo_id=repo_id, cache_dir=cdir)
    audio_files = load_trial_audio_files(trial_id, audio_manifest, repo_id=repo_id, cache_dir=cdir)

    trial_row = meta["trials"][meta["trials"]["trial_id"] == trial_id].iloc[0]
    attended_speaker = int(trial_row["attended_speaker"])

    bad_row = meta["bad_channels"][meta["bad_channels"]["subject_id"] == subject_id]
    bad_ch_list = (
        [c for c in str(bad_row.iloc[0]["bad_channels"]).split(";") if c]
        if len(bad_row) > 0 and str(bad_row.iloc[0]["bad_channels"]) != "nan"
        else []
    )

    sync_report = audit_trial_synchronization(
        subject_id=subject_id,
        trial_id=trial_id,
        eeg_t_sec=eeg_data["t_sec"],
        audio_files=audio_files,
        audio_layout=meta["audio_layout"],
        timing_json=timing_json,
    )

    plots: list[str] = []
    if plot_dir is not None:
        plots = _generate_trial_plots(
            subject_id=subject_id,
            trial_id=trial_id,
            eeg_data=eeg_data,
            audio_files=audio_files,
            timing_json=timing_json,
            sync_report=sync_report,
            attended_speaker=attended_speaker,
            bad_channels_meta=bad_ch_list,
            plot_dir=plot_dir,
        )

    report = {
        "subject_id": subject_id,
        "trial_id": trial_id,
        "attended_speaker": attended_speaker,
        "kind": str(trial_row["kind"]),
        "snr_db": float(trial_row["snr_db"]) if "snr_db" in trial_row else None,
        "bad_channels_metadata": bad_ch_list,
        "eeg_shape": list(eeg_data["eeg_raw"].shape),
        "eeg_channels": eeg_data["ch_names"],
        "sync_report": sync_report,
        "plots_generated": plots,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        logger.info("Wrote single-trial inspection to %s", output_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a single MAESTRO trial and plot diagnostics.")
    parser.add_argument("--subject", default="S01")
    parser.add_argument("--trial", default="eval_001")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "outputs" / "single_trial_inspection.json")
    parser.add_argument("--plot-dir", type=Path, default=REPO_ROOT / "outputs" / "plots")
    args = parser.parse_args()
    inspect_single_trial(
        subject_id=args.subject,
        trial_id=args.trial,
        repo_id=args.repo_id,
        cache_dir=args.cache_dir,
        output_path=args.output,
        plot_dir=args.plot_dir,
    )


if __name__ == "__main__":
    main()
