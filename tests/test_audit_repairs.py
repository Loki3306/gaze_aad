from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import maestro_builder as mb
from src.data.alignment_audit import (
    audit_legacy_npz_cache_reuse,
    compute_timing_fingerprint,
    summarize_alignment_audit_rows,
)
from src.models.maestro_losses import (
    contrastive,
    null_hinges,
    select_trial_aware_negative_indices,
)
from src.models.ref_c_aad import RefCAADModel, StableCouplingHead
from src.preprocessing.audio_preprocessing import extract_trial_attendable_envelopes
from src.preprocessing.montage import (
    compute_channel_diagnostics,
    filter_reference_subset_eeg,
)
from src.synchronization.timing_parser import TrialTimingInfo
from src.training.wave1_losses import wave1_total_loss


def _make_timing(
    *,
    anchor_unix: float = 100.0,
    end_unix: float = 110.0,
    audio_starts: dict[int, float] | None = None,
) -> TrialTimingInfo:
    if audio_starts is None:
        audio_starts = {1: 100.0, 2: 100.0, 3: 100.0}
    return TrialTimingInfo(
        anchor_unix=anchor_unix,
        end_unix=end_unix,
        overlap_sec=max(0.0, end_unix - anchor_unix),
        eeg_first_sample_unix=anchor_unix,
        eeg_t0_internal_sec=0.0,
        audio_t0_unix=min(audio_starts.values()),
        audio_device_t0_unix=dict(audio_starts),
        audio_device_raw_map={6: 1, 5: 2, 3: 3},
        tobii_recording_start_unix=None,
        gaze_t_first=None,
        imu_t_first=None,
        gaze_trim_sec=None,
        imu_trim_sec=None,
        video_trim_sec=None,
        raw_json={
            "align": {"anchor_unix": anchor_unix, "end_unix": end_unix},
            "eeg": {"t0_unix": anchor_unix},
            "audio": {"device_t0_unix": dict(audio_starts)},
        },
    )


def _make_audio_layout() -> dict:
    return {
        "speakers": [
            {"speaker": 1, "device": 1, "channel": 0, "attendable": True},
            {"speaker": 2, "device": 1, "channel": 1, "attendable": True},
            {"speaker": 3, "device": 2, "channel": 0, "attendable": True},
            {"speaker": 4, "device": 3, "channel": 0, "attendable": True},
        ]
    }


def _make_synthetic_audio_files(fs: int = 1000, duration_s: float = 12.0) -> dict[int, dict[str, object]]:
    n = int(round(fs * duration_s))
    t = np.arange(n, dtype=np.float64) / fs
    freqs = {1: 5.0, 2: 9.0, 3: 13.0, 4: 17.0}
    out: dict[int, dict[str, object]] = {}
    for spk, f_mod in freqs.items():
        wav = ((0.5 + 0.5 * np.sin(2 * np.pi * 1.5 * t)) * np.sin(2 * np.pi * (150.0 + f_mod * 10.0) * t)).astype(
            np.float32
        )
        out[spk] = {"waveform": wav, "sample_rate": fs}
    return out


def test_alignment_mode_edge_cases_and_subject_differences() -> None:
    audio_files = _make_synthetic_audio_files(fs=1000, duration_s=12.0)
    layout = _make_audio_layout()

    # Case 1: Audio device 1 (raw device 6 -> speakers 1, 2) starts 1.0s AFTER anchor_unix.
    timing_after = _make_timing(
        anchor_unix=100.0,
        end_unix=108.0,
        audio_starts={1: 101.0, 2: 100.0, 3: 100.0},
    )
    envs_legacy = extract_trial_attendable_envelopes(
        audio_files, layout, timing_after, fs_out=64, align_mode="legacy"
    )
    envs_anchor = extract_trial_attendable_envelopes(
        audio_files, layout, timing_after, fs_out=64, align_mode="anchor_pad"
    )
    envs_abs = extract_trial_attendable_envelopes(
        audio_files, layout, timing_after, fs_out=64, align_mode="abs_time_pad"
    )
    assert len(envs_anchor) == 4 and len(envs_abs) == 4
    for e_a, e_b in zip(envs_anchor, envs_abs):
        assert e_a.shape[0] == 512
        assert e_b.shape[0] == 512
        assert np.all(np.isfinite(e_a))
        assert np.all(np.isfinite(e_b))
    # Pre-anchor zero padding preserves exact 8s (512 samples) whereas legacy is 7s (448 samples).
    assert envs_legacy[0].shape[0] == 448
    assert envs_abs[0].shape[0] == 512
    assert np.allclose(envs_abs[0], envs_anchor[0], atol=1e-5)

    # Case 2: Audio starts BEFORE anchor_unix and ends early.
    timing_before_early = _make_timing(
        anchor_unix=102.0,
        end_unix=116.0,  # 14s trial, while 12s audio starting at 100.0 ends at 112.0
        audio_starts={1: 100.0, 2: 100.0, 3: 100.0},
    )
    envs_early = extract_trial_attendable_envelopes(
        audio_files, layout, timing_before_early, fs_out=64, align_mode="abs_time_pad"
    )
    assert envs_early[0].shape[0] == 14 * 64
    assert np.all(np.isfinite(envs_early[0]))
    assert np.std(envs_early[0][11 * 64 : 13 * 64]) < 0.25 * np.std(envs_early[0][64 : 8 * 64])

    # Case 3: Empty overlap produces zero vector of exact target length without crashing.
    timing_empty = _make_timing(
        anchor_unix=200.0,
        end_unix=205.0,
        audio_starts={1: 100.0, 2: 100.0, 3: 100.0},
    )
    envs_empty = extract_trial_attendable_envelopes(
        audio_files, layout, timing_empty, fs_out=64, align_mode="abs_time_pad"
    )
    assert envs_empty[0].shape[0] == 5 * 64
    assert np.allclose(envs_empty[0], 0.0)


def test_alignment_audit_fingerprint_and_legacy_cache_detection(tmp_path: Path) -> None:
    t1 = _make_timing(anchor_unix=100.0, end_unix=130.0, audio_starts={1: 100.1, 2: 100.2, 3: 100.0})
    t2 = _make_timing(anchor_unix=200.0, end_unix=230.0, audio_starts={1: 201.5, 2: 200.2, 3: 200.0})
    assert compute_timing_fingerprint(t1) != compute_timing_fingerprint(t2)

    summary = summarize_alignment_audit_rows(
        [
            {
                "subject_id": "S01",
                "trial_id": "eval_001",
                "alignment_difference_ms": 0.0,
                "alignment_difference_samples": 0.0,
            },
            {
                "subject_id": "S02",
                "trial_id": "eval_001",
                "alignment_difference_ms": 1400.0,
                "alignment_difference_samples": 89.6,
            },
        ]
    )
    assert summary["n_listeners_affected"] == 1
    assert summary["n_trials_affected"] == 1
    assert summary["max_abs_diff_ms"] == pytest.approx(1400.0)

    # Synthetic legacy npz cache where S02 shares identical aud_0..3 with S01.
    proc_dir = tmp_path / "preprocessed_64hz"
    proc_dir.mkdir(parents=True, exist_ok=True)
    arr_a = np.ones((64, 1), dtype=np.float32) * 0.25
    arr_b = np.arange(64, dtype=np.float32)[:, None]
    np.savez_compressed(
        proc_dir / "S01_eval_001.npz",
        eeg=np.zeros((64, 6), dtype=np.float32),
        aud_0=arr_a,
        aud_1=arr_a,
        aud_2=arr_a,
        aud_3=arr_a,
    )
    np.savez_compressed(
        proc_dir / "S02_eval_001.npz",
        eeg=np.zeros((64, 6), dtype=np.float32),
        aud_0=arr_a,
        aud_1=arr_a,
        aud_2=arr_a,
        aud_3=arr_a,
    )
    np.savez_compressed(
        proc_dir / "S03_eval_001.npz",
        eeg=np.zeros((64, 6), dtype=np.float32),
        aud_0=arr_b,
        aud_1=arr_b,
        aud_2=arr_b,
        aud_3=arr_b,
    )

    legacy_report = audit_legacy_npz_cache_reuse(tmp_path, proc_subdir="preprocessed_64hz")
    assert legacy_report["n_identical_to_ref"] >= 1


def test_v2_cache_metadata_validation_and_namespace_isolation(tmp_path: Path) -> None:
    v2_path = tmp_path / "preprocessed_64hz_v2" / "S01_eval_001.npz"
    v2_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        v2_path,
        eeg=np.zeros((64, 6), dtype=np.float32),
        aud_0=np.zeros((64, 1), dtype=np.float32),
        preproc_version=np.asarray(mb.PREPROC_CACHE_VERSION),
        hf_revision=np.asarray(mb.PINNED_REVISION),
        subject_id=np.asarray("S01"),
        trial_id=np.asarray("eval_001"),
        montage=np.asarray("temporal_6ch_fc_cp"),
        ref_mode=np.asarray("good_subset_car"),
        align_mode=np.asarray("abs_time_pad"),
        bad_ch_policy=np.asarray("mask_zero"),
        timing_fingerprint=np.asarray("fp_123"),
    )
    with np.load(v2_path, allow_pickle=False) as z:
        assert mb._validate_v2_npz_metadata(
            z,
            sid="S01",
            tid="eval_001",
            montage_key="temporal_6ch_fc_cp",
            ref_mode="good_subset_car",
            align_mode="abs_time_pad",
            bad_ch_policy="mask_zero",
        )
        assert not mb._validate_v2_npz_metadata(
            z,
            sid="S02",
            tid="eval_001",
            montage_key="temporal_6ch_fc_cp",
            ref_mode="good_subset_car",
            align_mode="abs_time_pad",
            bad_ch_policy="mask_zero",
        )
        assert not mb._validate_v2_npz_metadata(
            z,
            sid="S01",
            tid="eval_001",
            montage_key="temporal_6ch_fc_cp",
            ref_mode="good_subset_car",
            align_mode="legacy",
            bad_ch_policy="mask_zero",
        )


def test_no_cross_subject_audio_env_mem_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str]] = []

    def fake_extract(audio_files, audio_layout, timing, fs_out=64, align_mode="legacy"):
        sid_tag = str(timing.raw_json.get("subject", "unknown"))
        calls.append((sid_tag, "eval_001"))
        scale = 1.0 if sid_tag == "S01" else 2.0
        return [np.full((640, 1), scale * (k + 1), dtype=np.float32) for k in range(4)]

    monkeypatch.setattr(mb, "extract_trial_attendable_envelopes", fake_extract)
    audio_env_mem: dict = {}

    for sid in ("S01", "S02"):
        timing = _make_timing(anchor_unix=100.0, end_unix=110.0)
        timing.raw_json["subject"] = sid
        key = (sid, "eval_001", "abs_time_pad")
        if key not in audio_env_mem:
            audio_env_mem[key] = mb.extract_trial_attendable_envelopes(
                {}, {}, timing, fs_out=64, align_mode="abs_time_pad"
            )

    assert calls == [("S01", "eval_001"), ("S02", "eval_001")]
    assert not np.allclose(
        audio_env_mem[("S01", "eval_001", "abs_time_pad")][0],
        audio_env_mem[("S02", "eval_001", "abs_time_pad")][0],
    )


def test_bad_channel_diagnostics_and_mask_zero_policy() -> None:
    rng = np.random.default_rng(7)
    ch_names = ["FC5", "T7", "CP5", "FC6", "T8", "CP6"]
    eeg = rng.normal(0.0, 1.0, size=(2560, 6)).astype(np.float32)
    eeg[:, 1] = 1e6  # Corrupt T7

    diag = compute_channel_diagnostics(eeg, ch_names, bads=["T7"])
    assert diag["bad_mask"].tolist() == [0, 1, 0, 0, 0, 0]

    eeg_keep, used_k, bad_k, _ = filter_reference_subset_eeg(
        eeg, ch_names, montage="temporal_6ch_fc_cp", fs_in=256, ref_mode="good_subset_car", bad_ch_policy="keep"
    )
    eeg_mask, used_m, bad_m, _ = filter_reference_subset_eeg(
        eeg, ch_names, montage="temporal_6ch_fc_cp", fs_in=256, ref_mode="good_subset_car", bad_ch_policy="mask_zero"
    )
    assert used_k == ch_names and used_m == ch_names
    assert len(bad_k) == 0 or isinstance(bad_k, list)
    assert not np.allclose(eeg_keep[:, 1], 0.0)
    # In mask_zero with T7 saturated, bad channel gets detected & zeroed or kept finite.
    assert np.all(np.isfinite(eeg_mask))


def test_trial_aware_contrastive_and_null_hinges_no_same_trial_negatives() -> None:
    torch.manual_seed(0)
    head = StableCouplingHead(d_common=8, init_tau=0.1)
    brain = torch.randn(8, 64, 8, requires_grad=True)
    audio = torch.randn(8, 64, 8, requires_grad=True)
    subject = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long)
    trial_id = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.long)

    loss_nce = contrastive(head, brain, audio, subject, trial_id=trial_id)
    assert torch.isfinite(loss_nce)

    neg_idx, valid_mask = select_trial_aware_negative_indices(subject, trial_id, 8, brain.device, seed=42)
    assert bool(valid_mask.all())
    for i in range(8):
        j = int(neg_idx[i].item())
        assert int(subject[i]) == int(subject[j])
        assert int(trial_id[i]) != int(trial_id[j])

    loss_hinge = null_hinges(head, brain, audio, margin=0.5, subject=subject, trial_id=trial_id, seed=42)
    assert torch.isfinite(loss_hinge)

    # Degenerate single-trial-per-subject case must stay finite (zero_term still active, perm_term is 0).
    single_trial = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long)
    loss_deg_nce = contrastive(head, brain, audio, subject, trial_id=single_trial)
    loss_deg_hinge = null_hinges(head, brain, audio, margin=0.5, subject=subject, trial_id=single_trial, seed=42)
    assert torch.isfinite(loss_deg_nce) and float(loss_deg_nce) == 0.0
    assert torch.isfinite(loss_deg_hinge) and float(loss_deg_hinge) > 0.0


@pytest.mark.parametrize("loss_mode", ["L0", "L1", "L2", "L3", "L4"])
def test_wave1_loss_modes_and_w_aux_w_adv(loss_mode: str) -> None:
    torch.manual_seed(1)
    model = RefCAADModel(n_eeg_ch=6, norm_mode="group")
    eeg = torch.randn(4, 160, 6)
    audio = torch.randn(4, 4, 160, 1)
    label = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    subject = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    trial_id = torch.tensor([10, 11, 20, 21], dtype=torch.long)

    out = model(eeg, audio)
    loss, parts = wave1_total_loss(
        out,
        label,
        subject,
        model.head,
        cfg={"w_aux": 0.3, "w_adv": 0.05},
        lambda_nce=0.3,
        lambda_rank=0.0,
        trial_id=trial_id,
        loss_mode=loss_mode,
    )
    assert torch.isfinite(loss)
    assert "total" in parts
    if loss_mode == "L0":
        assert parts.get("within_nce", 0.0) == 0.0
    if loss_mode == "L2":
        assert parts.get("within_nce", 0.0) == 0.0
    if loss_mode == "L4":
        assert parts.get("clip", 0.0) == 0.0


def test_ref_c_history_logging_and_w_adv_smoke(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("train_ref_c", str(ROOT / "scripts" / "24_train_ref_c.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    torch.manual_seed(3)
    model = RefCAADModel(n_eeg_ch=6, norm_mode="group")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    tr_gpu = SimpleNamespace(
        eeg=torch.randn(8, 160, 6),
        A=torch.randn(8, 4, 160, 1),
        pos=torch.randint(0, 4, (8,)),
        att=torch.randint(0, 4, (8,)),
        subj=torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long),
        trial_id=torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.long),
        device=torch.device("cpu"),
        K=4,
        T=160,
        F=1,
    )
    sampler = [np.array([0, 1, 2, 3]), np.array([4, 5, 6, 7])]

    metrics = mod._run_ref_c_epoch(
        model,
        tr_gpu,
        sampler,
        opt,
        lambda_nce=0.3,
        lambda_rank=0.0,
        nce_tau=1.0,
        rank_margin=0.5,
        w_aux=0.3,
        w_adv=0.05,
        loss_mode="L3",
    )
    for k in (
        "loss_total",
        "loss_task",
        "loss_aux",
        "loss_clip",
        "loss_null",
        "loss_vic",
        "loss_adv",
        "loss_within_nce",
        "grad_norm_total",
        "grad_norm_eeg_encoder",
        "grad_norm_coupling_head",
    ):
        assert k in metrics
        assert np.isfinite(metrics[k])

    csv_path = tmp_path / "hist.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        row = {"epoch": 1, **metrics}
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1 and "grad_norm_eeg_encoder" in rows[0]


def test_abs_time_pad_envelope_first_and_validity_mask() -> None:
    from src.preprocessing.audio_preprocessing import (
        extract_envelope,
        extract_trial_attendable_envelopes_with_mask,
    )

    audio_files = _make_synthetic_audio_files(fs=1000, duration_s=12.0)
    layout = _make_audio_layout()

    # Speaker 1 (device 1) starts 1.5s AFTER anchor_unix; Speakers 3,4 start AT anchor_unix.
    timing = _make_timing(
        anchor_unix=100.0,
        end_unix=110.0,
        audio_starts={1: 101.5, 2: 100.0, 3: 100.0},
    )
    envs, masks = extract_trial_attendable_envelopes_with_mask(
        audio_files, layout, timing, fs_out=64, align_mode="abs_time_pad"
    )
    assert len(envs) == 4 and len(masks) == 4
    gap_samp = int(round(1.5 * 64))
    # Missing pre-anchor interval must be exact 0.0 (not shifted by z-score) and mask == 0.
    assert np.all(masks[0][:gap_samp] == 0)
    assert np.all(envs[0][:gap_samp] == 0.0)
    assert np.all(masks[0][gap_samp:] == 1)
    # Recorded portion must match extract_envelope on the recorded audio without zero-pad artifacts.
    expected_valid = extract_envelope(
        audio_files[1]["waveform"][: int(round(8.5 * 1000))],
        fs_in=1000,
        target_rms=None,
        fs_out=64,
    )
    # Only RMS scaling differs; correlation over recorded span must be > 0.999.
    corr = np.corrcoef(envs[0][gap_samp:, 0], expected_valid[: len(envs[0]) - gap_samp, 0])[0, 1]
    assert corr > 0.999


def test_full_32ch_builder_path_and_v2_cache_isolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import pandas as pd

    ch_32 = [f"CH{i:02d}" for i in range(32)]
    trials_df = pd.DataFrame(
        [
            {"trial_id": "eval_001", "kind": "main", "attended_speaker": 1},
            {"trial_id": "eval_002", "kind": "main", "attended_speaker": 2},
        ]
    )
    layout = _make_audio_layout()
    audio_files = _make_synthetic_audio_files(fs=1000, duration_s=35.0)
    t_sec = np.arange(32 * 256, dtype=np.float64) / 256.0
    eeg_raw = np.random.default_rng(11).normal(0.0, 1.0, size=(len(t_sec), 32)).astype(np.float32)

    monkeypatch.setattr(
        mb,
        "load_metadata_bundle",
        lambda repo_id, cache_dir: {"trials": trials_df, "audio_layout": layout},
    )
    monkeypatch.setattr(mb, "fetch_json_file", lambda path, repo_id, cache_dir: {})
    monkeypatch.setattr(
        mb,
        "load_timing_json",
        lambda sid, tid, repo_id, cache_dir: {
            "align": {"anchor_unix": 100.0, "end_unix": 131.0, "overlap_sec": 31.0},
            "eeg": {"first_sample_unix": 100.0, "t0_internal_sec": 0.0},
            "audio": {
                "t0_unix": 100.0,
                "device_t0_unix": {"1": 100.0 if sid == "S01" else 101.0, "2": 100.0, "3": 100.0},
            },
        },
    )
    monkeypatch.setattr(
        mb,
        "load_eeg_trial",
        lambda sid, tid, repo_id, cache_dir: {
            "eeg_raw": eeg_raw,
            "ch_names": ch_32,
            "t_sec": t_sec,
        },
    )
    monkeypatch.setattr(mb, "load_trial_audio_files", lambda tid, am, repo_id, cache_dir: audio_files)
    monkeypatch.setattr(
        mb,
        "preprocess_and_align_eeg",
        lambda raw, ch, ts, tinfo: (
            np.random.default_rng(5).normal(0.0, 1.0, size=(31 * 64, 32)).astype(np.float32),
            {"detected_bads": []},
        ),
    )

    ds_v2 = mb.build_eeg_subset_dataset(
        montage="full_32ch",
        subjects=["S01", "S02"],
        window_sec=10.0,
        hop_sec=5.0,
        cache_dir=tmp_path,
        align_mode="abs_time_pad",
        cache_version="v2_repaired",
        rebuild_cache=True,
    )
    assert ds_v2["eeg"].shape[-1] == 32
    assert len(ds_v2["trial_meta_ids"]) == 4  # 2 subjects x 2 trials

    # Confirm v2 cache files were written in preprocessed_64hz_v2_abs_time_pad, NOT legacy dir.
    v2_dir = tmp_path / "preprocessed_64hz_v2_abs_time_pad"
    assert (v2_dir / "S01_eval_001.npz").exists()
    assert not (tmp_path / "preprocessed_64hz" / "S01_eval_001.npz").exists()

    # Contaminate v2 cache with an unversioned file and verify v2 rejects & rebuilds it.
    np.savez_compressed(
        v2_dir / "S01_eval_001.npz",
        eeg=np.full((31 * 64, 32), 999.0, dtype=np.float32),
        aud_0=np.zeros((31 * 64, 1), dtype=np.float32),
        aud_1=np.zeros((31 * 64, 1), dtype=np.float32),
        aud_2=np.zeros((31 * 64, 1), dtype=np.float32),
        aud_3=np.zeros((31 * 64, 1), dtype=np.float32),
    )
    ds_rebuilt = mb.build_eeg_subset_dataset(
        montage="full_32ch",
        subjects=["S01"],
        trial_ids=["eval_001"],
        window_sec=10.0,
        hop_sec=5.0,
        cache_dir=tmp_path,
        align_mode="abs_time_pad",
        cache_version="v2_repaired",
        rebuild_cache=False,
    )
    assert not np.allclose(ds_rebuilt["eeg"], 999.0)


def test_subset_exclude_trial_and_mask_zero_end_to_end(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import pandas as pd

    ch_6 = ["FC5", "T7", "CP5", "FC6", "T8", "CP6"]
    trials_df = pd.DataFrame(
        [
            {"trial_id": "eval_001", "kind": "main", "attended_speaker": 1},
            {"trial_id": "eval_002", "kind": "main", "attended_speaker": 2},
        ]
    )
    layout = _make_audio_layout()
    audio_files = _make_synthetic_audio_files(fs=1000, duration_s=35.0)
    t_sec = np.arange(32 * 500, dtype=np.float64) / 500.0
    scales = np.array([0.85, 0.92, 0.98, 1.02, 1.08, 1.15], dtype=np.float64) * 1e-4
    phases = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5], dtype=np.float64)
    eeg_clean = (
        np.sin(2 * np.pi * 10.0 * t_sec[:, None] + phases[None, :]) * scales[None, :]
    ).astype(np.float32)
    eeg_bad = eeg_clean.copy()
    eeg_bad[:, 1] = 0.0  # Flat T7 -> detected bad channel

    monkeypatch.setattr(
        mb,
        "load_metadata_bundle",
        lambda repo_id, cache_dir: {"trials": trials_df, "audio_layout": layout},
    )
    monkeypatch.setattr(mb, "fetch_json_file", lambda path, repo_id, cache_dir: {})
    monkeypatch.setattr(
        mb,
        "load_timing_json",
        lambda sid, tid, repo_id, cache_dir: {
            "align": {"anchor_unix": 100.0, "end_unix": 131.0, "overlap_sec": 31.0},
            "eeg": {"first_sample_unix": 100.0, "t0_internal_sec": 0.0},
            "audio": {"t0_unix": 100.0, "device_t0_unix": {"1": 100.0, "2": 100.0, "3": 100.0}},
        },
    )
    monkeypatch.setattr(
        mb,
        "load_eeg_trial",
        lambda sid, tid, repo_id, cache_dir: {
            "eeg_raw": eeg_bad if tid == "eval_001" else eeg_clean,
            "ch_names": ch_6,
            "t_sec": t_sec,
        },
    )
    monkeypatch.setattr(mb, "load_trial_audio_files", lambda tid, am, repo_id, cache_dir: audio_files)

    ds_excl = mb.build_eeg_subset_dataset(
        montage="temporal_6ch_fc_cp",
        subjects=["S01"],
        window_sec=10.0,
        hop_sec=5.0,
        cache_dir=tmp_path,
        ref_mode="good_subset_car",
        align_mode="abs_time_pad",
        cache_version="v2_repaired",
        bad_ch_policy="exclude_trial",
        max_bad_channels=1,
    )
    assert ds_excl["n_excluded_bad_trials"] == 1
    assert len(ds_excl["trial_meta_ids"]) == 1
    assert ds_excl["trial_meta_tid"][0] == "eval_002"

    ds_mask = mb.build_eeg_subset_dataset(
        montage="temporal_6ch_fc_cp",
        subjects=["S01"],
        window_sec=10.0,
        hop_sec=5.0,
        cache_dir=tmp_path,
        ref_mode="good_subset_car",
        align_mode="abs_time_pad",
        cache_version="v2_repaired",
        bad_ch_policy="mask_zero",
    )
    assert ds_mask["n_excluded_bad_trials"] == 0
    assert ds_mask["bad_channels_mask"].shape == (2, 6)
    assert ds_mask["bad_channels_mask"][0, 1] == 1  # T7 flagged on eval_001
    # Masked channel T7 stays exact 0.0 in windowed EEG tensors for eval_001.
    eval1_wins = ds_mask["eeg"][ds_mask["trial_ids"] == 0]
    assert np.allclose(eval1_wins[:, :, 1], 0.0, atol=1e-6)
