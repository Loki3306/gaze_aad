"""Tests for H1b-Causal deployment-matched training builder and continuous DSP state preservation."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.data.causal_dataset_builder as cdb  # noqa: E402
from src.deployment.h1b_runtime import build_frozen_h1b_model  # noqa: E402
from src.deployment.streaming_runtime import BoundedInferenceQueue, ModeBStreamingRuntime  # noqa: E402
from src.deployment.streaming_simulator import build_trial_packet_schedule  # noqa: E402
from src.preprocessing.multiband_audio import make_multiband_candidate_bank  # noqa: E402
from src.synchronization.timing_parser import parse_timing_json  # noqa: E402


def _load_script(rel_path: str, mod_name: str):
    p = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_causal_builder_exact_parity_with_streaming_runtime_and_cache(tmp_path: Path) -> None:
    m28 = _load_script("scripts/28_benchmark_h1b.py", "m28_h1bc_test")
    raw_trial = m28._make_synthetic_raw_trial(seed=77)
    # Include realistic +84ms device skew on device 3 (speakers 3 & 4) to exercise abs_time_pad
    fake_tjson = {
        "align": {"anchor_unix": 1000.5, "end_unix": 1030.5, "overlap_sec": 30.0},
        "eeg": {"first_sample_unix": 1000.0, "t0_internal_sec": 0.0},
        "audio": {
            "t0_unix": 1000.5,
            "devices": [
                {"device_id_raw": 6, "playback_start_unix": 1000.5},
                {"device_id_raw": 5, "playback_start_unix": 1000.5},
                {"device_id_raw": 3, "playback_start_unix": 1000.584},
            ],
        },
    }
    tinfo = parse_timing_json(fake_tjson)
    fake_meta = {
        "trials": pd.DataFrame([{"trial_id": "eval_001", "kind": "main", "attended_speaker": 3}]),
        "audio_layout": raw_trial["audio_layout"],
    }
    raw_eeg_ret = {
        "eeg_raw": raw_trial["eeg_raw"],
        "ch_names": raw_trial["ch_names"],
        "t_sec": raw_trial["t_sec"],
    }

    cache_dir = tmp_path / "causal_cache"
    with (
        patch.object(cdb, "load_metadata_bundle", return_value=fake_meta),
        patch.object(cdb, "fetch_json_file", return_value={"eval_001": {}}),
        patch.object(cdb, "load_timing_json", return_value=fake_tjson),
        patch.object(cdb, "load_eeg_trial", return_value=raw_eeg_ret),
        patch.object(cdb, "load_trial_audio_files", return_value=raw_trial["audio_files"]),
    ):
        ds1 = cdb.build_causal_mode_b_dataset(
            subjects=["S01"],
            align_mode="abs_time_pad",
            causal_norm_mode="rolling_30s",
            warmup_sec=0.5,
            chunk_ms=500.0,
            cache_dir=cache_dir,
        )
        # Second call loads from atomic .npz cache
        ds2 = cdb.build_causal_mode_b_dataset(
            subjects=["S01"],
            align_mode="abs_time_pad",
            causal_norm_mode="rolling_30s",
            warmup_sec=0.5,
            chunk_ms=500.0,
            cache_dir=cache_dir,
        )

    assert ds1["eeg"].shape == (5, 640, 6)
    np.testing.assert_array_equal(ds1["eeg"], ds2["eeg"])
    for k in range(4):
        np.testing.assert_array_equal(ds1["audio"][k], ds2["audio"][k])

    bank = make_multiband_candidate_bank(ds1, construction="qmatch", equalize_mod_4_8=True)

    # Compare against ModeBStreamingRuntime using 100ms chunks (verifies chunk invariance + zero train/deploy skew)
    dev = torch.device("cpu")
    torch.manual_seed(99)
    model = build_frozen_h1b_model(dev)
    model.eval()
    q = BoundedInferenceQueue({0: model}, dev, maxsize=16, overflow_policy="block", start_worker=False)
    rt = ModeBStreamingRuntime(q, ch_names=raw_trial["ch_names"], norm_mode="rolling_30s", gammatone_backend="cpu")
    pkts = build_trial_packet_schedule(
        eeg_raw=raw_trial["eeg_raw"],
        t_sec=raw_trial["t_sec"],
        audio_files=raw_trial["audio_files"],
        audio_layout=raw_trial["audio_layout"],
        timing=tinfo,
        eeg_chunk_ms=100.0,
        audio_chunk_ms=100.0,
        pre_anchor_warmup_sec=0.5,
        align_mode="abs_time_pad",
        seed=42,
    )
    rt.start_session("stream_par", anchor_unix=tinfo.anchor_unix, fold=0, base_global_window_index=0)
    for pkt in pkts:
        if pkt.kind == "eeg":
            rt.push_eeg_chunk(pkt.samples, pkt.start_unix)
        elif pkt.kind == "audio_sync":
            rt.push_synchronized_audio_chunks(pkt.samples, pkt.start_unix)
        else:
            rt.push_audio_chunk(pkt.stream_idx, pkt.samples, pkt.start_unix)
    while q.drain_one_sync() is not None:
        pass
    evs = q.get_emitted_decisions()
    assert len(evs) == 5

    with torch.no_grad():
        for wi, ev in enumerate(evs):
            np.testing.assert_allclose(ds1["eeg"][wi], ev.eeg_window_tc, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(bank["A"][wi], ev.qmatch_cands, rtol=1e-5, atol=1e-5)
            perm = ev.perm_slot_to_spk
            eeg_t = torch.from_numpy(ds1["eeg"][wi : wi + 1])
            aud_t = [torch.from_numpy(bank["A"][wi, perm[k]][None, ...]) for k in range(4)]
            perm_t = torch.from_numpy(perm[None, :])
            out_logits = model(eeg=eeg_t, audio=aud_t, spk_of_slot=perm_t)["logits"].squeeze(0).numpy()
            np.testing.assert_allclose(out_logits, ev.slot_logits, rtol=1e-5, atol=1e-5)


def test_continuous_segment_reset_preserves_dsp_and_normalizer_history() -> None:
    rng = np.random.default_rng(314)
    eeg_30s = rng.normal(0.0, 2e-5, size=(15_000, 6))  # 30s @ 500 Hz
    aud_30s = rng.normal(0.0, 0.04, size=(4, 480_000))  # 30s @ 16 kHz
    dev = torch.device("cpu")
    torch.manual_seed(55)
    model = build_frozen_h1b_model(dev)

    # Run A: single uninterrupted 30s session -> 5 windows
    q_a = BoundedInferenceQueue({0: model}, dev, start_worker=False)
    rt_a = ModeBStreamingRuntime(q_a, norm_mode="rolling_30s")
    rt_a.start_session("full_30s", anchor_unix=2000.0, fold=0, base_global_window_index=0)
    for step in range(300):
        ts = 2000.0 + step * 0.1
        rt_a.push_eeg_chunk(eeg_30s[step * 50 : (step + 1) * 50], ts)
        rt_a.push_synchronized_audio_chunks(aud_30s[:, step * 1600 : (step + 1) * 1600], ts)
        while q_a.drain_one_sync() is not None:
            pass
    evs_a = q_a.get_emitted_decisions()
    assert len(evs_a) == 5

    # Run B: 15s in seg_1 (emits windows 0, 1), then start_continuous_segment("seg_2"), then 15s (emits windows 2, 3, 4)
    q_b = BoundedInferenceQueue({0: model}, dev, start_worker=False)
    rt_b = ModeBStreamingRuntime(q_b, norm_mode="rolling_30s")
    rt_b.start_session("seg_1", anchor_unix=2000.0, fold=0, base_global_window_index=0)
    for step in range(150):
        ts = 2000.0 + step * 0.1
        rt_b.push_eeg_chunk(eeg_30s[step * 50 : (step + 1) * 50], ts)
        rt_b.push_synchronized_audio_chunks(aud_30s[:, step * 1600 : (step + 1) * 1600], ts)
        while q_b.drain_one_sync() is not None:
            pass
    # Reset aggregator for new segment WITHOUT resetting DSP/normalizer state!
    rt_b.start_continuous_segment("seg_2", fold=0, base_global_window_index=2)
    for step in range(150, 300):
        ts = 2000.0 + step * 0.1
        rt_b.push_eeg_chunk(eeg_30s[step * 50 : (step + 1) * 50], ts)
        rt_b.push_synchronized_audio_chunks(aud_30s[:, step * 1600 : (step + 1) * 1600], ts)
        while q_b.drain_one_sync() is not None:
            pass
    evs_b = q_b.get_emitted_decisions()
    assert len(evs_b) == 5

    # All 5 windows' features & single-window logits MUST match uninterrupted 30s bit-for-bit!
    for wi in range(5):
        np.testing.assert_array_equal(evs_a[wi].eeg_window_tc, evs_b[wi].eeg_window_tc)
        np.testing.assert_array_equal(evs_a[wi].qmatch_cands, evs_b[wi].qmatch_cands)
        np.testing.assert_array_equal(evs_a[wi].canonical_logits, evs_b[wi].canonical_logits)

    # Meanwhile, seg_2's session aggregator reset cleanly at wi=2 (first window of seg_2)
    assert evs_b[2].session_id == "seg_2"
    assert evs_b[2].session_window_pos == 0
    assert evs_b[2].cumulative_pred_speaker == evs_b[2].pred_speaker
    agg_seg2 = q_b._aggregators["seg_2"]
    assert agg_seg2.n_windows == 3
    expected_seg2_sum = sum(evs_b[wi].canonical_logits.astype(np.float64) for wi in (2, 3, 4))
    np.testing.assert_allclose(agg_seg2.cumulative_sum_logits, expected_seg2_sum, rtol=1e-6, atol=1e-6)


def test_train_ref_c_cli_accepts_causal_mode_b_flags(tmp_path: Path) -> None:
    m24 = _load_script("scripts/24_train_ref_c.py", "m24_h1bc_cli")
    args = m24.parse_args([
        "--dsp-mode", "causal_mode_b",
        "--align-mode", "abs_time_pad",
        "--causal-norm-mode", "rolling_30s",
        "--causal-warmup-sec", "0.5",
        "--audio-feature-type", "gammatone8_modeq4_8_qmatch",
        "--loss-mode", "L3",
        "--lambda-nce", "0.3",
        "--n-segments", "5",
        "--num-workers", "4",
    ])
    assert args.dsp_mode == "causal_mode_b"
    assert args.align_mode == "abs_time_pad"
    assert args.causal_norm_mode == "rolling_30s"
    assert args.causal_warmup_sec == 0.5

    # End-to-end 1-epoch L3 training & checkpoint round-trip on causal Mode B features
    m28 = _load_script("scripts/28_benchmark_h1b.py", "m28_h1bc_train_step")
    raw_trial = m28._make_synthetic_raw_trial(seed=91)
    fake_tjson = {
        "align": {"anchor_unix": 1000.5, "end_unix": 1030.5, "overlap_sec": 30.0},
        "eeg": {"first_sample_unix": 1000.0, "t0_internal_sec": 0.0},
        "audio": {
            "t0_unix": 1000.5,
            "devices": [
                {"device_id_raw": 6, "playback_start_unix": 1000.5},
                {"device_id_raw": 5, "playback_start_unix": 1000.5},
                {"device_id_raw": 3, "playback_start_unix": 1000.584},
            ],
        },
    }
    trials_df = pd.DataFrame([
        {"trial_id": "eval_001", "kind": "main", "attended_speaker": 1},
    ])
    fake_meta = {"trials": trials_df, "audio_layout": raw_trial["audio_layout"]}

    with (
        patch.object(cdb, "load_metadata_bundle", return_value=fake_meta),
        patch.object(cdb, "fetch_json_file", return_value={"eval_001": {}}),
        patch.object(
            cdb,
            "load_eeg_trial",
            return_value={
                "eeg_raw": raw_trial["eeg_raw"],
                "ch_names": raw_trial["ch_names"],
                "t_sec": raw_trial["t_sec"],
            },
        ),
        patch.object(cdb, "load_trial_audio_files", return_value=raw_trial["audio_files"]),
        patch.object(cdb, "load_timing_json", return_value=fake_tjson),
    ):
        data = cdb.build_causal_mode_b_dataset(
            subjects=["S01", "S02"],
            montage="temporal_6ch_fc_cp",
            ref_mode="good_subset_car",
            align_mode="abs_time_pad",
            causal_norm_mode="rolling_30s",
            warmup_sec=0.5,
            chunk_ms=500.0,
            cache_dir=tmp_path,
        )

    assert data["eeg"].shape == (10, 640, 6)
    bank = make_multiband_candidate_bank(data, construction="qmatch", equalize_mod_4_8=True)
    dev = torch.device("cpu")
    h16 = m24._load_h16()
    idx_all = np.arange(10, dtype=np.int64)
    split_gpu = h16.MultiViewGPUSplitTensors(data, bank, idx_all, dev, train=True)
    val_gpu = h16.MultiViewGPUSplitTensors(data, bank, idx_all, dev, train=False)
    win_subj = m24.subject_per_window(data)
    sampler = m24.SubjectBatchSampler(win_subj[idx_all], batch_size=4, seed=42)

    model = m24._build_ref_c_model(args, 6, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    ep_metrics = m24._run_ref_c_epoch(
        model,
        split_gpu,
        sampler,
        opt,
        lambda_nce=0.3,
        lambda_rank=0.0,
        nce_tau=1.0,
        rank_margin=0.5,
        w_aux=0.3,
        w_adv=0.3,
        loss_mode="L3",
    )
    assert np.isfinite(ep_metrics["loss_total"])
    assert ep_metrics["grad_norm_total"] > 0.0
    val_c = m24._fast_val_contributions(model, val_gpu, n_shuffle=2, seed=7)
    assert np.isfinite(val_c["coupling"])

    # Verify saved checkpoint loads strictly through deployment loader lock_and_load_h1b_checkpoints
    from src.deployment.h1b_runtime import lock_and_load_h1b_checkpoints

    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir / "fold_00.pt")
    loaded_models, loaded_hashes = lock_and_load_h1b_checkpoints(ckpt_dir, dev, folds=(0,))
    assert 0 in loaded_models and len(loaded_hashes["fold_00"]) == 64


def test_mask_zero_rejected_in_causal_builder() -> None:
    import pytest

    with pytest.raises(ValueError, match="retrospective"):
        cdb.build_causal_mode_b_dataset(bad_ch_policy="mask_zero")


def test_audit_audio_timestamps_detects_fallback_and_offsets() -> None:
    m34 = _load_script("scripts/34_audit_audio_timestamps.py", "m34_ts_audit")
    fake_meta = {
        "trials": pd.DataFrame([{"trial_id": "eval_001", "kind": "main", "attended_speaker": 1}]),
        "audio_layout": {
            "speakers": [
                {"speaker": 1, "device": 1, "attendable": True},
                {"speaker": 2, "device": 2, "attendable": True},
                {"speaker": 3, "device": 3, "attendable": True},
                {"speaker": 4, "device": 3, "attendable": True},
            ]
        },
    }
    # Device 6->1 explicit, 5->2 MISSING (triggers fallback), 3->3 explicit with +84ms skew
    fake_tj = {
        "align": {"anchor_unix": 1000.5, "end_unix": 1030.5, "overlap_sec": 30.0},
        "eeg": {"first_sample_unix": 1000.0, "t0_internal_sec": 0.0},
        "audio": {
            "t0_unix": 1000.5,
            "devices": [
                {"device_id_raw": 6, "playback_start_unix": 1000.5},
                {"device_id_raw": 3, "playback_start_unix": 1000.584},
            ],
        },
    }
    with (
        patch.object(m34, "load_metadata_bundle", return_value=fake_meta),
        patch.object(m34, "load_timing_json", return_value=fake_tj),
    ):
        res = m34.audit_audio_timestamps(subjects=["S01"], num_workers=1)
    assert res["n_trials_audited"] == 1
    assert res["n_trials_with_any_fallback"] == 1
    assert res["fallback_counts_by_speaker"]["2"] == 1
    assert res["explicit_counts_by_speaker"]["1"] == 1
    assert res["explicit_counts_by_speaker"]["3"] == 1
    assert abs(res["offset_vs_anchor_ms_by_speaker"]["3"]["median_ms"] - 84.0) < 1e-3


def test_prefetch_raw_hf_uses_full_audio_relative_paths(tmp_path: Path) -> None:
    seen: list[str] = []

    def _fake_dl(rel_path: str, repo_id: str, cache_dir: Path) -> Path:
        seen.append(rel_path)
        return tmp_path / rel_path

    audio_manifest = {"eval_001": {"1": "spk1.flac", "2": "spk2.flac"}}
    with patch.object(cdb, "download_hf_file", side_effect=_fake_dl):
        cdb._prefetch_raw_hf_for_uncached(
            [("S01", "eval_001")],
            audio_manifest,
            repo_id="dummy/repo",
            cache_dir=tmp_path,
            max_workers=2,
        )
    assert set(seen) == {
        "data/eeg/subject=S01/trial=eval_001.parquet",
        "media/timing/subject=S01/trial=eval_001.json",
        "media/audio/eval_001/spk1.flac",
        "media/audio/eval_001/spk2.flac",
    }


def test_causal_eeg_sosfilt_zi_eliminates_dc_step_spike() -> None:
    """Large per-channel DC offsets must not create a t=0..1s spike or collapse pos 1-4 std."""
    rng = np.random.default_rng(123)
    n_samples = 15_250  # 0.5s warmup + 30s active @ 500 Hz
    dc_offsets = np.array([5e-3, -4e-3, 3e-3, -6e-3, 2e-3, 4.5e-3], dtype=np.float64)
    # 5 Hz + 12 Hz bandpassed-like AC signal (~2e-5 V) riding on ~250x larger DC offset
    t = np.arange(n_samples, dtype=np.float64) / 500.0
    ac = 2e-5 * rng.normal(size=(n_samples, 6)) + 1.5e-5 * np.sin(2 * np.pi * 6.0 * t[:, None])
    eeg_raw = dc_offsets[None, :] + ac
    aud_raw = rng.normal(0.0, 0.04, size=(4, 488_000))  # 30.5s @ 16 kHz

    dev = torch.device("cpu")
    model = build_frozen_h1b_model(dev)

    def _run_with_chunk_ms(chunk_ms: float) -> list[np.ndarray]:
        eeg_step = int(round(chunk_ms * 0.5))
        aud_step = int(round(chunk_ms * 16.0))
        q = BoundedInferenceQueue({0: model}, dev, maxsize=16, overflow_policy="block", start_worker=False)
        rt = ModeBStreamingRuntime(q, norm_mode="rolling_30s", gammatone_backend="cpu")
        rt.start_session("dc_test", anchor_unix=1000.5, fold=0, base_global_window_index=0)
        for idx in range(0, n_samples, eeg_step):
            ts = 1000.0 + idx / 500.0
            rt.push_eeg_chunk(eeg_raw[idx : idx + eeg_step], ts)
            a_idx = idx * 32
            if a_idx < aud_raw.shape[1]:
                rt.push_synchronized_audio_chunks(aud_raw[:, a_idx : a_idx + aud_step], ts)
            while q.drain_one_sync() is not None:
                pass
        evs = q.get_emitted_decisions()
        assert len(evs) == 5
        return [e.eeg_window_tc for e in evs]

    w_500 = _run_with_chunk_ms(500.0)
    w_50 = _run_with_chunk_ms(50.0)

    # No startup spike in pos 0 t=0..1s, and no std collapse in pos 1..4
    assert float(np.std(w_500[0][:64])) < 1.8
    for wi in range(1, 5):
        s = float(np.std(w_500[wi]))
        assert 0.7 <= s <= 1.3, f"pos {wi} EEG std out of range: {s:.3f}"
    # Chunk-size invariance preserved
    for wi in range(5):
        np.testing.assert_allclose(w_500[wi], w_50[wi], rtol=1e-5, atol=1e-5)
