"""Comprehensive 18-point unit and integration test suite for Mode B causal real-time AAD."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from scipy.signal import butter, iirnotch, sosfilt, tf2sos
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.deployment.causal_dsp import (  # noqa: E402
    CausalOnlineNormalizer,
    StatefulCausalEEGPreprocessor,
    StatefulCausalGammatonePreprocessor,
    StatefulPolyphaseResampler,
)
from src.deployment.h1b_runtime import FROZEN_H1B_CHANNELS, build_frozen_h1b_model  # noqa: E402
from src.deployment.streaming_runtime import (  # noqa: E402
    BoundedInferenceQueue,
    HOP_SAMPLES_64HZ,
    ModeBStreamingRuntime,
    OnlinePredictionAggregator,
    QueuedWindowWorkItem,
    RingBuffer2D,
    StreamTimestampError,
    WINDOW_SAMPLES_64HZ,
)
from src.deployment.streaming_simulator import (  # noqa: E402
    build_trial_packet_schedule,
    replay_trial_packets,
)
from src.preprocessing.audio_preprocessing import AUDIO_FS_RAW, N_SPEAKERS  # noqa: E402
from src.preprocessing.eeg_preprocessing import EEG_FS_RAW, TARGET_FS  # noqa: E402
from src.synchronization.timing_parser import parse_timing_json  # noqa: E402


def _load_script(rel_path: str, mod_name: str):
    p = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_dummy_queue(start_worker: bool = False, maxsize: int = 16, overflow_policy: str = "drop_oldest") -> BoundedInferenceQueue:
    dev = torch.device("cpu")
    models = {0: build_frozen_h1b_model(dev), 1: build_frozen_h1b_model(dev)}
    return BoundedInferenceQueue(
        models_by_fold=models,
        device=dev,
        maxsize=maxsize,
        overflow_policy=overflow_policy,
        start_worker=start_worker,
    )


# 1 & 2. Correct channel ordering and sample rates
def test_01_02_channel_ordering_and_sample_rate_validation() -> None:
    q = _make_dummy_queue(start_worker=False)
    # Shuffled 8-channel superset must reorder strictly to FC5, T7, CP5, FC6, T8, CP6
    superset_names = ["Cz", "CP6", "T8", "FC6", "CP5", "T7", "FC5", "Pz"]
    rt = ModeBStreamingRuntime(q, ch_names=superset_names)
    assert rt.eeg_preproc.selected_channels == list(FROZEN_H1B_CHANNELS)

    # Verify exact column mapping by injecting distinct channel ramps
    rng = np.random.default_rng(101)
    raw = rng.normal(0.0, 1e-4, size=(500, len(superset_names)))
    expected_6 = np.column_stack([raw[:, superset_names.index(ch)] for ch in FROZEN_H1B_CHANNELS])

    p_super = StatefulCausalEEGPreprocessor(ch_names=superset_names, norm_mode="window_10s")
    p_exact = StatefulCausalEEGPreprocessor(ch_names=FROZEN_H1B_CHANNELS, norm_mode="window_10s")
    y_super = p_super.process_chunk(raw)
    y_exact = p_exact.process_chunk(expected_6)
    np.testing.assert_allclose(y_super, y_exact, rtol=1e-6, atol=1e-7)

    # Missing required channel must fail hardware compatibility gate
    with pytest.raises(ValueError, match="Missing required H1b"):
        ModeBStreamingRuntime(q, ch_names=["FC5", "T7", "CP5", "FC6", "T8", "Cz"])

    # Wrong EEG or audio sample rates must fail
    with pytest.raises(ValueError, match="EEG fs=500"):
        ModeBStreamingRuntime(q, ch_names=FROZEN_H1B_CHANNELS, eeg_fs_hz=256.0)
    with pytest.raises(ValueError, match="audio fs=16000"):
        ModeBStreamingRuntime(q, ch_names=FROZEN_H1B_CHANNELS, audio_fs_hz=44100.0)


# 3, 4, 5 & 6. 10s buffer length, 5s hop, exact 0..40s timestamps, and 50% adjacent overlap
def test_03_04_05_06_schedule_40s_timestamps_and_50pct_overlap() -> None:
    q = _make_dummy_queue(start_worker=False)
    # Use window_10s norm to also verify raw ring-buffer 50% overlap directly
    rt = ModeBStreamingRuntime(q, norm_mode="window_10s")
    rt.start_session("sched_40s", anchor_unix=2000.0, fold=0)

    rng = np.random.default_rng(202)
    # Stream 40 seconds in 1-second increments and check exact schedule from Section 6
    emitted_at_sec: dict[int, int] = {}
    raw_64_snapshots: list[np.ndarray] = []

    for sec in range(1, 41):
        t_start = 2000.0 + (sec - 1)
        eeg_1s = rng.normal(0.0, 2e-5, size=(EEG_FS_RAW, 6))
        aud_1s = rng.normal(0.0, 0.05, size=(N_SPEAKERS, AUDIO_FS_RAW))
        n1 = rt.push_eeg_chunk(eeg_1s, t_start)
        n2 = rt.push_synchronized_audio_chunks(aud_1s, t_start)
        tot_new = n1 + n2
        emitted_at_sec[sec] = tot_new
        if tot_new > 0:
            raw_64_snapshots.append(rt.eeg_ring.read_window_ending_at(rt.eeg_ring.total_written, WINDOW_SAMPLES_64HZ))
        while q.drain_one_sync() is not None:
            pass

    # At T=1s and T=5s: incomplete (<10s), 0 windows emitted
    assert emitted_at_sec[1] == 0
    assert emitted_at_sec[5] == 0
    for s in range(1, 10):
        assert emitted_at_sec[s] == 0

    # At T=10, 15, 20, 25, 30, 35, 40s: exactly 1 window emitted each (7 windows total)
    expected_spans = [(0.0, 10.0), (5.0, 15.0), (10.0, 20.0), (15.0, 25.0), (20.0, 30.0), (25.0, 35.0), (30.0, 40.0)]
    for s in (10, 15, 20, 25, 30, 35, 40):
        assert emitted_at_sec[s] == 1

    decisions = q.get_emitted_decisions()
    assert len(decisions) == 7
    for idx, (ev, (st_s, en_s)) in enumerate(zip(decisions, expected_spans)):
        assert ev.eeg_window_tc.shape == (WINDOW_SAMPLES_64HZ, 6)
        assert ev.qmatch_cands.shape == (N_SPEAKERS, WINDOW_SAMPLES_64HZ, 8)
        assert abs(ev.window_start_sec - st_s) < 1e-9
        assert abs(ev.window_end_sec - en_s) < 1e-9
        assert abs(ev.window_start_unix - (2000.0 + st_s)) < 1e-9
        assert abs(ev.window_end_unix - (2000.0 + en_s)) < 1e-9
        if idx > 0:
            # Verify exact 50% (320-sample) overlap between adjacent 64 Hz ring-buffer windows
            prev_w = raw_64_snapshots[idx - 1]
            curr_w = raw_64_snapshots[idx]
            np.testing.assert_array_equal(prev_w[HOP_SAMPLES_64HZ:], curr_w[:HOP_SAMPLES_64HZ])


# 7 & 8. Filter-state continuity and chunk-size invariance across irregular prime chunk sizes
def test_07_08_filter_state_continuity_and_chunk_size_invariance() -> None:
    rng = np.random.default_rng(303)
    eeg_full = rng.normal(0.0, 3e-5, size=(7500, 6))       # 15.0s @ 500 Hz
    aud_full = rng.normal(0.0, 0.05, size=(4, 240_000))    # 15.0s @ 16 kHz

    # Direct single-shot scipy sosfilt reference with causal sosfilt_zi steady-state init
    from scipy.signal import sosfilt_zi

    b_n, a_n = iirnotch(60.0 / (EEG_FS_RAW / 2.0), Q=30.0)
    n_sos = tf2sos(b_n, a_n)
    bp_sos = butter(4, [1.0 / 250.0, 40.0 / 250.0], btype="band", output="sos")
    n_zi = sosfilt_zi(n_sos)[:, :, None] * eeg_full[0][None, None, :]
    ref_notch, _ = sosfilt(n_sos, eeg_full, axis=0, zi=n_zi)
    bp_zi = sosfilt_zi(bp_sos)[:, :, None] * ref_notch[0][None, None, :]
    ref_iir, _ = sosfilt(bp_sos, ref_notch, axis=0, zi=bp_zi)
    ref_resamp = StatefulPolyphaseResampler(EEG_FS_RAW, TARGET_FS, 6, span_sec=0.064).process(ref_iir)

    # Irregular prime-sized chunks for EEG
    eeg_proc = StatefulCausalEEGPreprocessor(norm_mode="rolling_30s")
    chunks_out = []
    pos = 0
    step_cycle = [13, 71, 257, 1, 509, 89]
    ci = 0
    while pos < eeg_full.shape[0]:
        st = step_cycle[ci % len(step_cycle)]
        ci += 1
        y = eeg_proc.process_chunk(eeg_full[pos : pos + st])
        if y.shape[0] > 0:
            chunks_out.append(y)
        pos += st
    cat_eeg_64 = np.concatenate(chunks_out, axis=0)
    assert cat_eeg_64.shape == (960, 6)
    np.testing.assert_allclose(cat_eeg_64, ref_resamp, rtol=1e-5, atol=1e-6)

    # Full end-to-end Mode B runtime chunk-size invariance: 50 ms chunks vs 250 ms chunks vs async per-stream
    def _run_with_chunks(eeg_ms: float, aud_ms: float, use_single_stream_aud: bool):
        q = _make_dummy_queue(start_worker=False)
        # Share exact model weights between runs
        torch.manual_seed(77)
        q.models_by_fold[0] = build_frozen_h1b_model(torch.device("cpu"))
        rt = ModeBStreamingRuntime(q, norm_mode="rolling_30s")
        rt.start_session("inv_test", anchor_unix=5000.0, fold=0, base_global_window_index=10)

        e_step = int(round((eeg_ms / 1000.0) * EEG_FS_RAW))
        a_step = int(round((aud_ms / 1000.0) * AUDIO_FS_RAW))
        for p in range(0, eeg_full.shape[0], e_step):
            rt.push_eeg_chunk(eeg_full[p : p + e_step], 5000.0 + p / float(EEG_FS_RAW))
        for p in range(0, aud_full.shape[1], a_step):
            ts_a = 5000.0 + p / float(AUDIO_FS_RAW)
            if use_single_stream_aud:
                for k in range(4):
                    rt.push_audio_chunk(k, aud_full[k, p : p + a_step], ts_a)
            else:
                rt.push_synchronized_audio_chunks(aud_full[:, p : p + a_step], ts_a)
        while q.drain_one_sync() is not None:
            pass
        return q.get_emitted_decisions()

    ev_50 = _run_with_chunks(50.0, 50.0, False)
    ev_250 = _run_with_chunks(250.0, 250.0, False)
    ev_async = _run_with_chunks(40.0, 80.0, True)

    assert len(ev_50) == len(ev_250) == len(ev_async) == 2
    for i in range(2):
        np.testing.assert_allclose(ev_50[i].slot_logits, ev_250[i].slot_logits, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(ev_50[i].slot_logits, ev_async[i].slot_logits, rtol=1e-4, atol=1e-5)


# 9, 10 & 11. Timestamp alignment, missing packet gap handling, and out-of-order handling
def test_09_10_11_timestamp_alignment_gaps_and_out_of_order() -> None:
    rng = np.random.default_rng(404)
    q = _make_dummy_queue(start_worker=False)

    # 9. Auto-latch anchor_unix when anchor_unix=None and streams start at staggered times
    rt_auto = ModeBStreamingRuntime(q)
    rt_auto.start_session("auto_latch", anchor_unix=None)
    rt_auto.push_eeg_chunk(rng.normal(0, 1e-5, (250, 6)), 100.00)
    for k in range(4):
        rt_auto.push_audio_chunk(k, rng.normal(0, 0.02, (8000,)), 100.00 + 0.02 * k)
    assert rt_auto.anchor_unix is not None
    assert abs(rt_auto.anchor_unix - 100.06) < 1e-7

    # 10a. Missing packet gap (>25 ms) under strict 'raise' policy must NOT silently interpolate
    rt_strict = ModeBStreamingRuntime(q, gap_policy="raise", max_gap_sec=0.025)
    rt_strict.start_session("gap_strict", anchor_unix=1000.0)
    rt_strict.push_eeg_chunk(np.zeros((50, 6)), 1000.0)  # covers [1000.0, 1000.1)
    with pytest.raises(StreamTimestampError, match="Missing packet gap"):
        rt_strict.push_eeg_chunk(np.zeros((50, 6)), 1000.25)  # 150 ms missing gap!

    # 10b. Missing packet gap under 'record_and_halt' records incident and emits 0 corrupted windows
    rt_halt = ModeBStreamingRuntime(q, gap_policy="record_and_halt", max_gap_sec=0.025)
    rt_halt.start_session("gap_halt", anchor_unix=1000.0)
    rt_halt.push_eeg_chunk(np.zeros((2500, 6)), 1000.0)  # 5s
    rt_halt.push_eeg_chunk(np.zeros((2500, 6)), 1005.5)  # 500 ms gap
    rt_halt.push_synchronized_audio_chunks(np.zeros((4, 160_000)), 1000.0)
    assert len(rt_halt.gap_events) == 1
    assert rt_halt._halted_on_gap is True

    # 11. Out-of-order / backward timestamp detection ('raise' vs 'drop_late')
    rt_ooo = ModeBStreamingRuntime(q, out_of_order_policy="raise")
    rt_ooo.start_session("ooo_strict", anchor_unix=1000.0)
    rt_ooo.push_eeg_chunk(np.zeros((100, 6)), 1000.0)  # expects 1000.2 next
    with pytest.raises(StreamTimestampError, match="Out-of-order"):
        rt_ooo.push_eeg_chunk(np.zeros((100, 6)), 1000.05)

    rt_drop = ModeBStreamingRuntime(q, out_of_order_policy="drop_late")
    rt_drop.start_session("ooo_drop", anchor_unix=1000.0)
    rt_drop.push_eeg_chunk(np.ones((100, 6)) * 1e-5, 1000.0)  # [1000.0, 1000.2)
    # Duplicate packet covering [1000.1, 1000.3): first 50 samples overlapped, last 50 new
    rt_drop.push_eeg_chunk(np.ones((100, 6)) * 1e-5, 1000.1)
    assert len(rt_drop.out_of_order_events) == 1
    assert abs(rt_drop._eeg_expected_ts - 1000.3) < 1e-7


# 12. Queue overflow behavior ('drop_oldest' and 'reject_newest')
def test_12_bounded_queue_overflow_policies() -> None:
    def _dummy_work(seq_id: int) -> QueuedWindowWorkItem:
        now = time.perf_counter()
        return QueuedWindowWorkItem(
            window_seq_id=seq_id,
            session_id="q_sess",
            session_window_pos=seq_id,
            fold=0,
            global_window_index=seq_id,
            window_start_sec=seq_id * 5.0,
            window_end_sec=seq_id * 5.0 + 10.0,
            window_start_unix=1000.0 + seq_id * 5.0,
            window_end_unix=1010.0 + seq_id * 5.0,
            eeg_window_tc=np.zeros((640, 6), dtype=np.float32),
            audio_windows_ktm=np.ones((4, 640, 8), dtype=np.float32),
            perm_slot_to_spk=np.arange(4, dtype=np.int64),
            eeg_info={"detected_bads": []},
            window_arrival_wall_ts=now,
            window_ready_wall_ts=now,
            ingest_dsp_timings_ms={},
        )

    # drop_oldest with maxsize=2
    q_old = _make_dummy_queue(start_worker=False, maxsize=2, overflow_policy="drop_oldest")
    assert q_old.enqueue(_dummy_work(0)) is True
    assert q_old.enqueue(_dummy_work(1)) is True
    assert q_old.enqueue(_dummy_work(2)) is True  # evicts seq 0
    assert len(q_old.dropped_windows) == 1
    assert q_old.dropped_windows[0]["window_seq_id"] == 0
    assert q_old.dropped_windows[0]["reason"] == "queue_full_drop_oldest"
    ev1 = q_old.drain_one_sync()
    ev2 = q_old.drain_one_sync()
    assert ev1 is not None and ev1.window_seq_id == 1
    assert ev2 is not None and ev2.window_seq_id == 2

    # reject_newest with maxsize=2
    q_new = _make_dummy_queue(start_worker=False, maxsize=2, overflow_policy="reject_newest")
    assert q_new.enqueue(_dummy_work(0)) is True
    assert q_new.enqueue(_dummy_work(1)) is True
    assert q_new.enqueue(_dummy_work(2)) is False  # rejects seq 2
    assert len(q_new.dropped_windows) == 1
    assert q_new.dropped_windows[0]["window_seq_id"] == 2
    assert q_new.dropped_windows[0]["reason"] == "queue_full_reject_newest"


# 13. Session reset clears all filter, resampler, normalizer, ring-buffer, and aggregator states
def test_13_session_reset_complete_state_isolation() -> None:
    rng = np.random.default_rng(505)
    eeg_clean = rng.normal(0.0, 2e-5, size=(5000, 6))
    aud_clean = rng.normal(0.0, 0.04, size=(4, 160_000))

    q = _make_dummy_queue(start_worker=False)
    rt = ModeBStreamingRuntime(q, norm_mode="rolling_30s")

    # Run 1 on fresh instance
    rt.start_session("s1", anchor_unix=100.0, fold=0, base_global_window_index=0)
    rt.push_eeg_chunk(eeg_clean, 100.0)
    rt.push_synchronized_audio_chunks(aud_clean, 100.0)
    ev_fresh = q.drain_one_sync()
    assert ev_fresh is not None

    # Contaminate state heavily with large artifacts
    rt.push_eeg_chunk(rng.normal(0.0, 0.05, size=(5000, 6)), 110.0)
    rt.push_synchronized_audio_chunks(rng.normal(0.0, 5.0, size=(4, 160_000)), 110.0)
    _ = q.drain_one_sync()
    _ = q.drain_one_sync()

    # Reset and replay exact same clean 10s signal -> must be bit-identical!
    rt.start_session("s1", anchor_unix=100.0, fold=0, base_global_window_index=0)
    rt.push_eeg_chunk(eeg_clean, 100.0)
    rt.push_synchronized_audio_chunks(aud_clean, 100.0)
    ev_after_reset = q.drain_one_sync()
    assert ev_after_reset is not None
    np.testing.assert_array_equal(ev_fresh.eeg_window_tc, ev_after_reset.eeg_window_tc)
    np.testing.assert_array_equal(ev_fresh.slot_logits, ev_after_reset.slot_logits)
    np.testing.assert_array_equal(ev_fresh.canonical_logits, ev_after_reset.canonical_logits)


# 14, 15 & 16. Zero label leakage, slot-permutation canonical speaker invariance, and aggregation
def test_14_15_16_no_label_leakage_canonical_mapping_and_aggregation() -> None:
    import inspect

    # 14. Static API audit: no ground-truth label argument exists anywhere in inference or replay path
    for fn in (
        ModeBStreamingRuntime.start_session,
        ModeBStreamingRuntime.push_eeg_chunk,
        ModeBStreamingRuntime.push_audio_chunk,
        ModeBStreamingRuntime.push_synchronized_audio_chunks,
        OnlinePredictionAggregator.update,
        replay_trial_packets,
    ):
        sig_params = set(inspect.signature(fn).parameters.keys())
        forbidden = {"attended_speaker", "att_spk", "att_idx", "true_slot", "true_speaker", "label", "y"}
        assert sig_params.isdisjoint(forbidden), f"Label parameter leaked into {fn}: {sig_params & forbidden}"

    # 15. Canonical speaker prediction is invariant to candidate slot permutation
    dev = torch.device("cpu")
    torch.manual_seed(99)
    model = build_frozen_h1b_model(dev)
    rng = np.random.default_rng(606)
    eeg_w = rng.normal(0.0, 1.0, size=(640, 6)).astype(np.float32)
    aud_w = rng.normal(0.0, 1.0, size=(4, 640, 8)).astype(np.float32)

    perms_to_test = [
        np.array([0, 1, 2, 3], dtype=np.int64),
        np.array([3, 1, 0, 2], dtype=np.int64),
        np.array([2, 3, 1, 0], dtype=np.int64),
    ]
    canon_results = []
    for p in perms_to_test:
        q = BoundedInferenceQueue({0: model}, dev, start_worker=False)
        now = time.perf_counter()
        q.enqueue(
            QueuedWindowWorkItem(
                window_seq_id=0, session_id="perm_s", session_window_pos=0, fold=0,
                global_window_index=0, window_start_sec=0.0, window_end_sec=10.0,
                window_start_unix=0.0, window_end_unix=10.0, eeg_window_tc=eeg_w,
                audio_windows_ktm=aud_w, perm_slot_to_spk=p, eeg_info={},
                window_arrival_wall_ts=now, window_ready_wall_ts=now, ingest_dsp_timings_ms={},
            )
        )
        ev = q.drain_one_sync()
        assert ev is not None
        canon_results.append(ev.canonical_logits)

    np.testing.assert_allclose(canon_results[0], canon_results[1], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(canon_results[0], canon_results[2], rtol=1e-5, atol=1e-5)

    # 16. Aggregation: R2 cumulative sum vs non-overlapping disjoint sum vs EWMA attention switch
    agg = OnlinePredictionAggregator(n_speakers=4, ewma_alpha=0.6)
    # pos 0 [0,10]: spk 1 strong
    r0 = agg.update(np.array([3.0, 0.0, 0.0, 0.0]), np.array([1, 0, 2, 3]), window_pos_in_session=0)
    assert r0["window_pred_speaker"] == 1 and r0["cumulative_pred_speaker"] == 1
    # pos 1 [5,15] (overlapping odd pos): spk 2 spike -> enters cumulative_sum, excluded from non_overlapping_sum
    r1 = agg.update(np.array([0.0, 0.0, 5.0, 0.0]), np.array([0, 1, 2, 3]), window_pos_in_session=1)
    assert r1["cumulative_pred_speaker"] == 2
    assert r1["non_overlapping_pred_speaker"] == 1
    # Subsequent windows switch strongly to spk 3 -> EWMA adapts faster than cumulative sum
    for pos in range(2, 6):
        r_sw = agg.update(np.array([0.0, 0.0, 0.0, 2.2]), np.array([0, 1, 2, 3]), window_pos_in_session=pos)
    assert r_sw["ewma_pred_speaker"] == 3


# 17. Strict counterfactual proof: NO future samples after T ever enter prediction at T
def test_17_strict_counterfactual_no_future_sample_leakage() -> None:
    rng = np.random.default_rng(707)
    # 20 seconds total: [0, 10s] identical between A and B; (10s, 20s] has massive 1000x shock in B
    eeg_a = rng.normal(0.0, 2e-5, size=(10_000, 6))
    aud_a = rng.normal(0.0, 0.04, size=(4, 320_000))

    eeg_b = eeg_a.copy()
    aud_b = aud_a.copy()
    eeg_b[5000:] = rng.normal(0.0, 0.05, size=(5000, 6)) + 0.02
    aud_b[:, 160_000:] = rng.normal(0.0, 10.0, size=(4, 160_000))

    def _stream_20s(eeg_x: np.ndarray, aud_x: np.ndarray, norm_mode: str):
        dev = torch.device("cpu")
        torch.manual_seed(123)
        q = BoundedInferenceQueue({0: build_frozen_h1b_model(dev)}, dev, start_worker=False)
        rt = ModeBStreamingRuntime(q, norm_mode=norm_mode)
        rt.start_session("cf_test", anchor_unix=3000.0, fold=0, base_global_window_index=0)
        # Stream in 100 ms packets
        for step in range(200):
            ts = 3000.0 + step * 0.1
            rt.push_eeg_chunk(eeg_x[step * 50 : (step + 1) * 50], ts)
            rt.push_synchronized_audio_chunks(aud_x[:, step * 1600 : (step + 1) * 1600], ts)
            while q.drain_one_sync() is not None:
                pass
        return q.get_emitted_decisions()

    for nmode in ("rolling_30s", "window_10s", "expanding", "ewma"):
        evs_a = _stream_20s(eeg_a, aud_a, nmode)
        evs_b = _stream_20s(eeg_b, aud_b, nmode)
        assert len(evs_a) == len(evs_b) == 3
        # Window 0 ([0, 10s]) MUST be bit-for-bit identical regardless of what happens after 10.000s!
        np.testing.assert_array_equal(evs_a[0].eeg_window_tc, evs_b[0].eeg_window_tc)
        np.testing.assert_array_equal(evs_a[0].qmatch_cands, evs_b[0].qmatch_cands)
        np.testing.assert_array_equal(evs_a[0].slot_logits, evs_b[0].slot_logits)
        np.testing.assert_array_equal(evs_a[0].canonical_logits, evs_b[0].canonical_logits)


# 18. Deterministic replay simulator, background worker thread, and Script 30 Mode A vs B integration
def test_18_reproducible_replay_and_script_30_end_to_end(tmp_path: Path) -> None:
    m27 = _load_script("scripts/27_realtime_replay.py", "m27_for_mode_b_test")
    m28 = _load_script("scripts/28_benchmark_h1b.py", "m28_for_mode_b_test")
    m30 = _load_script("scripts/30_realtime_streaming_mode_b.py", "m30_mode_b_test")

    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    for f in (0, 1):
        torch.manual_seed(42 + f)
        m = build_frozen_h1b_model(torch.device("cpu"))
        torch.save(m.state_dict(), ckpt_dir / f"fold_{f:02d}.pt")

    raw_trial = m28._make_synthetic_raw_trial(seed=31)
    fake_meta = {
        "trials": pd.DataFrame([
            {"trial_id": "eval_001", "kind": "main", "attended_speaker": 1},
            {"trial_id": "eval_002", "kind": "main", "attended_speaker": 2},
        ]),
        "audio_layout": raw_trial["audio_layout"],
    }
    fake_folds = [
        {"fold": 0, "setting": "within", "train_trials": ["eval_002"], "test_trials": ["eval_001"]},
        {"fold": 1, "setting": "within", "train_trials": ["eval_001"], "test_trials": ["eval_002"]},
    ]
    fake_tjson = {
        "align": {"anchor_unix": 1000.5, "end_unix": 1030.5, "overlap_sec": 30.0},
        "eeg": {"first_sample_unix": 1000.0, "t0_internal_sec": 0.0},
        "audio": {
            "t0_unix": 1000.0,
            "devices": [
                {"device_id_raw": 6, "playback_start_unix": 1000.0},
                {"device_id_raw": 5, "playback_start_unix": 1000.05},
                {"device_id_raw": 3, "playback_start_unix": 1000.10},
            ],
        },
    }
    raw_eeg_ret = {
        "eeg_raw": raw_trial["eeg_raw"],
        "ch_names": raw_trial["ch_names"],
        "t_sec": raw_trial["t_sec"],
    }

    # First run Mode A R0 to generate a real Mode A output directory for side-by-side comparison
    out_a = tmp_path / "mode_a_r0"
    with (
        patch.object(m27, "load_within_splits", return_value=fake_folds),
        patch.object(m27, "load_metadata_bundle", return_value=fake_meta),
        patch.object(m27, "fetch_json_file", return_value={"eval_001": {}, "eval_002": {}}),
        patch.object(m27, "load_timing_json", return_value=fake_tjson),
        patch.object(m27, "load_eeg_trial", return_value=raw_eeg_ret),
        patch.object(m27, "load_trial_audio_files", return_value=raw_trial["audio_files"]),
    ):
        m27.run_realtime_replay(m27.parse_args([
            "--ckpt-dir", str(ckpt_dir),
            "--tier", "R0",
            "--device", "cpu",
            "--folds", "0", "1",
            "--subjects", "S01", "S02", "S03",
            "--no-prefetch",
            "--n-perm", "50",
            "--n-boot", "50",
            "--out-dir", str(out_a),
        ]))

    # Run Mode B twice with background queue worker + async jittered packets -> verify exact reproducibility
    out_b1 = tmp_path / "mode_b_run1"
    out_b2 = tmp_path / "mode_b_run2"
    common_args = [
        "--ckpt-dir", str(ckpt_dir),
        "--mode-a-dir", str(out_a),
        "--tier", "R0",
        "--pace-mode", "fast",
        "--device", "cpu",
        "--folds", "0", "1",
        "--subjects", "S01", "S02", "S03",
        "--eeg-chunk-ms", "40",
        "--audio-chunk-ms", "64",
        "--async-audio",
        "--arrival-jitter-ms", "5.0",
        "--no-prefetch",
        "--n-perm", "50",
        "--n-boot", "50",
    ]
    for target_out in (out_b1, out_b2):
        with (
            patch.object(m30, "load_within_splits", return_value=fake_folds),
            patch.object(m30, "load_metadata_bundle", return_value=fake_meta),
            patch.object(m30, "fetch_json_file", return_value={"eval_001": {}, "eval_002": {}}),
            patch.object(m30, "load_timing_json", return_value=fake_tjson),
            patch.object(m30, "load_eeg_trial", return_value=raw_eeg_ret),
            patch.object(m30, "load_trial_audio_files", return_value=raw_trial["audio_files"]),
        ):
            res_b = m30.run_mode_b_streaming(m30.parse_args([*common_args, "--out-dir", str(target_out)]))

    for req_file in (
        "run_manifest.json",
        "predictions_mode_b.csv",
        "accuracy_metrics_mode_b.csv",
        "latency_and_queue_by_stage.csv",
        "queue_summary.json",
        "warmup_by_window_position.csv",
        "power_trace.csv",
        "resource_summary.json",
        "mode_a_vs_mode_b_comparison.json",
        "MODE_B_REALTIME_BENCHMARK_REPORT.md",
    ):
        assert (out_b1 / req_file).exists(), f"Missing Mode B deliverable: {req_file}"

    df1 = pd.read_csv(out_b1 / "predictions_mode_b.csv")
    df2 = pd.read_csv(out_b2 / "predictions_mode_b.csv")
    assert len(df1) == 15
    pd.testing.assert_series_equal(df1["pred_speaker"], df2["pred_speaker"])
    pd.testing.assert_series_equal(df1["window_index"], df2["window_index"])
    assert res_b["mode_a_comparison"]["n_shared_windows"] == 15


# 19. Pre-anchor warm-up initializes BOTH IIR states and polyphase FIR resampler history
def test_19_pre_anchor_warmup_initializes_iir_and_fir_resampler_states() -> None:
    rng = np.random.default_rng(19)
    ep = StatefulCausalEEGPreprocessor()
    ap = StatefulCausalGammatonePreprocessor()

    pre_eeg = rng.normal(0.0, 1e-4, size=(250, 6))  # 0.5 s @ 500 Hz
    act_eeg = rng.normal(0.0, 1e-4, size=(15_000, 6))  # 30.0 s @ 500 Hz
    out_pre_e = ep.process_chunk(pre_eeg, emit_64hz=False)
    assert out_pre_e.shape == (0, 6)
    assert ep.resampler.total_in_samples == 250
    assert np.any(ep.resampler._history != 0.0)
    out_act_e = ep.process_chunk(act_eeg, emit_64hz=True)
    assert out_act_e.shape == (1920, 6)

    pre_aud = rng.normal(0.0, 0.05, size=(4, 8_000))  # 0.5 s @ 16 kHz
    act_aud = rng.normal(0.0, 0.05, size=(4, 480_000))  # 30.0 s @ 16 kHz
    out_pre_a = ap.process_synchronized_chunk(pre_aud, emit_64hz=False)
    assert all(x.shape == (0, 8) for x in out_pre_a)
    for k in range(4):
        assert ap.resamplers[k].total_in_samples == 8_000
        assert np.any(ap.resamplers[k]._history != 0.0)
    out_act_a = ap.process_synchronized_chunk(act_aud, emit_64hz=True)
    assert all(x.shape == (1920, 8) for x in out_act_a)


# 20. Live checkpoint policies operate without test-fold metadata
def test_20_live_checkpoint_policies_without_fold_metadata() -> None:
    dev = torch.device("cpu")
    torch.manual_seed(11)
    m0 = build_frozen_h1b_model(dev)
    torch.manual_seed(22)
    m1 = build_frozen_h1b_model(dev)
    models = {0: m0, 1: m1}

    rng = np.random.default_rng(20)
    eeg_w = rng.normal(0.0, 1.0, size=(640, 6)).astype(np.float32)
    aud_w = rng.uniform(0.0, 1.0, size=(4, 640, 8)).astype(np.float32)
    perm = np.array([0, 1, 2, 3], dtype=np.int64)

    evs_by_policy = {}
    for pol in ("single_fold", "ensemble_mean_logits", "ensemble_mean_probs"):
        q = BoundedInferenceQueue(
            models, dev, checkpoint_policy=pol, live_fold=1, start_worker=False
        )
        rt = ModeBStreamingRuntime(q)
        rt.start_session("live_sess", anchor_unix=1000.0, fold=None)
        assert rt.fold == 1
        q.enqueue(
            QueuedWindowWorkItem(
                session_id="live_sess", window_seq_id=0, fold=999, session_window_pos=0, global_window_index=0,
                window_start_sec=0.0, window_end_sec=10.0, window_start_unix=1000.0, window_end_unix=1010.0,
                eeg_window_tc=eeg_w, audio_windows_ktm=aud_w, perm_slot_to_spk=perm,
                eeg_info={}, window_arrival_wall_ts=0.0, window_ready_wall_ts=0.0, ingest_dsp_timings_ms={},
            )
        )
        ev = q.drain_one_sync()
        assert ev is not None and np.all(np.isfinite(ev.canonical_logits))
        evs_by_policy[pol] = ev.canonical_logits

    assert not np.allclose(evs_by_policy["single_fold"], evs_by_policy["ensemble_mean_logits"])


# 21. Warm-up sensitivity & complete-path differential delay script validation
def test_21_mode_b_warmup_and_differential_delay_validation() -> None:
    m31 = _load_script("scripts/31_validate_mode_b_dsp.py", "m31_val_test")
    w_rows = m31.measure_warmup_distortion(warmup_durations_sec=(0.0, 0.5, 1.0), active_sec=4.0)
    assert len(w_rows) == 3
    assert w_rows[2]["eeg_first2s_rms_diff"] <= w_rows[0]["eeg_first2s_rms_diff"] + 1e-6

    d_rows = m31.measure_complete_path_differential_delay(mod_freqs_hz=(2.0, 4.0), dur_sec=8.0)
    assert len(d_rows) == 2
    assert len(d_rows[0]["diff_delay_audio_minus_eeg_ms_by_band"]) == 8
