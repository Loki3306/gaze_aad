"""Mode B continuous streaming ingestion, ring buffers, bounded inference queue, and aggregator.

Implements genuine causal, real-time 6-channel EEG + 4-stream audio Auditory Attention Decoding
using frozen H1b `RefCAADModel` checkpoints without retraining or modifying weights.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import threading
import time
from typing import Any, Callable, Sequence

import numpy as np
import torch

from src.deployment.causal_dsp import (
    StatefulCausalEEGPreprocessor,
    StatefulCausalGammatonePreprocessor,
    apply_causal_window_candidate_transforms,
)
from src.deployment.h1b_runtime import (
    FROZEN_H1B_CHANNELS,
    FROZEN_H1B_CONFIG,
    sync_accelerator,
    validate_hardware_stream_spec,
)
from src.models.ref_c_aad import RefCAADModel
from src.preprocessing.audio_preprocessing import AUDIO_FS_RAW, N_SPEAKERS
from src.preprocessing.eeg_preprocessing import EEG_FS_RAW, TARGET_FS

WINDOW_SAMPLES_64HZ = 640  # 10.0s * 64 Hz
HOP_SAMPLES_64HZ = 320     # 5.0s * 64 Hz


class StreamTimestampError(RuntimeError):
    """Raised on invalid, backward/out-of-order, or missing packet timestamps under strict policy."""


class RingBuffer2D:
    """Preallocated circular 2D buffer `(capacity, n_channels)` avoiding historical array copies."""

    def __init__(self, capacity: int, n_channels: int, dtype: Any = np.float32) -> None:
        if capacity <= 0 or n_channels <= 0:
            raise ValueError(f"Invalid RingBuffer2D dimensions ({capacity}, {n_channels})")
        self.capacity = int(capacity)
        self.n_channels = int(n_channels)
        self.dtype = dtype
        self._buf = np.zeros((self.capacity, self.n_channels), dtype=self.dtype)
        self._write_pos = 0
        self.total_written = 0

    @property
    def available_samples(self) -> int:
        return min(self.capacity, self.total_written)

    @property
    def oldest_global_index(self) -> int:
        return max(0, self.total_written - self.capacity)

    def reset(self) -> None:
        self._buf.fill(0)
        self._write_pos = 0
        self.total_written = 0

    def append(self, samples_tc: np.ndarray) -> None:
        x = np.asarray(samples_tc, dtype=self.dtype)
        if x.size == 0:
            return
        if x.ndim != 2 or x.shape[1] != self.n_channels:
            raise ValueError(f"Expected (N, {self.n_channels}), got {x.shape}")
        n = x.shape[0]
        if n >= self.capacity:
            self._buf[:] = x[-self.capacity :]
            self._write_pos = 0
            self.total_written += n
            return

        end = self._write_pos + n
        if end <= self.capacity:
            self._buf[self._write_pos : end] = x
        else:
            first = self.capacity - self._write_pos
            self._buf[self._write_pos :] = x[:first]
            self._buf[: end - self.capacity] = x[first:]
        self._write_pos = end % self.capacity
        self.total_written += n

    def read_window_ending_at(self, end_global_index: int, window_len: int = WINDOW_SAMPLES_64HZ) -> np.ndarray:
        """Read `[end_global_index - window_len, end_global_index)` as a contiguous `(window_len, C)` array."""
        end_idx = int(end_global_index)
        wlen = int(window_len)
        start_idx = end_idx - wlen
        if wlen <= 0 or wlen > self.capacity:
            raise ValueError(f"Invalid window_len={wlen} for capacity={self.capacity}")
        if end_idx > self.total_written or start_idx < self.oldest_global_index:
            raise IndexError(
                f"Requested slice [{start_idx}, {end_idx}) outside ring buffer range "
                f"[{self.oldest_global_index}, {self.total_written})"
            )

        offset_from_head = self.total_written - end_idx
        end_pos = (self._write_pos - offset_from_head) % self.capacity
        start_pos = (end_pos - wlen) % self.capacity

        if start_pos < end_pos:
            return self._buf[start_pos:end_pos].copy()
        # Wrap-around read
        out = np.empty((wlen, self.n_channels), dtype=self.dtype)
        first = self.capacity - start_pos
        out[:first] = self._buf[start_pos:]
        out[first:] = self._buf[:end_pos]
        return out


class OnlinePredictionAggregator:
    """Label-free canonical speaker prediction aggregator across successive streaming windows.

    Never accesses ground-truth labels. Tracks three separate causal aggregation rules:
    1. `cumulative_sum`: exact R2-comparable sum of canonical speaker logits across windows.
    2. `non_overlapping_sum`: sums only disjoint 10s windows (`window_pos % 2 == 0` at 5s hop),
       preventing 50%-overlap double-counting of interior 5s segments.
    3. `ewma`: exponentially weighted canonical logits (`alpha=0.5` default) for continuous
       sessions with potential attention switches.
    """

    def __init__(self, n_speakers: int = N_SPEAKERS, ewma_alpha: float = 0.5) -> None:
        if not (0.0 < ewma_alpha <= 1.0):
            raise ValueError(f"ewma_alpha must be in (0, 1], got {ewma_alpha}")
        self.n_speakers = int(n_speakers)
        self.ewma_alpha = float(ewma_alpha)
        self.n_windows = 0
        self.cumulative_sum_logits = np.zeros(self.n_speakers, dtype=np.float64)
        self.non_overlapping_sum_logits = np.zeros(self.n_speakers, dtype=np.float64)
        self.ewma_logits = np.zeros(self.n_speakers, dtype=np.float64)

    def reset(self) -> None:
        self.n_windows = 0
        self.cumulative_sum_logits.fill(0.0)
        self.non_overlapping_sum_logits.fill(0.0)
        self.ewma_logits.fill(0.0)

    @staticmethod
    def slots_to_canonical(slot_logits: np.ndarray, perm_slot_to_spk: np.ndarray) -> np.ndarray:
        lg = np.asarray(slot_logits, dtype=np.float64).reshape(-1)
        perm = np.asarray(perm_slot_to_spk, dtype=np.int64).reshape(-1)
        canon = np.empty_like(lg)
        canon[perm] = lg
        return canon

    @staticmethod
    def _softmax_1d(x: np.ndarray) -> np.ndarray:
        z = x - np.max(x)
        ez = np.exp(z)
        return (ez / np.sum(ez)).astype(np.float32)

    def update(
        self,
        slot_logits: np.ndarray,
        perm_slot_to_spk: np.ndarray,
        *,
        window_pos_in_session: int | None = None,
    ) -> dict[str, Any]:
        pos = self.n_windows if window_pos_in_session is None else int(window_pos_in_session)
        canon = self.slots_to_canonical(slot_logits, perm_slot_to_spk)
        win_probs = self._softmax_1d(canon)
        win_best = int(np.argmax(canon))

        self.cumulative_sum_logits += canon
        if pos % 2 == 0:
            self.non_overlapping_sum_logits += canon
        if self.n_windows == 0:
            self.ewma_logits = canon.copy()
        else:
            self.ewma_logits = self.ewma_alpha * canon + (1.0 - self.ewma_alpha) * self.ewma_logits
        self.n_windows += 1

        return {
            "canonical_logits": canon.astype(np.float32),
            "canonical_probs": win_probs,
            "window_pred_speaker": win_best,
            "cumulative_sum_logits": self.cumulative_sum_logits.astype(np.float32).copy(),
            "cumulative_probs": self._softmax_1d(self.cumulative_sum_logits / max(1, self.n_windows)),
            "cumulative_pred_speaker": int(np.argmax(self.cumulative_sum_logits)),
            "non_overlapping_sum_logits": self.non_overlapping_sum_logits.astype(np.float32).copy(),
            "non_overlapping_pred_speaker": int(np.argmax(self.non_overlapping_sum_logits)),
            "ewma_logits": self.ewma_logits.astype(np.float32).copy(),
            "ewma_probs": self._softmax_1d(self.ewma_logits),
            "ewma_pred_speaker": int(np.argmax(self.ewma_logits)),
        }


@dataclass
class QueuedWindowWorkItem:
    """Self-contained causal 10-second window payload placed onto the bounded inference queue."""

    window_seq_id: int
    session_id: str
    session_window_pos: int
    fold: int
    global_window_index: int
    window_start_sec: float
    window_end_sec: float
    window_start_unix: float
    window_end_unix: float
    eeg_window_tc: np.ndarray          # (640, 6) float32 causally referenced & normalized
    audio_windows_ktm: np.ndarray      # (4, 640, 8) float32 causally normalized per stream/band
    perm_slot_to_spk: np.ndarray       # (4,) int64 deterministic slot permutation (label-free)
    eeg_info: dict[str, Any]
    window_arrival_wall_ts: float
    window_ready_wall_ts: float
    ingest_dsp_timings_ms: dict[str, float]
    queue_depth_at_enqueue: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class StreamingDecisionEvent:
    """Timestamped prediction and end-to-end queue/latency telemetry emitted by Mode B."""

    window_seq_id: int
    session_id: str
    session_window_pos: int
    fold: int
    global_window_index: int
    window_start_sec: float
    window_end_sec: float
    window_start_unix: float
    window_end_unix: float
    slot_logits: np.ndarray
    couple_logits: np.ndarray
    slot_probs: np.ndarray
    perm_slot_to_spk: np.ndarray
    pred_slot: int
    pred_speaker: int
    canonical_logits: np.ndarray
    canonical_probs: np.ndarray
    cumulative_pred_speaker: int
    non_overlapping_pred_speaker: int
    ewma_pred_speaker: int
    qmatch_cands: np.ndarray
    eeg_window_tc: np.ndarray
    window_arrival_wall_ts: float
    window_ready_wall_ts: float
    processing_start_wall_ts: float
    processing_end_wall_ts: float
    decision_emission_wall_ts: float
    ingest_dsp_ms: float
    queue_wait_ms: float
    processing_duration_ms: float
    end_to_end_window_latency_ms: float
    queue_depth_at_enqueue: int
    queue_depth_at_dequeue: int
    deadline_budget_ms: float
    deadline_missed: bool
    cumulative_deadline_misses: int
    cumulative_dropped_windows: int
    stage_timings_ms: dict[str, float]
    detected_bads: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)


class BoundedInferenceQueue:
    """Real thread-safe bounded inference queue with background worker thread and overflow policies.

    Supported `overflow_policy`:
    - `'drop_oldest'`: evicts oldest waiting window when queue is full, recording drop metadata.
    - `'reject_newest'`: drops the incoming window when queue is full, recording drop metadata.
    - `'block'`: blocks producer until space is available in the queue.
    """

    def __init__(
        self,
        models_by_fold: dict[int, RefCAADModel],
        device: torch.device,
        *,
        maxsize: int = 8,
        overflow_policy: str = "drop_oldest",
        deadline_budget_ms: float = 5000.0,
        ewma_alpha: float = 0.5,
        checkpoint_policy: str = "fold_lookup",
        live_fold: int = 0,
        on_decision: Callable[[StreamingDecisionEvent], None] | None = None,
        start_worker: bool = True,
    ) -> None:
        if maxsize <= 0:
            raise ValueError(f"maxsize must be >= 1, got {maxsize}")
        if overflow_policy not in ("drop_oldest", "reject_newest", "block"):
            raise ValueError(f"Unknown overflow_policy '{overflow_policy}'")
        if checkpoint_policy not in ("fold_lookup", "single_fold", "ensemble_mean_logits", "ensemble_mean_probs"):
            raise ValueError(f"Unknown checkpoint_policy '{checkpoint_policy}'")

        self.models_by_fold = models_by_fold
        self.device = device
        self.maxsize = int(maxsize)
        self.overflow_policy = overflow_policy
        self.deadline_budget_ms = float(deadline_budget_ms)
        self.ewma_alpha = float(ewma_alpha)
        self.checkpoint_policy = checkpoint_policy
        self.live_fold = int(live_fold)
        self.on_decision = on_decision

        self._queue: deque[QueuedWindowWorkItem] = deque()
        self._cond = threading.Condition()
        self._in_flight = 0
        self._stopped = False

        self._aggregators: dict[str, OnlinePredictionAggregator] = {}
        self._emitted: list[StreamingDecisionEvent] = []
        self.dropped_windows: list[dict[str, Any]] = []
        self.deadline_miss_count = 0
        self.max_observed_queue_depth = 0
        self.total_enqueued = 0
        self.total_processed = 0
        self._worker_error: BaseException | None = None

        self._worker_thread: threading.Thread | None = None
        if start_worker:
            self.start()

    def start(self) -> None:
        with self._cond:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            self._stopped = False
            self._worker_thread = threading.Thread(
                target=self._worker_loop, name="ModeBInferenceWorker", daemon=True
            )
            self._worker_thread.start()

    def stop(self, timeout_sec: float = 10.0) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=timeout_sec)

    def reset_session_aggregator(self, session_id: str) -> None:
        with self._cond:
            if session_id in self._aggregators:
                self._aggregators[session_id].reset()

    def reset_all(self) -> None:
        """Reset all queued items, aggregators, and telemetry counters (requires idle queue)."""
        with self._cond:
            self._queue.clear()
            self._aggregators.clear()
            self._emitted.clear()
            self.dropped_windows.clear()
            self.deadline_miss_count = 0
            self.max_observed_queue_depth = 0
            self.total_enqueued = 0
            self.total_processed = 0
            self._worker_error = None

    def enqueue(self, item: QueuedWindowWorkItem) -> bool:
        """Enqueue a ready 10s window; returns True if accepted, False if rejected by policy."""
        with self._cond:
            if self._worker_error is not None:
                raise RuntimeError("Inference worker failed previously") from self._worker_error

            if len(self._queue) >= self.maxsize:
                if self.overflow_policy == "drop_oldest":
                    evicted = self._queue.popleft()
                    self.dropped_windows.append({
                        "window_seq_id": evicted.window_seq_id,
                        "global_window_index": evicted.global_window_index,
                        "session_id": evicted.session_id,
                        "window_start_sec": evicted.window_start_sec,
                        "window_end_sec": evicted.window_end_sec,
                        "reason": "queue_full_drop_oldest",
                        "dropped_at_wall_ts": time.perf_counter(),
                    })
                elif self.overflow_policy == "reject_newest":
                    self.dropped_windows.append({
                        "window_seq_id": item.window_seq_id,
                        "global_window_index": item.global_window_index,
                        "session_id": item.session_id,
                        "window_start_sec": item.window_start_sec,
                        "window_end_sec": item.window_end_sec,
                        "reason": "queue_full_reject_newest",
                        "dropped_at_wall_ts": time.perf_counter(),
                    })
                    return False
                else:  # block
                    while len(self._queue) >= self.maxsize and not self._stopped:
                        self._cond.wait(timeout=0.1)
                    if self._stopped:
                        return False

            depth = len(self._queue) + self._in_flight
            item.queue_depth_at_enqueue = depth
            self._queue.append(item)
            self.total_enqueued += 1
            self.max_observed_queue_depth = max(self.max_observed_queue_depth, len(self._queue) + self._in_flight)
            self._cond.notify()
            return True

    def drain_one_sync(self) -> StreamingDecisionEvent | None:
        """Deterministically process one queued item on the caller thread (when `start_worker=False`)."""
        with self._cond:
            if not self._queue:
                return None
            item = self._queue.popleft()
            q_depth_deq = len(self._queue)
            self._in_flight += 1
        try:
            ev = self._execute_item(item, q_depth_deq)
            with self._cond:
                self._emitted.append(ev)
                self.total_processed += 1
                self._in_flight -= 1
                self._cond.notify_all()
            if self.on_decision is not None:
                self.on_decision(ev)
            return ev
        except BaseException:
            with self._cond:
                self._in_flight -= 1
                self._cond.notify_all()
            raise

    def flush(self, timeout_sec: float = 60.0) -> None:
        """Block until the queue is empty and no window is in flight."""
        deadline = time.perf_counter() + float(timeout_sec)
        with self._cond:
            while (len(self._queue) > 0 or self._in_flight > 0) and self._worker_error is None:
                rem = deadline - time.perf_counter()
                if rem <= 0:
                    raise TimeoutError(
                        f"Timed out flushing inference queue (queued={len(self._queue)}, in_flight={self._in_flight})"
                    )
                self._cond.wait(timeout=min(0.1, rem))
            if self._worker_error is not None:
                raise RuntimeError("Inference worker raised an exception") from self._worker_error

    def get_emitted_decisions(self) -> list[StreamingDecisionEvent]:
        with self._cond:
            return list(self._emitted)

    def queue_summary(self) -> dict[str, Any]:
        with self._cond:
            return {
                "maxsize": self.maxsize,
                "overflow_policy": self.overflow_policy,
                "deadline_budget_ms": self.deadline_budget_ms,
                "total_enqueued": self.total_enqueued,
                "total_processed": self.total_processed,
                "dropped_window_count": len(self.dropped_windows),
                "dropped_windows": list(self.dropped_windows),
                "deadline_miss_count": self.deadline_miss_count,
                "max_observed_queue_depth": self.max_observed_queue_depth,
                "current_queue_depth": len(self._queue),
            }

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._stopped:
                    self._cond.wait(timeout=0.1)
                if not self._queue and self._stopped:
                    return
                item = self._queue.popleft()
                q_depth_deq = len(self._queue)
                self._in_flight += 1
                self._cond.notify_all()

            try:
                ev = self._execute_item(item, q_depth_deq)
                with self._cond:
                    self._emitted.append(ev)
                    self.total_processed += 1
                    self._in_flight -= 1
                    self._cond.notify_all()
                if self.on_decision is not None:
                    self.on_decision(ev)
            except BaseException as exc:
                with self._cond:
                    self._worker_error = exc
                    self._in_flight -= 1
                    self._cond.notify_all()
                return

    @torch.inference_mode()
    def _execute_item(self, item: QueuedWindowWorkItem, q_depth_deq: int) -> StreamingDecisionEvent:
        proc_start = time.perf_counter()
        if self.checkpoint_policy == "fold_lookup":
            active_models = [self.models_by_fold[item.fold]]
        elif self.checkpoint_policy == "single_fold":
            active_models = [self.models_by_fold[self.live_fold]]
        else:
            active_models = [self.models_by_fold[k] for k in sorted(self.models_by_fold.keys())]
        for m in active_models:
            m.eval()
        perm = np.asarray(item.perm_slot_to_spk, dtype=np.int64)

        # Stage 8 & 9: Window-level causal modulation equalization + per-band qmatch + slot permutation
        t0 = time.perf_counter()
        A_1 = item.audio_windows_ktm[np.newaxis, ...]
        from src.preprocessing.multiband_audio import (
            equalize_modulation_4_8_hz,
            quantile_match_multiband_candidates,
        )

        A_eq = equalize_modulation_4_8_hz(A_1, fs=float(TARGET_FS), low_hz=4.0, high_hz=8.0, taper_hz=1.0)
        mod_eq_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        A_qm = quantile_match_multiband_candidates(A_eq)
        A_perm = np.ascontiguousarray(A_qm[0, perm, :, :], dtype=np.float32)
        qmatch_ms = (time.perf_counter() - t0) * 1000.0

        _ = apply_causal_window_candidate_transforms  # kept exported for standalone DSP callers

        # Stage 10: Tensor transfer
        sync_accelerator(self.device)
        t0 = time.perf_counter()
        eeg_t = torch.from_numpy(np.ascontiguousarray(item.eeg_window_tc[np.newaxis, ...], dtype=np.float32)).to(
            self.device
        )
        aud_t = [
            torch.from_numpy(np.ascontiguousarray(A_perm[k : k + 1, :, :], dtype=np.float32)).to(self.device)
            for k in range(N_SPEAKERS)
        ]
        perm_t = torch.from_numpy(perm[np.newaxis, :]).to(device=self.device, dtype=torch.long)
        sync_accelerator(self.device)
        tensor_transfer_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 11 & 12: Frozen H1b encoder forward pass + coupling & spatial head scoring
        t0 = time.perf_counter()
        enc_pairs = [(m.encode({"eeg": eeg_t})["eeg"], m._encode_audio_bands(aud_t)) for m in active_models]
        sync_accelerator(self.device)
        model_forward_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        logits_list = []
        couple_list = []
        for m, (brain_enc, encs_mb) in zip(active_models, enc_pairs):
            c_log, _ = m.couple_from_encoded_audio_bands(brain_enc, encs_mb)
            s_log = m.spatial_heads["eeg"](brain_enc)
            logits_list.append(c_log + torch.gather(s_log, 1, perm_t))
            couple_list.append(c_log)
        couple_logits = torch.stack(couple_list, dim=0).mean(dim=0)
        if self.checkpoint_policy == "ensemble_mean_probs" and len(logits_list) > 1:
            mean_probs = torch.stack([torch.softmax(lg, dim=-1) for lg in logits_list], dim=0).mean(dim=0)
            logits = torch.log(torch.clamp(mean_probs, min=1e-12))
        else:
            logits = torch.stack(logits_list, dim=0).mean(dim=0)
        sync_accelerator(self.device)
        candidate_scoring_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 13: Softmax, readback, and canonical speaker aggregation
        t0 = time.perf_counter()
        probs_t = torch.softmax(logits, dim=-1)
        pred_slot = int(torch.argmax(logits, dim=-1).item())
        logits_np = logits.squeeze(0).cpu().numpy().astype(np.float32)
        couple_np = couple_logits.squeeze(0).cpu().numpy().astype(np.float32)
        probs_np = probs_t.squeeze(0).cpu().numpy().astype(np.float32)
        sync_accelerator(self.device)
        proc_end = time.perf_counter()

        with self._cond:
            agg = self._aggregators.get(item.session_id)
            if agg is None:
                agg = OnlinePredictionAggregator(n_speakers=N_SPEAKERS, ewma_alpha=self.ewma_alpha)
                self._aggregators[item.session_id] = agg
            agg_out = agg.update(logits_np, perm, window_pos_in_session=item.session_window_pos)
            emit_ts = time.perf_counter()
            final_decision_ms = (emit_ts - t0) * 1000.0

            ingest_dsp_ms = max(0.0, (item.window_ready_wall_ts - item.window_arrival_wall_ts) * 1000.0)
            queue_wait_ms = max(0.0, (proc_start - item.window_ready_wall_ts) * 1000.0)
            proc_dur_ms = max(0.0, (emit_ts - proc_start) * 1000.0)
            e2e_ms = max(0.0, (emit_ts - item.window_arrival_wall_ts) * 1000.0)

            missed = bool(e2e_ms > self.deadline_budget_ms)
            if missed:
                self.deadline_miss_count += 1
            cum_misses = self.deadline_miss_count
            cum_drops = len(self.dropped_windows)

        stage_ms = {
            **item.ingest_dsp_timings_ms,
            "queue_wait_ms": queue_wait_ms,
            "mod_eq_ms": mod_eq_ms,
            "qmatch_ms": qmatch_ms,
            "tensor_transfer_ms": tensor_transfer_ms,
            "model_forward_ms": model_forward_ms,
            "candidate_scoring_ms": candidate_scoring_ms,
            "final_decision_ms": final_decision_ms,
            "total_window_processing_ms": ingest_dsp_ms + proc_dur_ms,
            "end_to_end_window_latency_ms": e2e_ms,
        }

        return StreamingDecisionEvent(
            window_seq_id=item.window_seq_id,
            session_id=item.session_id,
            session_window_pos=item.session_window_pos,
            fold=item.fold,
            global_window_index=item.global_window_index,
            window_start_sec=item.window_start_sec,
            window_end_sec=item.window_end_sec,
            window_start_unix=item.window_start_unix,
            window_end_unix=item.window_end_unix,
            slot_logits=logits_np,
            couple_logits=couple_np,
            slot_probs=probs_np,
            perm_slot_to_spk=perm,
            pred_slot=pred_slot,
            pred_speaker=int(perm[pred_slot]),
            canonical_logits=agg_out["canonical_logits"],
            canonical_probs=agg_out["canonical_probs"],
            cumulative_pred_speaker=agg_out["cumulative_pred_speaker"],
            non_overlapping_pred_speaker=agg_out["non_overlapping_pred_speaker"],
            ewma_pred_speaker=agg_out["ewma_pred_speaker"],
            qmatch_cands=A_qm[0],
            eeg_window_tc=item.eeg_window_tc,
            window_arrival_wall_ts=item.window_arrival_wall_ts,
            window_ready_wall_ts=item.window_ready_wall_ts,
            processing_start_wall_ts=proc_start,
            processing_end_wall_ts=proc_end,
            decision_emission_wall_ts=emit_ts,
            ingest_dsp_ms=ingest_dsp_ms,
            queue_wait_ms=queue_wait_ms,
            processing_duration_ms=proc_dur_ms,
            end_to_end_window_latency_ms=e2e_ms,
            queue_depth_at_enqueue=item.queue_depth_at_enqueue,
            queue_depth_at_dequeue=q_depth_deq,
            deadline_budget_ms=self.deadline_budget_ms,
            deadline_missed=missed,
            cumulative_deadline_misses=cum_misses,
            cumulative_dropped_windows=cum_drops,
            stage_timings_ms=stage_ms,
            detected_bads=list(item.eeg_info.get("detected_bads", [])),
            metadata=dict(item.metadata),
        )


class ModeBStreamingRuntime:
    """Continuous, timestamp-synchronized causal Mode B streaming runtime for frozen H1b.

    Accepts independent or synchronized timestamped raw 500 Hz EEG chunks and 4x 16 kHz audio
    chunks, aligns them to a deterministic session `anchor_unix`, runs stateful causal filtering
    and resampling into 64 Hz ring buffers, and emits 10-second windows every 5 seconds onto
    a real `BoundedInferenceQueue`.
    """

    def __init__(
        self,
        inference_queue: BoundedInferenceQueue,
        *,
        ch_names: Sequence[str] = FROZEN_H1B_CHANNELS,
        eeg_fs_hz: float = float(EEG_FS_RAW),
        audio_fs_hz: float = float(AUDIO_FS_RAW),
        n_audio_streams: int = N_SPEAKERS,
        norm_mode: str = "rolling_30s",
        ref_mode: str = "good_subset_car",
        gammatone_backend: str = "cpu",
        ring_capacity_sec: float = 35.0,
        max_gap_sec: float = 0.025,
        out_of_order_tol_sec: float = 0.002,
        max_initial_skew_sec: float = 0.600,
        gap_policy: str = "raise",
        out_of_order_policy: str = "raise",
        initial_skew_policy: str = "pad_initial_skew",
        include_audio: bool = True,
    ) -> None:
        if gap_policy not in ("raise", "reset_session", "record_and_halt"):
            raise ValueError(f"Unknown gap_policy '{gap_policy}'")
        if out_of_order_policy not in ("raise", "drop_late"):
            raise ValueError(f"Unknown out_of_order_policy '{out_of_order_policy}'")
        if initial_skew_policy not in ("pad_initial_skew", "strict_zero_skew"):
            raise ValueError(f"Unknown initial_skew_policy '{initial_skew_policy}'")

        self.hw_validation = validate_hardware_stream_spec(
            ch_names=ch_names,
            eeg_fs_hz=eeg_fs_hz,
            audio_fs_hz=audio_fs_hz,
            n_audio_streams=n_audio_streams,
            strict=True,
        )
        self.queue = inference_queue
        self.ch_names = list(ch_names)
        self.norm_mode = norm_mode
        self.gammatone_backend = gammatone_backend
        self.max_gap_sec = float(max_gap_sec)
        self.out_of_order_tol_sec = float(out_of_order_tol_sec)
        self.max_initial_skew_sec = float(max_initial_skew_sec)
        self.gap_policy = gap_policy
        self.out_of_order_policy = out_of_order_policy
        self.initial_skew_policy = initial_skew_policy
        self.include_audio = bool(include_audio)

        self.eeg_preproc = StatefulCausalEEGPreprocessor(
            ch_names=self.ch_names, fs_in=EEG_FS_RAW, fs_out=TARGET_FS, norm_mode=norm_mode, ref_mode=ref_mode
        )
        self.aud_preproc: StatefulCausalGammatonePreprocessor | None = (
            StatefulCausalGammatonePreprocessor(
                n_streams=N_SPEAKERS,
                fs_in=AUDIO_FS_RAW,
                fs_out=TARGET_FS,
                norm_mode=norm_mode,
                backend=gammatone_backend,
                device=self.queue.device,
            )
            if self.include_audio
            else None
        )

        cap_64 = max(WINDOW_SAMPLES_64HZ * 2, int(round(float(ring_capacity_sec) * TARGET_FS)))
        self.eeg_ring = RingBuffer2D(capacity=cap_64, n_channels=len(FROZEN_H1B_CHANNELS), dtype=np.float32)
        self.aud_rings = (
            [
                RingBuffer2D(capacity=cap_64, n_channels=FROZEN_H1B_CONFIG["n_audio_bands"], dtype=np.float32)
                for _ in range(N_SPEAKERS)
            ]
            if self.include_audio
            else []
        )

        # Session state
        self.session_id: str = "session_0"
        self.fold: int = 0
        self.base_global_window_index: int | None = None
        self.session_metadata: dict[str, Any] = {}
        self.anchor_unix: float | None = None
        self._halted_on_gap = False

        self._eeg_expected_ts: float | None = None
        self._aud_expected_ts: list[float | None] = [None] * N_SPEAKERS
        self._pre_latch_eeg: list[tuple[np.ndarray, float, float]] = []
        self._pre_latch_aud: list[list[tuple[np.ndarray, float, float]]] = [[] for _ in range(N_SPEAKERS)]

        self._next_window_end_64 = WINDOW_SAMPLES_64HZ
        self._last_norm_end_64 = 0
        self._session_window_pos = 0
        self._global_window_seq = 0

        # Cumulative hop DSP timers reset on each emitted window
        self._hop_timers_ms: dict[str, float] = self._zero_hop_timers()
        self._last_packet_wall_ts: float = time.perf_counter()

        # Diagnostic incident logs
        self.gap_events: list[dict[str, Any]] = []
        self.out_of_order_events: list[dict[str, Any]] = []

    @staticmethod
    def _zero_hop_timers() -> dict[str, float]:
        return {
            "eeg_packet_rx_ms": 0.0,
            "audio_packet_rx_ms": 0.0,
            "sync_align_ms": 0.0,
            "eeg_preproc_ms": 0.0,
            "eeg_resample_ms": 0.0,
            "gammatone_extract_ms": 0.0,
            "audio_resample_norm_ms": 0.0,
        }

    def start_session(
        self,
        session_id: str = "session_0",
        *,
        anchor_unix: float | None = None,
        fold: int | None = None,
        base_global_window_index: int | None = None,
        metadata: dict[str, Any] | None = None,
        reset_dsp_state: bool = True,
    ) -> None:
        """Initialize or reset session aggregator, optionally preserving continuous DSP/normalizer state.

        When `reset_dsp_state=True` (default, e.g. cold hardware boot or non-contiguous trial recordings),
        filter states, resamplers, normalizers, and ring buffers are reset.
        When `reset_dsp_state=False` (continuous physical stream across trial/segment boundaries),
        filter, resampler, ring-buffer, and rolling-normalizer states are preserved intact while
        only the trial/segment prediction aggregator and window counter reset.
        """
        self.session_id = str(session_id)
        self.fold = int(self.queue.live_fold if fold is None else fold)
        self.base_global_window_index = (
            int(base_global_window_index) if base_global_window_index is not None else None
        )
        self.session_metadata = dict(metadata or {})
        self._session_window_pos = 0
        self.queue.reset_session_aggregator(self.session_id)

        if not reset_dsp_state and self.anchor_unix is not None:
            return

        self.eeg_preproc.reset()
        if self.aud_preproc is not None:
            self.aud_preproc.reset()
        self.eeg_ring.reset()
        for r in self.aud_rings:
            r.reset()

        self.anchor_unix = float(anchor_unix) if anchor_unix is not None else None
        self._halted_on_gap = False

        self._eeg_expected_ts = None
        self._aud_expected_ts = [None] * N_SPEAKERS
        self._pre_latch_eeg.clear()
        for k in range(N_SPEAKERS):
            self._pre_latch_aud[k].clear()

        self._next_window_end_64 = WINDOW_SAMPLES_64HZ
        self._last_norm_end_64 = 0
        self._hop_timers_ms = self._zero_hop_timers()
        self.gap_events.clear()
        self.out_of_order_events.clear()

    def start_continuous_segment(
        self,
        session_id: str,
        *,
        fold: int | None = None,
        base_global_window_index: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Reset only the segment/trial prediction aggregator while keeping continuous DSP & normalizer history."""
        self.start_session(
            session_id=session_id,
            fold=fold,
            base_global_window_index=base_global_window_index,
            metadata=metadata,
            reset_dsp_state=False,
        )

    def reset(self) -> None:
        self.start_session(session_id=self.session_id, anchor_unix=None, fold=self.fold)

    def push_eeg_chunk(
        self,
        samples_tc: np.ndarray,
        start_timestamp_unix: float,
        *,
        packet_rx_ms: float = 0.0,
    ) -> int:
        """Ingest a timestamped raw 500 Hz EEG chunk `(N, C)`; returns number of newly enqueued windows."""
        arrival_wall = time.perf_counter()
        self._last_packet_wall_ts = arrival_wall
        self._hop_timers_ms["eeg_packet_rx_ms"] += float(packet_rx_ms)

        x = np.asarray(samples_tc, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(self.ch_names):
            raise ValueError(f"Invalid EEG chunk shape {x.shape}; expected (N, {len(self.ch_names)})")
        if not np.all(np.isfinite(x)):
            raise ValueError("Non-finite values (NaN/Inf) detected in incoming EEG chunk.")
        if x.shape[0] == 0:
            return 0

        ts = float(start_timestamp_unix)
        if not np.isfinite(ts):
            raise ValueError(f"Invalid EEG timestamp: {start_timestamp_unix}")

        if self.anchor_unix is None:
            self._pre_latch_eeg.append((x.copy(), ts, arrival_wall))
            return self._try_auto_latch_anchor()

        self._ingest_latched_eeg(x, ts)
        return self._check_and_emit_ready_windows(arrival_wall)

    def push_audio_chunk(
        self,
        stream_idx: int,
        samples_1d: np.ndarray,
        start_timestamp_unix: float,
        *,
        packet_rx_ms: float = 0.0,
    ) -> int:
        """Ingest a timestamped raw 16 kHz audio chunk `(N,)` for candidate speaker `stream_idx` in `0..3`."""
        arrival_wall = time.perf_counter()
        self._last_packet_wall_ts = arrival_wall
        self._hop_timers_ms["audio_packet_rx_ms"] += float(packet_rx_ms)

        k = int(stream_idx)
        if not (0 <= k < N_SPEAKERS):
            raise ValueError(f"Invalid audio stream_idx={k}; expected 0..{N_SPEAKERS - 1}")
        x = np.asarray(samples_1d, dtype=np.float64)
        if x.ndim != 1:
            raise ValueError(f"Audio stream {k} chunk must be 1D (N,), got shape {x.shape}")
        if not np.all(np.isfinite(x)):
            raise ValueError(f"Non-finite values (NaN/Inf) detected in audio stream {k}.")
        if x.shape[0] == 0:
            return 0

        ts = float(start_timestamp_unix)
        if not np.isfinite(ts):
            raise ValueError(f"Invalid audio timestamp on stream {k}: {start_timestamp_unix}")

        if self.anchor_unix is None:
            self._pre_latch_aud[k].append((x.copy(), ts, arrival_wall))
            return self._try_auto_latch_anchor()

        self._ingest_latched_single_audio(k, x, ts)
        return self._check_and_emit_ready_windows(arrival_wall)

    def push_synchronized_audio_chunks(
        self,
        samples_kn: np.ndarray,
        start_timestamp_unix: float,
        *,
        packet_rx_ms: float = 0.0,
    ) -> int:
        """Fast vectorized ingestion when all 4 candidate 16 kHz audio streams arrive on a common clock `(4, N)`."""
        arrival_wall = time.perf_counter()
        self._last_packet_wall_ts = arrival_wall
        self._hop_timers_ms["audio_packet_rx_ms"] += float(packet_rx_ms)

        x4 = np.asarray(samples_kn, dtype=np.float64)
        if x4.ndim != 2 or x4.shape[0] != N_SPEAKERS:
            raise ValueError(f"Expected synchronized audio (4, N), got {x4.shape}")
        if not np.all(np.isfinite(x4)):
            raise ValueError("Non-finite values (NaN/Inf) detected in synchronized audio chunk.")
        if x4.shape[1] == 0:
            return 0

        ts = float(start_timestamp_unix)
        if self.anchor_unix is None:
            for k in range(N_SPEAKERS):
                self._pre_latch_aud[k].append((x4[k].copy(), ts, arrival_wall))
            return self._try_auto_latch_anchor()

        # Verify continuity for all 4 streams; if all 4 are aligned and post-anchor, take vectorized 4-stream path
        t0_sync = time.perf_counter()
        can_vectorize = True
        for k in range(N_SPEAKERS):
            exp = self._aud_expected_ts[k]
            if exp is None:
                if abs(ts - self.anchor_unix) > 0.5 / AUDIO_FS_RAW:
                    can_vectorize = False
            else:
                if abs(ts - exp) > self.out_of_order_tol_sec:
                    can_vectorize = False
        self._hop_timers_ms["sync_align_ms"] += (time.perf_counter() - t0_sync) * 1000.0

        if not can_vectorize or ts < self.anchor_unix:
            for k in range(N_SPEAKERS):
                self._ingest_latched_single_audio(k, x4[k], ts)
            return self._check_and_emit_ready_windows(arrival_wall)

        if self._halted_on_gap:
            return 0

        dur = x4.shape[1] / float(AUDIO_FS_RAW)
        for k in range(N_SPEAKERS):
            base_ts = ts if self._aud_expected_ts[k] is None else self._aud_expected_ts[k]
            assert base_ts is not None
            self._aud_expected_ts[k] = base_ts + dur

        t_gt = time.perf_counter()
        outs_64 = self.aud_preproc.process_synchronized_chunk(x4, emit_64hz=True)
        self._hop_timers_ms["gammatone_extract_ms"] += (time.perf_counter() - t_gt) * 1000.0
        for k in range(N_SPEAKERS):
            if outs_64[k].shape[0] > 0:
                self.aud_rings[k].append(outs_64[k])

        return self._check_and_emit_ready_windows(arrival_wall)

    def _try_auto_latch_anchor(self) -> int:
        if not self._pre_latch_eeg or any(len(q) == 0 for q in self._pre_latch_aud):
            return 0
        first_eeg = self._pre_latch_eeg[0][1]
        first_auds = [self._pre_latch_aud[k][0][1] for k in range(N_SPEAKERS)]
        self.anchor_unix = max([first_eeg, *first_auds])

        staged_eeg = list(self._pre_latch_eeg)
        staged_aud = [list(self._pre_latch_aud[k]) for k in range(N_SPEAKERS)]
        self._pre_latch_eeg.clear()
        for k in range(N_SPEAKERS):
            self._pre_latch_aud[k].clear()

        last_wall = time.perf_counter()
        for x, ts, w in staged_eeg:
            last_wall = max(last_wall, w)
            self._ingest_latched_eeg(x, ts)
        for k in range(N_SPEAKERS):
            for xk, ts, w in staged_aud[k]:
                last_wall = max(last_wall, w)
                self._ingest_latched_single_audio(k, xk, ts)
        return self._check_and_emit_ready_windows(last_wall)

    def _validate_continuity(self, stream_name: str, ts: float, expected_ts: float | None, fs_hz: int) -> tuple[int, bool]:
        """Validate packet timestamp against `expected_ts` / `anchor_unix`.

        Returns `(trim_leading_samples, should_process)`. Never fabricates mid-stream missing packets.
        """
        assert self.anchor_unix is not None
        if expected_ts is None:
            # First packet on this stream
            skew = ts - self.anchor_unix
            if skew > 0.5 / fs_hz:
                if self.initial_skew_policy == "strict_zero_skew" or skew > self.max_initial_skew_sec:
                    self._handle_gap(stream_name, self.anchor_unix, ts)
                    return 0, not self._halted_on_gap
            return 0, True

        delta = ts - expected_ts
        if delta < -self.out_of_order_tol_sec:
            ev = {
                "stream": stream_name,
                "expected_unix": expected_ts,
                "actual_unix": ts,
                "delta_sec": delta,
            }
            self.out_of_order_events.append(ev)
            if self.out_of_order_policy == "raise":
                raise StreamTimestampError(
                    f"Out-of-order/duplicate packet on {stream_name}: got {ts:.6f}, expected {expected_ts:.6f} "
                    f"(delta={delta * 1000.0:.2f} ms)"
                )
            trim = int(round((expected_ts - ts) * fs_hz))
            return max(0, trim), True

        if delta > self.max_gap_sec:
            self._handle_gap(stream_name, expected_ts, ts)
            return 0, not self._halted_on_gap

        return 0, True

    def _handle_gap(self, stream_name: str, expected_ts: float, actual_ts: float) -> None:
        gap_sec = actual_ts - expected_ts
        self.gap_events.append({
            "stream": stream_name,
            "expected_unix": expected_ts,
            "actual_unix": actual_ts,
            "gap_sec": gap_sec,
        })
        if self.gap_policy == "raise":
            raise StreamTimestampError(
                f"Missing packet gap on {stream_name}: expected {expected_ts:.6f}, got {actual_ts:.6f} "
                f"(gap={gap_sec * 1000.0:.2f} ms > max_gap={self.max_gap_sec * 1000.0:.2f} ms)"
            )
        if self.gap_policy == "record_and_halt":
            self._halted_on_gap = True
        elif self.gap_policy == "reset_session":
            # Reset continuity cleanly without interpolating missing data
            saved_gaps = list(self.gap_events)
            self.start_session(
                session_id=self.session_id,
                anchor_unix=actual_ts,
                fold=self.fold,
                base_global_window_index=self.base_global_window_index,
                metadata=self.session_metadata,
            )
            self.gap_events.extend(saved_gaps)

    def _ingest_latched_eeg(self, x: np.ndarray, ts: float) -> None:
        if self._halted_on_gap:
            return
        assert self.anchor_unix is not None
        t0 = time.perf_counter()
        trim, ok = self._validate_continuity("eeg", ts, self._eeg_expected_ts, EEG_FS_RAW)
        if not ok:
            return
        if trim > 0:
            if trim >= x.shape[0]:
                return
            x = x[trim:]
            ts = ts + trim / float(EEG_FS_RAW)

        first_packet = self._eeg_expected_ts is None
        base_ts = ts if first_packet else self._eeg_expected_ts
        assert base_ts is not None
        self._eeg_expected_ts = base_ts + x.shape[0] / float(EEG_FS_RAW)

        # Initial startup skew padding ONLY on very first packet if device started slightly after anchor_unix
        if first_packet and base_ts > self.anchor_unix + 0.5 / EEG_FS_RAW and self.initial_skew_policy == "pad_initial_skew":
            n_pad = int(round((base_ts - self.anchor_unix) * EEG_FS_RAW))
            if n_pad > 0:
                pad = np.zeros((n_pad, x.shape[1]), dtype=np.float64)
                x = np.concatenate([pad, x], axis=0)
                base_ts = self.anchor_unix

        # Split pre-anchor warm-up vs post-anchor active samples
        n_pre = 0
        if base_ts < self.anchor_unix - 0.5 / EEG_FS_RAW:
            n_pre = min(x.shape[0], max(0, int(round((self.anchor_unix - base_ts) * EEG_FS_RAW))))
        self._hop_timers_ms["sync_align_ms"] += (time.perf_counter() - t0) * 1000.0

        t_p = time.perf_counter()
        if n_pre > 0:
            self.eeg_preproc.process_chunk(x[:n_pre], emit_64hz=False)
        if n_pre < x.shape[0]:
            y_64 = self.eeg_preproc.process_chunk(x[n_pre:], emit_64hz=True)
            if y_64.shape[0] > 0:
                self.eeg_ring.append(y_64)
        self._hop_timers_ms["eeg_preproc_ms"] += (time.perf_counter() - t_p) * 1000.0

    def _ingest_latched_single_audio(self, k: int, x: np.ndarray, ts: float) -> None:
        if self._halted_on_gap:
            return
        assert self.anchor_unix is not None
        t0 = time.perf_counter()
        sname = f"audio_{k}"
        trim, ok = self._validate_continuity(sname, ts, self._aud_expected_ts[k], AUDIO_FS_RAW)
        if not ok:
            return
        if trim > 0:
            if trim >= x.shape[0]:
                return
            x = x[trim:]
            ts = ts + trim / float(AUDIO_FS_RAW)

        first_packet = self._aud_expected_ts[k] is None
        base_ts = ts if first_packet else self._aud_expected_ts[k]
        assert base_ts is not None
        self._aud_expected_ts[k] = base_ts + x.shape[0] / float(AUDIO_FS_RAW)

        if first_packet and base_ts > self.anchor_unix + 0.5 / AUDIO_FS_RAW and self.initial_skew_policy == "pad_initial_skew":
            n_pad = int(round((base_ts - self.anchor_unix) * AUDIO_FS_RAW))
            if n_pad > 0:
                x = np.concatenate([np.zeros(n_pad, dtype=np.float64), x], axis=0)
                base_ts = self.anchor_unix

        n_pre = 0
        if base_ts < self.anchor_unix - 0.5 / AUDIO_FS_RAW:
            n_pre = min(x.shape[0], max(0, int(round((self.anchor_unix - base_ts) * AUDIO_FS_RAW))))
        self._hop_timers_ms["sync_align_ms"] += (time.perf_counter() - t0) * 1000.0

        t_g = time.perf_counter()
        if n_pre > 0:
            self.aud_preproc.process_single_stream_chunk(k, x[:n_pre], emit_64hz=False)
        if n_pre < x.shape[0]:
            y_64 = self.aud_preproc.process_single_stream_chunk(k, x[n_pre:], emit_64hz=True)
            if y_64.shape[0] > 0:
                self.aud_rings[k].append(y_64)
        self._hop_timers_ms["gammatone_extract_ms"] += (time.perf_counter() - t_g) * 1000.0

    def _check_and_emit_ready_windows(self, arrival_wall_ts: float) -> int:
        if self._halted_on_gap or self.anchor_unix is None:
            return 0
        min_ready_64 = (
            self.eeg_ring.total_written
            if not self.include_audio
            else min(self.eeg_ring.total_written, *(r.total_written for r in self.aud_rings))
        )
        emitted_now = 0

        while min_ready_64 >= self._next_window_end_64:
            end_64 = self._next_window_end_64
            start_64 = end_64 - WINDOW_SAMPLES_64HZ

            t_fin = time.perf_counter()
            hop_len_64 = end_64 - self._last_norm_end_64
            raw_eeg_w = self.eeg_ring.read_window_ending_at(end_64, WINDOW_SAMPLES_64HZ)
            hop_eeg = self.eeg_ring.read_window_ending_at(end_64, hop_len_64)
            self._last_norm_end_64 = end_64

            eeg_norm_w, eeg_info = self.eeg_preproc.finalize_window(
                raw_eeg_w, new_hop_64hz_tc=hop_eeg, end_sample_64=end_64
            )
            if self.include_audio and self.aud_preproc is not None:
                raw_aud_ws = [r.read_window_ending_at(end_64, WINDOW_SAMPLES_64HZ) for r in self.aud_rings]
                hop_auds = [r.read_window_ending_at(end_64, hop_len_64) for r in self.aud_rings]
                aud_norm_w = self.aud_preproc.finalize_candidate_windows(raw_aud_ws, new_hops_ktm=hop_auds)
            else:
                aud_norm_w = []
            fin_ms = (time.perf_counter() - t_fin) * 1000.0
            self._hop_timers_ms["audio_resample_norm_ms"] += fin_ms

            w_pos = self._session_window_pos
            g_win_idx = (
                int(self.base_global_window_index) + w_pos
                if self.base_global_window_index is not None
                else self._global_window_seq
            )
            # Deterministic label-free slot permutation seeded solely by window index
            perm = np.random.default_rng(int(g_win_idx)).permutation(N_SPEAKERS).astype(np.int64)

            w_start_sec = start_64 / float(TARGET_FS)
            w_end_sec = end_64 / float(TARGET_FS)
            ready_wall = time.perf_counter()

            work_item = QueuedWindowWorkItem(
                window_seq_id=self._global_window_seq,
                session_id=self.session_id,
                session_window_pos=w_pos,
                fold=self.fold,
                global_window_index=int(g_win_idx),
                window_start_sec=w_start_sec,
                window_end_sec=w_end_sec,
                window_start_unix=self.anchor_unix + w_start_sec,
                window_end_unix=self.anchor_unix + w_end_sec,
                eeg_window_tc=eeg_norm_w,
                audio_windows_ktm=aud_norm_w,
                perm_slot_to_spk=perm,
                eeg_info=eeg_info,
                window_arrival_wall_ts=arrival_wall_ts,
                window_ready_wall_ts=ready_wall,
                ingest_dsp_timings_ms=dict(self._hop_timers_ms),
                metadata=dict(self.session_metadata),
            )
            self.queue.enqueue(work_item)

            self._hop_timers_ms = self._zero_hop_timers()
            self._next_window_end_64 += HOP_SAMPLES_64HZ
            self._session_window_pos += 1
            self._global_window_seq += 1
            emitted_now += 1

        return emitted_now
