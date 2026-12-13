"""Full 4-pillar MELT observability (Metrics, Events, Logs, Traces) for Stage 3.6 streaming.

Provides low-overhead, thread-safe collection and atomic serialization of:
1. Metrics (`metrics.csv`): per-window 25-stage latencies, queue depth, deadline status,
   sensor validity, dropped packet/window counters, transfer bytes, and resource snapshots.
2. Events (`events.jsonl`): discrete lifecycle, packet, synchronization, queue, inference,
   decision, and fault/anomaly events.
3. Logs (`logs.jsonl`): structured operational logs with UTC ISO-8601 timestamps, severity,
   component, session/window/fold/device context, duration, and sanitized error metadata.
4. Traces (`traces.jsonl`): W3C-style hierarchical per-window span trees (`trace_id`,
   `span_id`, `parent_span_id`, `start_ts`, `end_ts`, `duration_ms`, `device`, `component`,
   `status`) covering all 25 Stage 3.6 ingestion, DSP, queue, transfer, branch inference,
   calibration/fusion, and online aggregation stages.
"""

from __future__ import annotations

from datetime import datetime, timezone
import csv
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from typing import Any

STAGE3_6_LATENCY_SPAN_KEYS: tuple[str, ...] = (
    # 1-3: Ingestion & Alignment
    "packet_sched_ingest_ms",
    "timestamp_validation_ms",
    "stream_sync_buffer_ms",
    # 4-6: EEG DSP
    "eeg_filter_ms",
    "eeg_resample_ms",
    "eeg_car_norm_ms",
    # 7-12: Audio DSP
    "audio_stream_ingest_ms",
    "audio_gammatone_ms",
    "audio_resample_ms",
    "audio_norm_ms",
    "audio_mod_eq_ms",
    "audio_qmatch_ms",
    # 13-14: IMU DSP
    "imu_clean_align_ms",
    "imu_feature_gen_ms",
    # 15-18: Readiness, Queue & Transfer
    "window_readiness_check_ms",
    "queue_wait_ms",
    "tensor_prep_ms",
    "host_to_device_transfer_ms",
    # 19-25: Model Branches, Fusion & Aggregation
    "h1b_3seed_infer_ms",
    "bieeg_5seed_infer_ms",
    "m1v2_5seed_infer_ms",
    "warmjoint_5seed_infer_ms",
    "richeeg96_infer_ms",
    "calibration_fusion_ms",
    "aggregation_decision_emit_ms",
)

STAGE3_6_SUMMARY_LATENCY_KEYS: tuple[str, ...] = (
    *STAGE3_6_LATENCY_SPAN_KEYS,
    "total_window_compute_ms",
    "end_to_end_window_latency_ms",
)

VALID_MELT_EVENT_TYPES: frozenset[str] = frozenset({
    "session_start",
    "session_end",
    "packet_received",
    "timestamp_mismatch",
    "missing_packet",
    "packet_gap",
    "resynchronization",
    "window_ready",
    "queue_insertion",
    "queue_rejection",
    "queue_drop",
    "inference_start",
    "inference_complete",
    "prediction_emitted",
    "deadline_miss",
    "runtime_warning",
    "runtime_error",
    "session_reset",
})


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 millisecond format."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _make_span_id(trace_id: str, span_name: str, seq: int) -> str:
    raw = f"{trace_id}:{span_name}:{seq}".encode("utf-8")
    return hashlib.blake2b(raw, digest_size=8).hexdigest()


class MELTCollector:
    """Thread-safe in-memory buffered collector for Metrics, Events, Logs, and Traces."""

    def __init__(
        self,
        run_id: str,
        *,
        packet_event_mode: str = "sampled",
        packet_sample_stride: int = 200,
        max_traced_windows: int | None = None,
    ) -> None:
        if packet_event_mode not in ("all", "sampled", "anomalies_only"):
            raise ValueError(f"Unsupported packet_event_mode '{packet_event_mode}'")
        self.run_id = str(run_id)
        self.packet_event_mode = packet_event_mode
        self.packet_sample_stride = max(1, int(packet_sample_stride))
        self.max_traced_windows = int(max_traced_windows) if max_traced_windows is not None else None

        self._lock = threading.Lock()
        self._wall_origin_perf = time.perf_counter()
        self._wall_origin_epoch = time.time()

        self.metric_rows: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.logs: list[dict[str, Any]] = []
        self.traces: list[dict[str, Any]] = []

        self.packet_counts_by_kind: dict[str, int] = {"eeg": 0, "audio_sync": 0, "audio_single": 0, "imu": 0}
        self._total_packets_seen = 0
        self._span_seq = 0
        self._traced_window_count = 0

    def perf_to_epoch(self, perf_ts: float) -> float:
        """Map a `time.perf_counter()` timestamp onto wall-clock Unix epoch seconds."""
        return self._wall_origin_epoch + (float(perf_ts) - self._wall_origin_perf)

    def record_event(
        self,
        event_type: str,
        *,
        session_id: str = "",
        window_id: int | None = None,
        fold: int | None = None,
        device: str = "cpu",
        component: str = "runtime",
        details: dict[str, Any] | None = None,
        perf_ts: float | None = None,
    ) -> None:
        if event_type not in VALID_MELT_EVENT_TYPES:
            raise ValueError(f"Unknown MELT event_type '{event_type}'. Valid: {sorted(VALID_MELT_EVENT_TYPES)}")

        now_perf = time.perf_counter() if perf_ts is None else float(perf_ts)
        with self._lock:
            if event_type == "packet_received":
                self._total_packets_seen += 1
                kind = str((details or {}).get("kind", "unknown"))
                self.packet_counts_by_kind[kind] = self.packet_counts_by_kind.get(kind, 0) + 1
                if self.packet_event_mode == "anomalies_only":
                    return
                if self.packet_event_mode == "sampled" and (self._total_packets_seen % self.packet_sample_stride != 1):
                    return

            self.events.append({
                "ts_utc": datetime.fromtimestamp(self.perf_to_epoch(now_perf), tz=timezone.utc).isoformat(
                    timespec="milliseconds"
                ),
                "ts_epoch": round(self.perf_to_epoch(now_perf), 6),
                "run_id": self.run_id,
                "event_type": event_type,
                "component": component,
                "session_id": session_id,
                "window_id": window_id,
                "fold": fold,
                "device": device,
                "details": dict(details or {}),
            })

    def record_log(
        self,
        severity: str,
        component: str,
        message: str,
        *,
        session_id: str = "",
        window_id: int | None = None,
        fold: int | None = None,
        device: str = "cpu",
        duration_ms: float | None = None,
        error_info: str | None = None,
    ) -> None:
        sev = str(severity).upper()
        if sev not in ("DEBUG", "INFO", "WARNING", "ERROR"):
            sev = "INFO"
        rec = {
            "ts_utc": utc_now_iso(),
            "run_id": self.run_id,
            "severity": sev,
            "component": str(component),
            "message": str(message),
            "session_id": str(session_id),
            "window_id": window_id,
            "fold": fold,
            "device": str(device),
            "duration_ms": round(float(duration_ms), 4) if duration_ms is not None else None,
            "error_info": str(error_info) if error_info is not None else None,
        }
        with self._lock:
            self.logs.append(rec)

    def record_window_metrics_and_trace(
        self,
        *,
        window_seq_id: int,
        global_window_index: int,
        session_id: str,
        session_window_pos: int,
        fold: int,
        device: str,
        window_start_sec: float,
        window_end_sec: float,
        arrival_perf_ts: float,
        ready_perf_ts: float,
        proc_start_perf_ts: float,
        emit_perf_ts: float,
        stage_timings_ms: dict[str, float],
        queue_depth_at_enqueue: int,
        queue_depth_at_dequeue: int,
        deadline_budget_ms: float,
        deadline_missed: bool,
        cumulative_deadline_misses: int,
        cumulative_dropped_windows: int,
        has_imu: bool,
        imu_sample_valid_frac: float,
        imu_bias_valid_frac: float,
        imu_nan_rows_dropped: int,
        imu_ooo_rows_dropped: int,
        eeg_detected_bads_count: int,
        host_to_device_bytes: int,
        pred_speaker: int,
        pred_confidence: float,
        pred_entropy_bits: float,
        latest_resource_sample: dict[str, Any] | None = None,
    ) -> str:
        """Record correlated per-window metric row and hierarchical 25-span W3C-style trace."""
        trace_id = f"{self.run_id}-g{int(global_window_index):05d}-s{int(window_seq_id):05d}"

        metric_row: dict[str, Any] = {
            "run_id": self.run_id,
            "trace_id": trace_id,
            "window_seq_id": int(window_seq_id),
            "global_window_index": int(global_window_index),
            "session_id": str(session_id),
            "session_window_pos": int(session_window_pos),
            "fold": int(fold),
            "device": str(device),
            "window_start_sec": round(float(window_start_sec), 4),
            "window_end_sec": round(float(window_end_sec), 4),
            "queue_depth_at_enqueue": int(queue_depth_at_enqueue),
            "queue_depth_at_dequeue": int(queue_depth_at_dequeue),
            "deadline_budget_ms": round(float(deadline_budget_ms), 3),
            "deadline_missed": int(bool(deadline_missed)),
            "cumulative_deadline_misses": int(cumulative_deadline_misses),
            "cumulative_dropped_windows": int(cumulative_dropped_windows),
            "has_imu": int(bool(has_imu)),
            "imu_sample_valid_frac": round(float(imu_sample_valid_frac), 4),
            "imu_bias_valid_frac": round(float(imu_bias_valid_frac), 4),
            "imu_nan_rows_dropped": int(imu_nan_rows_dropped),
            "imu_ooo_rows_dropped": int(imu_ooo_rows_dropped),
            "eeg_detected_bads_count": int(eeg_detected_bads_count),
            "host_to_device_bytes": int(host_to_device_bytes),
            "pred_speaker": int(pred_speaker),
            "pred_confidence": round(float(pred_confidence), 6),
            "pred_entropy_bits": round(float(pred_entropy_bits), 6),
        }
        for k in STAGE3_6_SUMMARY_LATENCY_KEYS:
            metric_row[k] = round(float(stage_timings_ms.get(k, 0.0)), 4)

        res = latest_resource_sample or {}
        metric_row["proc_cpu_pct"] = res.get("proc_cpu_pct", "")
        metric_row["proc_rss_mb"] = res.get("proc_rss_mb", "")
        metric_row["gpu_util_pct"] = res.get("gpu_util_pct", "")
        metric_row["gpu_mem_mb"] = res.get("gpu_mem_mb", "")
        metric_row["gpu_power_w"] = res.get("gpu_power_w", "")
        metric_row["total_measured_power_w"] = res.get("total_measured_power_w", "")

        with self._lock:
            self.metric_rows.append(metric_row)
            if self.max_traced_windows is not None and self._traced_window_count >= self.max_traced_windows:
                return trace_id
            self._traced_window_count += 1

            status_root = "DEADLINE_MISSED" if deadline_missed else ("OK" if has_imu else "DEGRADED_NO_IMU")
            self._span_seq += 1
            root_span_id = _make_span_id(trace_id, "window_end_to_end_pipeline", self._span_seq)

            ingest_keys = STAGE3_6_LATENCY_SPAN_KEYS[:15]
            worker_keys = STAGE3_6_LATENCY_SPAN_KEYS[16:]

            ingest_total_ms = sum(float(stage_timings_ms.get(k, 0.0)) for k in ingest_keys)
            # Note: hop DSP stages 1..14 execute cumulatively over the 5s hop BEFORE `arrival_perf_ts`,
            # while window finalization (`eeg_car_norm_ms`, `audio_norm_ms`, `window_readiness_check_ms`)
            # executes between `arrival_perf_ts` and `ready_perf_ts`. Anchor the ingest span tree so leaf
            # spans end cleanly at `ready_perf_ts` and end-to-end window latency spans `[arrival_perf_ts, emit_perf_ts]`.
            ready_ep = self.perf_to_epoch(ready_perf_ts)
            arr_ep = self.perf_to_epoch(arrival_perf_ts)
            pstart_ep = self.perf_to_epoch(proc_start_perf_ts)
            emit_ep = self.perf_to_epoch(emit_perf_ts)

            spans: list[dict[str, Any]] = [
                {
                    "trace_id": trace_id,
                    "span_id": root_span_id,
                    "parent_span_id": None,
                    "name": "window_end_to_end_pipeline",
                    "start_ts": round(arr_ep, 6),
                    "end_ts": round(emit_ep, 6),
                    "duration_ms": round(float(stage_timings_ms.get("end_to_end_window_latency_ms", 0.0)), 4),
                    "hop_cumulative_compute_ms": round(float(stage_timings_ms.get("total_window_compute_ms", 0.0)), 4),
                    "device": device,
                    "component": "stage3_6_pipeline",
                    "status": status_root,
                    "session_id": session_id,
                    "window_seq_id": int(window_seq_id),
                    "global_window_index": int(global_window_index),
                    "fold": int(fold),
                }
            ]

            # Group 1: Cumulative hop ingestion & causal DSP leading up to `ready_ep`
            self._span_seq += 1
            ingest_parent_id = _make_span_id(trace_id, "stream_ingest_and_causal_dsp", self._span_seq)
            ingest_start_ep = ready_ep - (ingest_total_ms / 1000.0)
            spans.append({
                "trace_id": trace_id,
                "span_id": ingest_parent_id,
                "parent_span_id": root_span_id,
                "name": "stream_ingest_and_causal_dsp",
                "start_ts": round(ingest_start_ep, 6),
                "end_ts": round(ready_ep, 6),
                "duration_ms": round(ingest_total_ms, 4),
                "device": "cpu",
                "component": "causal_stream_dsp",
                "status": "OK" if has_imu else "DEGRADED_NO_IMU",
                "session_id": session_id,
                "window_seq_id": int(window_seq_id),
                "global_window_index": int(global_window_index),
                "fold": int(fold),
            })

            cursor_ep = ingest_start_ep
            for sk in ingest_keys:
                dur = float(stage_timings_ms.get(sk, 0.0))
                end_s = cursor_ep + (dur / 1000.0)
                self._span_seq += 1
                comp = (
                    "eeg_dsp" if sk.startswith("eeg_")
                    else ("audio_dsp" if (sk.startswith("audio_") and sk not in ("audio_mod_eq_ms", "audio_qmatch_ms"))
                          else ("imu_dsp" if sk.startswith("imu_") else "stream_ingest"))
                )
                # Note: audio_mod_eq_ms and audio_qmatch_ms run on the completed window inside worker; handle below!
                if sk in ("audio_mod_eq_ms", "audio_qmatch_ms"):
                    continue
                spans.append({
                    "trace_id": trace_id,
                    "span_id": _make_span_id(trace_id, sk, self._span_seq),
                    "parent_span_id": ingest_parent_id,
                    "name": sk[:-3],
                    "start_ts": round(cursor_ep, 6),
                    "end_ts": round(end_s, 6),
                    "duration_ms": round(dur, 4),
                    "device": "cpu",
                    "component": comp,
                    "status": "OK",
                    "session_id": session_id,
                    "window_seq_id": int(window_seq_id),
                    "global_window_index": int(global_window_index),
                    "fold": int(fold),
                })
                cursor_ep = end_s

            # Group 2: Bounded Queue Wait `[ready_ep, pstart_ep]`
            self._span_seq += 1
            q_dur = float(stage_timings_ms.get("queue_wait_ms", 0.0))
            spans.append({
                "trace_id": trace_id,
                "span_id": _make_span_id(trace_id, "queue_wait_ms", self._span_seq),
                "parent_span_id": root_span_id,
                "name": "queue_wait",
                "start_ts": round(ready_ep, 6),
                "end_ts": round(pstart_ep, 6),
                "duration_ms": round(q_dur, 4),
                "device": "cpu",
                "component": "bounded_inference_queue",
                "status": "OK",
                "session_id": session_id,
                "window_seq_id": int(window_seq_id),
                "global_window_index": int(global_window_index),
                "fold": int(fold),
            })

            # Group 3: Worker Window Transforms, Transfer, Multi-Branch Neural/Linear Inference, Fusion & Aggregation
            worker_ordered = ("audio_mod_eq_ms", "audio_qmatch_ms", *worker_keys)
            worker_total_ms = sum(float(stage_timings_ms.get(k, 0.0)) for k in worker_ordered)
            self._span_seq += 1
            worker_parent_id = _make_span_id(trace_id, "multimodal_worker_inference_and_fusion", self._span_seq)
            spans.append({
                "trace_id": trace_id,
                "span_id": worker_parent_id,
                "parent_span_id": root_span_id,
                "name": "multimodal_worker_inference_and_fusion",
                "start_ts": round(pstart_ep, 6),
                "end_ts": round(emit_ep, 6),
                "duration_ms": round(worker_total_ms, 4),
                "device": device,
                "component": "inference_worker",
                "status": status_root,
                "session_id": session_id,
                "window_seq_id": int(window_seq_id),
                "global_window_index": int(global_window_index),
                "fold": int(fold),
            })

            w_cursor = pstart_ep
            cpu_only_worker_stages = {
                "audio_mod_eq_ms",
                "audio_qmatch_ms",
                "tensor_prep_ms",
                "richeeg96_infer_ms",
                "calibration_fusion_ms",
                "aggregation_decision_emit_ms",
            }
            for wk in worker_ordered:
                dur = float(stage_timings_ms.get(wk, 0.0))
                end_w = w_cursor + (dur / 1000.0)
                self._span_seq += 1
                span_dev = "cpu" if wk in cpu_only_worker_stages else device
                spans.append({
                    "trace_id": trace_id,
                    "span_id": _make_span_id(trace_id, wk, self._span_seq),
                    "parent_span_id": worker_parent_id,
                    "name": wk[:-3],
                    "start_ts": round(w_cursor, 6),
                    "end_ts": round(end_w, 6),
                    "duration_ms": round(dur, 4),
                    "device": span_dev,
                    "component": "inference_worker",
                    "status": "OK",
                    "session_id": session_id,
                    "window_seq_id": int(window_seq_id),
                    "global_window_index": int(global_window_index),
                    "fold": int(fold),
                })
                w_cursor = end_w

            self.traces.extend(spans)
        return trace_id

    def format_window_trace_walkthrough(self, trace_id: str | None = None) -> str:
        """Render a human-readable hierarchical single-window trace tree from `self.traces`."""
        with self._lock:
            if not self.traces:
                return "_No window traces recorded._"
            target_tid = trace_id or str(self.traces[0]["trace_id"])
            t_spans = [s for s in self.traces if s["trace_id"] == target_tid]

        if not t_spans:
            return f"_Trace `{target_tid}` not found._"

        by_parent: dict[str | None, list[dict[str, Any]]] = {}
        for s in t_spans:
            by_parent.setdefault(s["parent_span_id"], []).append(s)

        lines: list[str] = [f"Trace ID: `{target_tid}` (`{len(t_spans)}` correlated spans)"]

        def _walk(pid: str | None, indent: int) -> None:
            for sp in by_parent.get(pid, []):
                prefix = "  " * indent + ("- " if indent > 0 else "* ")
                lines.append(
                    f"{prefix}**`{sp['name']}`** (`span_id={sp['span_id']}`) | "
                    f"`{sp['duration_ms']:.3f} ms` | dev=`{sp['device']}` | "
                    f"comp=`{sp['component']}` | status=`{sp['status']}`"
                )
                _walk(sp["span_id"], indent + 1)

        _walk(None, 0)
        return "\n".join(lines)

    def flush_to_dir(self, out_dir: str | Path) -> dict[str, Path]:
        """Atomically write `metrics.csv`, `events.jsonl`, `logs.jsonl`, and `traces.jsonl`."""
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)

        with self._lock:
            m_rows = list(self.metric_rows)
            ev_rows = list(self.events)
            lg_rows = list(self.logs)
            tr_rows = list(self.traces)

        paths = {
            "metrics_csv": d / "metrics.csv",
            "events_jsonl": d / "events.jsonl",
            "logs_jsonl": d / "logs.jsonl",
            "traces_jsonl": d / "traces.jsonl",
        }

        # Atomic CSV write
        tmp_m = d / f".tmp_{os.getpid()}_metrics.csv"
        if m_rows:
            fieldnames = list(m_rows[0].keys())
        else:
            fieldnames = ["run_id", "trace_id", "window_seq_id", "global_window_index", *STAGE3_6_SUMMARY_LATENCY_KEYS]
        with open(tmp_m, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in m_rows:
                writer.writerow(r)
        os.replace(tmp_m, paths["metrics_csv"])

        # Atomic JSONL writes
        for key, rows in (("events_jsonl", ev_rows), ("logs_jsonl", lg_rows), ("traces_jsonl", tr_rows)):
            dst = paths[key]
            tmp = d / f".tmp_{os.getpid()}_{dst.name}"
            with open(tmp, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            os.replace(tmp, dst)

        return paths


__all__ = [
    "MELTCollector",
    "STAGE3_6_LATENCY_SPAN_KEYS",
    "STAGE3_6_SUMMARY_LATENCY_KEYS",
    "VALID_MELT_EVENT_TYPES",
    "utc_now_iso",
]
