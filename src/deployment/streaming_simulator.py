"""Timestamp-driven raw EEG + 4-stream audio replay simulator for Mode B streaming inference.

Replays recorded raw 500 Hz EEG and 16 kHz candidate audio streams in chronological packet
completion order (never exposing future samples to the runtime), supporting:
- Independent / asynchronous EEG and audio chunk durations (e.g., 40 ms EEG vs 64 ms audio).
- Optional deterministic arrival jitter to exercise asynchronous stream synchronization.
- Wall-clock real-time pacing (`pace_mode='realtime'`) and accelerated replay (`pace_mode='fast'`,
  explicitly labelled so fast replay is never confused with real-time wall-clock pacing).
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import time
from typing import Any, Sequence

import numpy as np

from src.deployment.streaming_runtime import ModeBStreamingRuntime, StreamingDecisionEvent
from src.preprocessing.audio_preprocessing import AUDIO_FS_RAW, N_SPEAKERS
from src.preprocessing.eeg_preprocessing import EEG_FS_RAW
from src.synchronization.clock_alignment import get_audio_device_start_unix, map_eeg_to_unix
from src.synchronization.timing_parser import TrialTimingInfo


@dataclass
class SimulatedPacket:
    """Single hardware packet scheduled at `release_rel_sec` relative to `anchor_unix`."""

    release_rel_sec: float
    seq_tiebreak: int
    kind: str                  # 'eeg', 'audio_single', or 'audio_sync'
    stream_idx: int            # -1 for eeg/audio_sync, 0..3 for audio_single
    start_unix: float
    samples: np.ndarray


def build_trial_packet_schedule(
    *,
    eeg_raw: np.ndarray,
    t_sec: np.ndarray,
    audio_files: dict[int, dict[str, Any]] | None,
    audio_layout: dict[str, Any] | None,
    timing: TrialTimingInfo,
    eeg_chunk_ms: float = 100.0,
    audio_chunk_ms: float = 100.0,
    pre_anchor_warmup_sec: float = 0.5,
    asynchronous_audio_streams: bool = False,
    arrival_jitter_ms: float = 0.0,
    align_mode: str = "abs_time_pad",
    nominal_duration_sec: float = 30.0,
    seed: int = 42,
    include_audio: bool = True,
) -> list[SimulatedPacket]:
    """Slice a raw trial into chronologically ordered packets without leaking future data.

    Packets are ordered by physical completion time (`end_unix - anchor_unix + transport_jitter`),
    guaranteeing no packet is delivered before its final sample has been recorded.
    """
    if eeg_chunk_ms <= 0 or audio_chunk_ms <= 0:
        raise ValueError("Chunk durations must be positive.")
    if align_mode not in ("abs_time_pad", "legacy"):
        raise ValueError(f"Unsupported simulator align_mode '{align_mode}'")

    anchor = float(timing.anchor_unix)
    dur_sec = float(min(timing.overlap_sec, nominal_duration_sec))
    rng = np.random.default_rng(int(seed))

    # 1. Prepare raw 500 Hz EEG slice: optional pre-anchor warmup [anchor - warmup, anchor) + [anchor, anchor + dur)
    eeg_unix = map_eeg_to_unix(np.asarray(t_sec, dtype=np.float64), timing)
    warmup_start_unix = anchor - max(0.0, float(pre_anchor_warmup_sec))
    pre_mask = (eeg_unix >= warmup_start_unix) & (eeg_unix < anchor)
    act_mask = (eeg_unix >= anchor) & (eeg_unix <= anchor + dur_sec)

    eeg_pre = np.asarray(eeg_raw[pre_mask], dtype=np.float64)
    eeg_act = np.asarray(eeg_raw[act_mask], dtype=np.float64)

    target_eeg_act = int(round(dur_sec * EEG_FS_RAW))
    if eeg_act.shape[0] > target_eeg_act:
        eeg_act = eeg_act[:target_eeg_act]
    elif 0 < target_eeg_act - eeg_act.shape[0] <= EEG_FS_RAW:
        # Nominal <=1s physical end-of-trial hold/pad matching MAESTRO 30s trial grid
        pad_n = target_eeg_act - eeg_act.shape[0]
        eeg_act = np.concatenate([eeg_act, np.zeros((pad_n, eeg_act.shape[1]), dtype=np.float64)], axis=0)

    n_pre_eeg = eeg_pre.shape[0]
    eeg_full = np.concatenate([eeg_pre, eeg_act], axis=0) if n_pre_eeg > 0 else eeg_act
    eeg_t0_unix = anchor - (n_pre_eeg / float(EEG_FS_RAW))

    # 2. Prepare 4 raw 16 kHz candidate audio streams (strictly ordered by speaker 1..4 -> canonical 0..3)
    aud_streams: list[tuple[np.ndarray, float]] = []
    if include_audio:
        if audio_files is None or audio_layout is None:
            raise ValueError("audio_files and audio_layout are required when include_audio=True")
        attendable = sorted(
            [spk for spk in audio_layout["speakers"] if spk.get("attendable", True)],
            key=lambda x: int(x["speaker"]),
        )
        if len(attendable) != N_SPEAKERS:
            raise ValueError(f"Expected {N_SPEAKERS} attendable speakers, got {len(attendable)}")

        target_aud_act = int(round(dur_sec * AUDIO_FS_RAW))
        for spk in attendable:
            spk_n = int(spk["speaker"])
            dev_id = spk.get("device")
            audio_t0, used_fallback = get_audio_device_start_unix(dev_id, timing)
            if used_fallback and align_mode == "abs_time_pad":
                logging.getLogger("streaming_simulator").warning(
                    "Missing explicit device timestamp for speaker=%d (device=%s); "
                    "falling back to generic audio_t0_unix=%.6f in abs_time_pad mode.",
                    spk_n,
                    dev_id,
                    audio_t0,
                )
            ainfo = audio_files[spk_n]
            wav = np.asarray(ainfo["waveform"], dtype=np.float64).reshape(-1)
            sr = int(ainfo["sample_rate"])
            if sr != AUDIO_FS_RAW:
                raise ValueError(f"Expected {AUDIO_FS_RAW} Hz audio, got {sr} Hz")

            raw_i0 = int(round((anchor - audio_t0) * sr))
            raw_i1 = raw_i0 + target_aud_act

            if align_mode == "legacy":
                i0 = max(0, raw_i0)
                seg = wav[i0 : min(len(wav), max(i0, raw_i1))]
                if seg.shape[0] < target_aud_act:
                    seg = np.concatenate([seg, np.zeros(target_aud_act - seg.shape[0], dtype=np.float64)])
                aud_streams.append((seg[:target_aud_act], anchor))
            else:
                # abs_time_pad: preserve genuine pre-anchor audio for filter warmup AND genuine post-anchor device skew
                warm_i0 = max(0, int(round((warmup_start_unix - audio_t0) * sr)))
                end_i1 = min(len(wav), max(warm_i0, raw_i1))
                seg = wav[warm_i0:end_i1]
                stream_start_unix = audio_t0 + (warm_i0 / float(sr))
                stream_end_unix = stream_start_unix + (seg.shape[0] / float(sr))
                shortfall_sec = (anchor + dur_sec) - stream_end_unix
                if shortfall_sec > 0.5 / sr:
                    n_room_silence = int(round(shortfall_sec * sr))
                    seg = np.concatenate([seg, np.zeros(n_room_silence, dtype=np.float64)])
                aud_streams.append((seg, stream_start_unix))

    # 3. Packetize EEG and Audio into discrete hardware chunks ordered by physical completion timestamp
    packets: list[SimulatedPacket] = []
    tie = 0
    eeg_step = max(1, int(round((eeg_chunk_ms / 1000.0) * EEG_FS_RAW)))
    for pos in range(0, eeg_full.shape[0], eeg_step):
        chk = eeg_full[pos : pos + eeg_step]
        st_u = eeg_t0_unix + (pos / float(EEG_FS_RAW))
        end_rel = (st_u + chk.shape[0] / float(EEG_FS_RAW)) - anchor
        jit = float(rng.uniform(0.0, arrival_jitter_ms / 1000.0)) if arrival_jitter_ms > 0 else 0.0
        packets.append(
            SimulatedPacket(
                release_rel_sec=end_rel + jit,
                seq_tiebreak=tie,
                kind="eeg",
                stream_idx=-1,
                start_unix=st_u,
                samples=chk,
            )
        )
        tie += 1

    if include_audio:
        aud_step = max(1, int(round((audio_chunk_ms / 1000.0) * AUDIO_FS_RAW)))
        can_sync_packets = (
            not asynchronous_audio_streams
            and arrival_jitter_ms <= 0.0
            and len({round(st, 7) for _, st in aud_streams}) == 1
            and len({w.shape[0] for w, _ in aud_streams}) == 1
        )
        if can_sync_packets:
            t0_a = aud_streams[0][1]
            tot_a = aud_streams[0][0].shape[0]
            stacked = np.stack([w for w, _ in aud_streams], axis=0)  # (4, N)
            for pos in range(0, tot_a, aud_step):
                chk4 = stacked[:, pos : pos + aud_step]
                st_u = t0_a + (pos / float(AUDIO_FS_RAW))
                end_rel = (st_u + chk4.shape[1] / float(AUDIO_FS_RAW)) - anchor
                packets.append(
                    SimulatedPacket(
                        release_rel_sec=end_rel,
                        seq_tiebreak=tie,
                        kind="audio_sync",
                        stream_idx=-1,
                        start_unix=st_u,
                        samples=chk4,
                    )
                )
                tie += 1
        else:
            for k in range(N_SPEAKERS):
                wav_k, t0_k = aud_streams[k]
                for pos in range(0, wav_k.shape[0], aud_step):
                    chk_k = wav_k[pos : pos + aud_step]
                    st_u = t0_k + (pos / float(AUDIO_FS_RAW))
                    end_rel = (st_u + chk_k.shape[0] / float(AUDIO_FS_RAW)) - anchor
                    jit = float(rng.uniform(0.0, arrival_jitter_ms / 1000.0)) if arrival_jitter_ms > 0 else 0.0
                    packets.append(
                        SimulatedPacket(
                            release_rel_sec=end_rel + jit,
                            seq_tiebreak=tie,
                            kind="audio_single",
                            stream_idx=k,
                            start_unix=st_u,
                            samples=chk_k,
                        )
                    )
                    tie += 1

    # Note: per-stream packets remain monotonic because jitter only delays physical arrival; if jitter
    # could reorder two packets of the SAME stream, clamp release_rel_sec monotonically per stream.
    last_rel_by_key: dict[tuple[str, int], float] = {}
    for pkt in packets:
        key = (pkt.kind, pkt.stream_idx)
        prev = last_rel_by_key.get(key)
        if prev is not None and pkt.release_rel_sec < prev:
            pkt.release_rel_sec = prev + 1e-7
        last_rel_by_key[key] = pkt.release_rel_sec

    packets.sort(key=lambda p: (p.release_rel_sec, p.seq_tiebreak))
    return packets


def replay_trial_packets(
    runtime: ModeBStreamingRuntime,
    packets: Sequence[SimulatedPacket],
    *,
    session_id: str,
    anchor_unix: float,
    fold: int,
    base_global_window_index: int | None = None,
    metadata: dict[str, Any] | None = None,
    pace_mode: str = "fast",
    pace_speedup: float = 1.0,
    reset_session: bool = True,
    reset_dsp_state: bool = True,
    flush_on_complete: bool = True,
) -> list[StreamingDecisionEvent]:
    """Feed a chronological packet schedule into `ModeBStreamingRuntime` and collect emitted decisions.

    Notice: Ground-truth `attended_speaker` is intentionally NOT accepted by this function so
    ground-truth labels can never enter the streaming inference path.
    """
    if pace_mode not in ("fast", "realtime"):
        raise ValueError(f"pace_mode must be 'fast' or 'realtime', got '{pace_mode}'")
    if pace_speedup <= 0:
        raise ValueError(f"pace_speedup must be > 0, got {pace_speedup}")

    before_count = len(runtime.queue.get_emitted_decisions())
    if reset_session:
        runtime.start_session(
            session_id=session_id,
            anchor_unix=anchor_unix,
            fold=fold,
            base_global_window_index=base_global_window_index,
            metadata=metadata,
            reset_dsp_state=reset_dsp_state,
        )

    wall_origin = time.perf_counter()
    first_rel = min((p.release_rel_sec for p in packets), default=0.0)
    sched_offset = -min(0.0, first_rel)

    for pkt in packets:
        if pace_mode == "realtime":
            target_elapsed = (pkt.release_rel_sec + sched_offset) / float(pace_speedup)
            now_elapsed = time.perf_counter() - wall_origin
            if target_elapsed > now_elapsed:
                time.sleep(target_elapsed - now_elapsed)

        if pkt.kind == "eeg":
            runtime.push_eeg_chunk(pkt.samples, pkt.start_unix)
        elif pkt.kind == "audio_sync":
            runtime.push_synchronized_audio_chunks(pkt.samples, pkt.start_unix)
        elif pkt.kind == "audio_single":
            runtime.push_audio_chunk(pkt.stream_idx, pkt.samples, pkt.start_unix)
        else:
            raise ValueError(f"Unknown packet kind '{pkt.kind}'")

        if runtime.queue._worker_thread is None or not runtime.queue._worker_thread.is_alive():
            while runtime.queue.drain_one_sync() is not None:
                pass

    if flush_on_complete:
        if runtime.queue._worker_thread is not None and runtime.queue._worker_thread.is_alive():
            runtime.queue.flush()
        else:
            while runtime.queue.drain_one_sync() is not None:
                pass

    all_decisions = runtime.queue.get_emitted_decisions()
    return all_decisions[before_count:]
