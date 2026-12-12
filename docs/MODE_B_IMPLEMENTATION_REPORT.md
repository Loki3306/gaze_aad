# Mode B Causal Real-Time Streaming Implementation Report (Frozen H1b)

## 1. Executive Summary & Architectural Separation

Mode B implements genuine **stateful, strictly causal, real-time streaming inference** for the frozen 6-channel EEG-only H1b Auditory Attention Decoding (`RefCAADModel`) system without retraining, modifying model architecture, or altering frozen checkpoint weights.

Mode A and Mode B are strictly isolated in code and reporting:

| Property | Mode A (`H1bOfflineRuntime` / `scripts/27_realtime_replay.py`) | Mode B (`ModeBStreamingRuntime` / `scripts/30_realtime_streaming_mode_b.py`) |
|---|---|---|
| **Purpose** | Offline-equivalent full-trial replay & R2 `42.44%` parity baseline | Genuine causal streaming from live or timestamped raw chunks |
| **Temporal access** | Full 30-second trial available upfront | Strictly past/present samples (`t <= T_decision`) only |
| **EEG filtering** | Zero-phase `filtfilt` (60 Hz) + `sosfiltfilt` (1–40 Hz) | Stateful causal `sosfilt` with persistent `zi` across packets |
| **Audio filtering** | Causal Gammatone `sosfilt` + zero-phase 20 Hz LP `sosfiltfilt` | Vectorized stateful causal `sosfilt` for both Gammatone and 20 Hz LP |
| **Resampling** | Full-trial `scipy.signal.resample_poly` | `StatefulPolyphaseResampler` (`32.0 ms` matched FIR group delay) |
| **Normalization** | Full-30s trial z-score + 2-pass cross-speaker trial RMS | Milestone-locked `CausalOnlineNormalizer` (`rolling_30s`, `window_10s`, `expanding`, `ewma`) |
| **Windowing** | Post-hoc batch slicing (`window_trial_arrays`) | Preallocated circular `RingBuffer2D` (`640`-sample window, `320`-sample / `5s` hop) |
| **Execution queue** | Synchronous loop | Thread-safe `BoundedInferenceQueue` + dedicated inference worker thread |

---

## 2. Complete Preprocessing Causality Audit

Every stage of the frozen H1b raw-to-logit pipeline was audited before implementing Mode B:

| Stage | Current Mode A Implementation | Requires Future Samples? | Mode B Streaming Implementation |
|---|---|---|---|
| **EEG synchronization** | `map_eeg_to_unix` + full-trial boolean mask `[anchor_unix, anchor_unix + overlap_sec]` (`h1b_runtime.py:L275-276`) | **Yes** (knows full `overlap_sec` upfront and filters post-trial samples before masking) | Common session `anchor_unix` (explicit or auto-latched from `max(first_eeg_ts, max(first_audio_ts))`). Samples `< anchor_unix` warm up causal IIR filter states (`emit_64hz=False`); samples `>= anchor_unix` enter synchronized 64 Hz ring buffers. Missing gaps (`> 25 ms`) and out-of-order packets are detected explicitly without silent interpolation. |
| **60 Hz notch** | `iirnotch(60/250, Q=30)` via zero-phase forward-backward `filtfilt` (`montage.py:L151-152`) | **Yes** (backward pass uses entire future trial) | Converted via `tf2sos` to `(1, 6)` SOS; executed incrementally via `sosfilt(notch_sos, chunk, axis=0, zi=notch_zi)` with persistent state `(1, 2, 6)`. |
| **1–40 Hz bandpass** | 4th-order Butterworth via zero-phase `sosfiltfilt` (`montage.py:L155-156`) | **Yes** (backward pass uses entire future trial) | Stateful single-pass `sosfilt(bp_sos, chunk, axis=0, zi=bp_zi)` with persistent state `(4, 2, 6)`. |
| **Channel referencing** | Full-trial `detect_bad_channels` (`ADC_CLIP`, flatline, HF diff-MAD) followed by `good_subset_car` (`montage.py:L158-174`) | **Yes** (`detect_bad_channels` inspects full 30s trial statistics before referencing `t=10s`) | `_CausalBadChannelTracker500Hz` maintains 50-sample (`100 ms`) sufficient-statistics blocks (`sum`, `sum_sq`, `sat_count`, `diff_sum`, `diff_sum_sq`) at 500 Hz. At milestone `end_64`, `detect_bads(at_sample_500)` inspects strictly `[max(0, T-10s), T)` and applies `good_subset_car` across the 640-sample window. |
| **EEG normalization** | `zscore_channels` over the entire 30s trial (`montage.py:L186`) | **Yes** (at `T=10s`, uses mean/std from `[10s, 30s]`) | Milestone-locked `CausalOnlineNormalizer` updated strictly up to `end_64` (`rolling_30s` default: normalizes `[0,10]` using `[0,10]`, `[5,15]` using `[0,15]`, ..., and `[t-10, t]` using `[t-30, t]` once `t >= 30s`; also supports `window_10s`, `expanding`, `ewma`). |
| **EEG resampling** | Full-trial `resample_poly(x, up=16, down=125)` (`h1b_runtime.py:L314`) | **Yes** (symmetric zero-phase FIR kernel looks ahead half the filter span) | `StatefulPolyphaseResampler(500, 64, 6, span_sec=0.064)`: 16-phase causal Kaiser FIR (`32` input taps = `64 ms` causal span, `32.0 ms` group delay). Output `k` accesses only raw indices `m <= floor(((k+1)*125 - 1)/16)`. |
| **Gammatone extraction** | 28-ch Slaney IIR `sosfilt` (already causal) + `max(x,0)^0.6` + 8-band average + zero-phase 20 Hz LP `sosfiltfilt` (`h1b_runtime.py:L344-352`) | **Partially** (`sosfilt` Gammatone is causal; 20 Hz `sosfiltfilt` uses future samples) | `StatefulCausalGammatonePreprocessor`: vectorizes 28-ch `sosfilt` across all 4 speakers `(4, N)` with persistent `_gt_zi` `(28, 4, 4, 2)` and runs one vectorized causal 20 Hz Butterworth `sosfilt` across all 32 `(speaker, band)` channels with persistent `_lp_zi` `(4, 4, 8, 2)`, followed by `StatefulPolyphaseResampler(16000, 64, 8, span_sec=0.064)` (`32.0 ms` matched group delay). |
| **Audio normalization** | Full-trial 2-pass cross-speaker `trial_target_rms / cur_rms` before Gammatone + full-trial 64 Hz `zscore_channels` (`h1b_runtime.py:L296-297, L324-325, L356`) | **Yes** (2-pass RMS and 30s z-score both inspect full 30s trial) | Because linear IIR filtering + power compression `x^0.6` + linear LP/resampling is positively homogeneous (`(g*x)^0.6 = g^0.6 * x^0.6`), constant gain factors cancel out in per-band z-scoring and rank-based `qmatch`. Mode B eliminates noncausal 2-pass RMS and applies milestone-locked `CausalOnlineNormalizer` (`rolling_30s` default) per stream and band at 64 Hz. |
| **Modulation equalization** | `equalize_modulation_4_8_hz` via 640-point `rfft`/`irfft` across `K=4` candidates per window (`multiband_audio.py:L323-345`) | **No** (strictly contained within the completed 640-sample `[T-10s, T]` window) | Retained identically on each completed `(1, 4, 640, 8)` causal window inside the inference worker. |
| **Quantile matching** | `quantile_match_multiband_candidates` rank-matching across `K=4` candidates per band & 640-sample window (`audio_preprocessing.py:L153-172`) | **No** (strictly contained within the completed `[T-10s, T]` window) | Retained identically on `(1, 4, 640, 8)` after `modeq4_8`, followed by deterministic label-free slot permutation. |
| **Candidate scoring** | `RefCAADModel` (`encode` + `SegmentedCouplingHead` + `SpatialHead`), `B=1` (`h1b_runtime.py:L209-232`) | **No** (`GroupNorm` and 5-segment Pearson correlation operate strictly within the 640-sample window; ground-truth labels are never used) | Frozen checkpoints loaded with `strict=True`; slot logits are inverted via `perm_slot_to_spk` back to canonical speaker IDs `0..3` in `OnlinePredictionAggregator`. |

### Group-Delay Alignment Note
Because `RefCAADModel` scores candidates via lag-0 segmented Pearson correlation (`SegmentedCouplingHead`), introducing unequal causal filter delays between EEG and audio would misalign neural responses relative to speech envelopes. Mode B matches both resamplers to an identical `64 ms` causal Kaiser FIR span (`32.0 ms` group delay), while both EEG (`1–40 Hz` 4th-order Butterworth) and audio (`20 Hz` 4th-order Butterworth envelope filter) use causal 4th-order Butterworth filtering, keeping differential group delay in the `2–8 Hz` envelope-tracking band well within `< 1` sample at `64 Hz` (`15.6 ms`).

---

## 3. Streaming Dataflow & Timestamp Schedule

```mermaid
flowchart LR
    EEG["Raw 6ch EEG Stream\n500 Hz (N, 6) + Unix TS"] --> ING["ModeBStreamingRuntime\nHardware Gate & Continuity Check"]
    AUD["4x Candidate Audio Streams\n16 kHz (4, M) + Unix TS"] --> ING

    ING --> EDSP["StatefulCausalEEGPreprocessor\n60 Hz Notch zi -> 1-40 Hz BP zi\n-> 500->64 Hz Polyphase FIR"]
    ING --> ADSP["StatefulCausalGammatonePreprocessor\n28-ch Slaney zi -> HWR^0.6 -> 8 Groups\n-> 20 Hz LP zi -> 16k->64 Hz Polyphase FIR"]

    EDSP --> ERING["EEG RingBuffer2D\n64 Hz Circular Buffer"]
    ADSP --> ARING["4x Audio RingBuffer2D\n64 Hz x 8 Bands"]

    ERING --> SCHED["5s Hop Milestone Scheduler\nend_64 = 640, 960, 1280, ..."]
    ARING --> SCHED

    SCHED --> FIN["Milestone Causal CAR & Normalizer\n[T-10s, T] -> (640,6) & (4,640,8)"]
    FIN --> Q["BoundedInferenceQueue\nWorker Thread + Overflow Policy"]

    Q --> MOD["Window Transforms + Frozen H1b\nmodeq4_8 -> qmatch -> RefCAADModel"]
    MOD --> AGG["OnlinePredictionAggregator\nCanonical Speakers 0..3\nCumSum | DisjointSum | EWMA"]
    AGG --> OUT["StreamingDecisionEvent\nPrediction + Queue/Stage Telemetry"]
```

### Exact Timestamp-Level Schedule (`anchor_unix` = `T = 00:00`)

| Elapsed Time | Raw EEG (`500 Hz`) | Raw Audio (`16 kHz`/spk) | Ring Buffer (`64 Hz`) | Emitted Window | Action |
|---|---:|---:|---:|---|---|
| `00:00` | `0` | `0` | `0` | — | Session initialized; filter states zeroed (or warmed on `t < 0` pre-anchor packets) |
| `00:01` | `500` | `16,000` | `64` | — | Incremental filtering & resampling into ring buffers |
| `00:05` | `2,500` | `80,000` | `320` | — | `320 < 640` samples: first 10s window still incomplete |
| `00:10` | `5,000` | `160,000` | `640` | **`[0.0s, 10.0s]`** | Window `0` (`k=0..639`) enqueued -> 1st speaker prediction emitted |
| `00:15` | `7,500` | `240,000` | `960` | **`[5.0s, 15.0s]`** | Window `1` (`k=320..959`, 50% overlap) enqueued -> 2nd prediction emitted |
| `00:20` | `10,000` | `320,000` | `1,280` | **`[10.0s, 20.0s]`** | Window `2` (`k=640..1279`) enqueued -> 3rd prediction emitted |
| `00:25` | `12,500` | `400,000` | `1,600` | **`[15.0s, 25.0s]`** | Window `3` (`k=960..1599`) enqueued -> 4th prediction emitted |
| `00:30` | `15,000` | `480,000` | `1,920` | **`[20.0s, 30.0s]`** | Window `4` (`k=1280..1919`) enqueued -> 5th prediction emitted |
| `00:35` | `17,500` | `560,000` | `2,240` | **`[25.0s, 35.0s]`** | Window `5` (`k=1600..2239`) enqueued -> 6th prediction emitted |
| `00:40` | `20,000` | `640,000` | `2,560` | **`[30.0s, 40.0s]`** | Window `6` (`k=1920..2559`) enqueued -> 7th prediction emitted |

---

## 4. Overlap-Aware Prediction Aggregation

Adjacent 10-second windows at a 5-second hop share 5 seconds (`320` samples, 50% overlap). Summing overlapping window logits over a 30-second trial weights interior segments (`[5, 25s]`) twice as heavily as boundary segments (`[0, 5s]` and `[25, 30s]`) and assumes stationary attention across the entire trial.

`OnlinePredictionAggregator` (`src/deployment/streaming_runtime.py`) computes three label-free canonical speaker aggregations simultaneously:
1. **`cumulative_sum_logits` (R2-comparable baseline)**: $\sum_{i=0}^{m} \ell_{\text{canon}}^{(i)}$, preserved untouched for direct 10s/15s/20s/25s/30s comparison against Mode A R2.
2. **`non_overlapping_sum_logits` (Disjoint evidence)**: $\sum_{i \le m,\, i \bmod 2 = 0} \ell_{\text{canon}}^{(i)}$ (`[0,10] + [10,20] + [20,30]`), eliminating 50%-overlap double counting.
3. **`ewma_logits` (Continuous live recency weighting)**: $s^{(m)} = \alpha \ell_{\text{canon}}^{(m)} + (1 - \alpha) s^{(m-1)}$ (`alpha = 0.5`), preventing unbounded historical accumulation so the decoder can track attention switches in continuous multi-minute sessions.

---

## 5. Execution Commands

### A. Real-Time Wall-Clock Paced Mode B Execution on Recorded Dataset
```bash
python scripts/30_realtime_streaming_mode_b.py \
  --ckpt-dir /path/to/frozen_h1b_165817Z \
  --tier R1 \
  --pace-mode realtime \
  --pace-speedup 1.0 \
  --device cuda \
  --norm-mode rolling_30s \
  --align-mode abs_time_pad \
  --eeg-chunk-ms 100 \
  --audio-chunk-ms 100 \
  --cache-dir /kaggle/working/maestro_cache \
  --out-dir /kaggle/working/h1b_mode_b_R1_realtime_cuda
```

### B. Accelerated Development / Full-Dataset Fast Replay
```bash
python scripts/30_realtime_streaming_mode_b.py \
  --ckpt-dir /path/to/frozen_h1b_165817Z \
  --tier R2 \
  --pace-mode fast \
  --num-workers 4 \
  --device cuda \
  --norm-mode rolling_30s \
  --align-mode abs_time_pad \
  --cache-dir /kaggle/working/maestro_cache \
  --out-dir /kaggle/working/h1b_mode_b_R2_fast_cuda
```

### C. Complete Side-by-Side Mode A vs Mode B Comparison
```bash
# 1. Run Mode A reference (if not already saved)
python scripts/27_realtime_replay.py \
  --ckpt-dir /path/to/frozen_h1b_165817Z \
  --h1b-logits-dir /kaggle/working/h1b_r2_ref_logits \
  --tier R2 \
  --device cuda \
  --num-workers 4 \
  --require-parity \
  --cache-dir /kaggle/working/maestro_cache \
  --out-dir /kaggle/working/h1b_replay_R2_cuda

# 2. Run Mode B paired against Mode A predictions.csv
python scripts/30_realtime_streaming_mode_b.py \
  --ckpt-dir /path/to/frozen_h1b_165817Z \
  --mode-a-dir /kaggle/working/h1b_replay_R2_cuda \
  --tier R2 \
  --pace-mode fast \
  --num-workers 4 \
  --device cuda \
  --cache-dir /kaggle/working/maestro_cache \
  --out-dir /kaggle/working/h1b_mode_b_R2_vs_mode_a
```
