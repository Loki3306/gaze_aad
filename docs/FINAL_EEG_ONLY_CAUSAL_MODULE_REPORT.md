# Final Frozen EEG-Only Causal Real-Time AAD Module (`H1b-Causal v2`)

> **Branch**: `final-eeg-only-causal-v2` (branched from `realtime-h1b-deployment` at `a095d4ed2a6f9c091ddafc87b6af4e247b6e67db`)  
> **Task**: 4-speaker Auditory Attention Decoding (AAD) from 6-channel scalp EEG only (`FC5, T7, CP5, FC6, T8, CP6`)  
> **Dataset**: MAESTRO (`aspire-osu/maestro-eeg-dataset`, revision `534710be3a1132a83774bb6a80b7bf3f69a6d511`, 16 subjects, 1,600 trials, 8,000 10 s windows, 5 s hop, 5 official within-subject content-disjoint folds)  
> **Mode B Evaluation Commit**: `a4f6f87f77e3c7bd7ad8954c7d5f83b080521aaf` | **Demo Renderer Commit**: `a095d4ed2a6f9c091ddafc87b6af4e247b6e67db`  
> **Checkpoints Archive (Kaggle backup)**: `h1b_causal_v2_legacy_40pct_full_deliverables.tar.gz` (`680 KB`, containing `fold_00.pt..fold_04.pt` + full `R2` benchmark reports, CSVs, JSONs, and power trace)

---

## 1. Executive Summary

We trained and validated a **strictly causal, 6-channel EEG-only AAD system** (`H1b-Causal v2`, `RefCAADModel`, **9,766 parameters**) through the production packet-by-packet streaming runtime (`ModeBStreamingRuntime`). Across all **1,600 trials / 8,000 windows** on full `R2` causal streaming replay:

| Headline Metric | Frozen Offline H1b (Non-Causal Reference) | Frozen Offline H1b in Mode B (`zi=0`) | **Final Frozen `H1b-Causal v2` (Mode B `R2`)** |
|---|---:|---:|---:|
| **10-second window accuracy (`n=8,000`)** | `0.4244` | `0.3177` | **`0.4026`** *(95% CI `[0.3865, 0.4189]`, `p = 0.0002`)* |
| **30-second trial accuracy (`n=1,600`, cum-sum)** | `0.5556` | `0.3694` | **`0.5200`** |
| **Steady-state 10 s acc (`pos 2–4`, `[10, 30] s`)** | — | `0.3546` | **`0.4202`** (`0.4225 / 0.4188 / 0.4194`) |
| **Listeners above 25% chance / `zero_eeg`** | `16/16` | `16/16` | **`16/16`** |
| **Gap vs. non-causal offline (10 s / 30 s)** | `—` | `−10.67 pp / −18.62 pp` | **`−2.18 pp / −3.56 pp`** |
| **End-to-end latency (mean / P95 / max)** | — | `885.97 / 1401.63 / 1801.08 ms` | **`901.81 / 1434.64 / 1822.16 ms`** |
| **Dropped windows / deadline misses (`>5000 ms`)** | — | `0 / 0` | **`0 / 0`** |
| **Cross-entropy (bits) / Skill (`2 − CE`)** | — | `2.2553 / −0.2553` | **`1.9009 / +0.0991`** |
| **Multiclass Brier / 10-bin ECE** | — | `0.8183 / 0.1944` | **`0.7119 / 0.0848`** |
| **`real − zero_eeg` paired delta (`p`)** | — | `+0.0678` (`0.0630`) | **`+0.1526`** (`[+0.0675, +0.2321]`, **`p = 0.0006`**) |
| **`real − shuffled_eeg` paired delta (`p`)** | — | `+0.0685` (`0.0002`) | **`+0.1489`** (`[+0.1324, +0.1653]`, **`p = 0.0002`**) |

> **Key Scientific Takeaway**: Strict causal streaming with `sosfilt_zi` steady-state initialization, `rolling_30s` online normalization, and `legacy` alignment recovers **94.9%** of the non-causal offline 10 s accuracy (`40.26%` vs. `42.44%`) and reaches **`42.02%`** once past the first 5 s — with zero future samples, zero drops, and all negative controls cleanly at chance.

---

## 2. Frozen System Architecture & Signal-Processing Contract

### 2.1 Neural Model (`RefCAADModel`)
- **Source**: [ref_c_aad.py](file:///src/models/ref_c_aad.py)
- **Backbone**: `ref_c` (boundary-free centre-cropped 1D temporal CNN, `receptive_field = 63`, cropped length `578` samples from `640` input samples)
- **Normalization**: `GroupNorm` (`norm_mode = group`)
- **Coupling head**: `SegmentedCouplingHead` with `n_segments = 5` and learnable 8-band softmax weights
- **Audio input**: `8` ERB-spaced Gammatone subband envelopes (`50–5000 Hz`, 28 filters grouped into 8 bands, 20 Hz lowpass)
- **Training loss**: `L3` with `lambda_nce = 0.3`, `lambda_rank = 0.0`, `w_aux = 0.3`, `w_adv = 0.3`, `val_metric = coupling`
- **Model size & compute**: **`9,766` trainable parameters** | **`67,195,520` MACs** per 10 s window

### 2.2 Strictly Causal DSP Pipeline (`ModeBStreamingRuntime`)
- **Source**: [causal_dsp.py](file:///src/deployment/causal_dsp.py), [streaming_runtime.py](file:///src/deployment/streaming_runtime.py), [streaming_simulator.py](file:///src/deployment/streaming_simulator.py)
- **EEG path (`500 Hz → 64 Hz`, 6 ch: `FC5, T7, CP5, FC6, T8, CP6`)**:
  1. Stateful 60 Hz IIR notch (`Q = 30`, `sosfilt` with causal `sosfilt_zi` steady-state initialization from `sub[0]`).
  2. Stateful 4th-order Butterworth 1–40 Hz bandpass (`sosfilt` with causal `sosfilt_zi` initialization from `y_notch[0]`).
  3. `0.5 s` pre-anchor filter warm-up (`emit_64hz = False`).
  4. Causal polyphase FIR resampler (`500 → 64 Hz`, `span_sec = 0.064`, `32 ms` group delay).
  5. Causal rolling bad-channel tracker (`ADC_CLIP`, flatline, HF diff-MAD) + causal `good_subset_car`.
  6. Causal `rolling_30s` per-channel online z-scoring (`CausalOnlineNormalizer`).
- **Audio path (`16 kHz → 64 Hz`, 4 pre-separated candidate streams)**:
  1. Stateful 28-channel Gammatone filterbank (`sosfilt`, half-wave rectification + power compression) grouped into 8 ERB bands.
  2. Vectorized causal 4th-order 20 Hz lowpass (`sosfilt`) across all `4 × 8 = 32` (speaker, band) channels.
  3. Causal polyphase FIR resampler (`16 kHz → 64 Hz`, `span_sec = 0.064`, `32 ms` group delay).
  4. Causal `rolling_30s` per-stream, per-band online z-scoring.
- **Window-level candidate transform (strictly inside `[T − 10 s, T]`, zero future samples)**:
  - `equalize_modulation_4_8_hz` (`4–8 Hz`, `taper = 1 Hz`) followed by independent per-band `quantile_match_multiband_candidates`.
- **Packet & queue config**: `eeg_chunk_ms = 500`, `audio_chunk_ms = 500`, `align_mode = legacy`, `queue_maxsize = 64`, `overflow_policy = block`, `deadline = 5000.0 ms`, `ewma_alpha = 0.5`.
- **DSP compute**: **`546,920,043` ops** per 10 s window (CPU Gammatone backend).

---

## 3. Root-Cause Debugging Progression (Why `H1b-Causal v2` Worked)

| Stage / Experiment | Key Change | 10 s Window Acc | 30 s Trial Acc | Notes |
|---|---|---:|---:|---|
| Offline H1b (`Mode A R2`) | Non-causal `filtfilt` + full-trial z-score + `legacy` | `0.4244` | `0.5556` | Non-causal reference upper baseline |
| Frozen Offline H1b → Mode B (`legacy`) | Zero-training deployment mismatch (`zi=0`, `rolling_30s`) | `0.3177` | `0.3694` | `zero_eeg` delta `+0.0678` (`p=0.0630`) |
| Native Causal `v1` (`abs_time_pad`, `zi=0`) | Trained on causal features without `sosfilt_zi` | `~0.279` *(3 folds)* | — | Fold 00 `0.2525 (ep=03)`, Fold 01 `0.3063`, Fold 02 `0.2781 (ep=01)` |
| Native Causal `v2` (`abs_time_pad`, `sosfilt_zi`) | Fixed ~15× DC step-response spike (`std 3.08 → 0.90`) | `0.2781` | `0.2906` | `pos 1–4` std recovered (`0.23 → 0.96`); Fold 00 `+4.7 pp` (`0.2525 → 0.2994`) |
| Causal `v2` Fold 00 shift test | Shifted Spk 3 & 4 left `-5` samples (`-78 ms`) | **`0.3713`** *(couple `0.3756`)* | — | **`+7.2 pp`** on Fold 00; all 4 speakers balanced (`40.8 / 37.8 / 31.8 / 38.3%`) |
| **Causal `v2` 5-fold (`sosfilt_zi` + exact `legacy`)** | Exact per-trial recorded offset cancellation | **`0.4000`** *(couple `0.4035`)* | **`0.5181`** *(couple `0.5219`)* | Folds: `0.3944, 0.4113, 0.4094, 0.3819, 0.4031` (`std = 0.0108`) |
| **Final Mode B `R2` Streaming Replay** | Live packet-by-packet `ModeBStreamingRuntime` | **`0.4026`** | **`0.5200`** | **`8,000 / 8,000` windows, `0` drops, `0` deadline misses** |

### The Two Bugs We Isolated & Fixed
1. **EEG DC step-response spike (`zi = 0` → `sosfilt_zi`)**:
   - In `v1`, starting `sosfilt` from `zi = 0` on raw EEG with large DC offsets produced a `std = 3.080` spike in `t = 0–1 s` of `pos 0` vs. `std ≈ 0.21` steady state (~15× spike). Because `rolling_30s` held the entire 30 s trial, `pos 1–4` were crushed to `std = 0.23–0.26`.
   - Fix in commit `197271e` ([causal_dsp.py](file:///src/deployment/causal_dsp.py)): strictly causal `sosfilt_zi` steady-state initialization from the first sample (`sub[0]` / `y_notch[0]`). Result: `pos 0 t=0–1 s` `std = 0.899`, `pos 1–4` `std = 0.961 / 0.958 / 0.969 / 0.934`.
2. **Multi-device timestamp offset (`abs_time_pad` vs. `legacy`)**:
   - Full 1,600-trial audit ([34_audit_audio_timestamps.py](file:///scripts/34_audit_audio_timestamps.py)): `0/1,600` fallbacks, exact `overlap_sec = 30.0`, Device 2 (Speakers 3 & 4) had median `+80.73 ms` offset in `94.87%` of trials; Device 1 (Speakers 1 & 2) had `+0 ms` in `94.5%` and `>50 ms` in `5.5%`.
   - Canceling that offset (`align_mode = legacy`) improved Fold 00 from `0.2994` to `0.3713` (`+7.2 pp`) and 5-fold pooled training from `0.2781` to **`0.4000`** (`+12.19 pp`), with all 4 speakers across both devices strongly above chance.

---

## 4. Detailed Performance, Calibration & Negative-Control Metrics (`Mode B R2`)

### 4.1 Per-Fold Training Audit (`h1b_causal_v2_legacy_aligned`)
| Fold | `real` (10 s fused) | `coupling_only` | `zero_eeg` | `shuffled_eeg` | `ssdt` | `time_shift` | `mismatched_audio` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `00` | `0.3944` | `0.3969` | `0.2500` | `0.2744` | `0.2544` | `0.2644` | `0.2431` |
| `01` | `0.4113` | `0.4156` | `0.2500` | `0.2637` | `0.2400` | `0.2587` | `0.2512` |
| `02` | `0.4094` | `0.4081` | `0.2500` | `0.2356` | `0.2331` | `0.2706` | `0.2387` |
| `03` | `0.3819` | `0.3875` | `0.2500` | `0.2519` | `0.2456` | `0.2569` | `0.2531` |
| `04` | `0.4031` | `0.4094` | `0.2500` | `0.2556` | `0.2531` | `0.2362` | `0.2512` |
| **Pooled Mean** | **`0.4000`** | **`0.4035`** | **`0.2500`** | **`0.2562`** | **`0.2453`** | **`0.2574`** | **`0.2475`** |

### 4.2 Full Mode B `R2` Scientific Metrics (`n=8,000` windows, `n=1,600` trials)
- **10 s window accuracy**: **`0.4026`** (group-weighted `0.4026`, 95% content-cluster CI `[0.3865, 0.4189]`, trial-blocked permutation `p = 0.0002`)
- **Balanced accuracy / Macro-F1**: `0.4026` / `0.4021` (precision `0.4022`, recall `0.4026`)
- **30 s trial accuracy**: **`0.5200`** (cumulative sum) | `0.5044` (disjoint) | `0.4981` (EWMA `alpha=0.5`)
- **Listeners above 25% chance / `zero_eeg`**: **`16/16` / `16/16`**

### 4.3 Cumulative Horizon & Aggregation Comparison
| Aggregation Strategy | 10 s | 15 s | 20 s | 25 s | 30 s |
|---|---:|---:|---:|---:|---:|
| R2-Comparable Cumulative Sum | `0.3500` | `0.3981` | `0.4425` | `0.4919` | **`0.5200`** |
| Disjoint Non-Overlapping Windows (`[0,10]+[10,20]+[20,30]`) | `0.3500` | `0.3500` | `0.4425` | `0.4425` | `0.5044` |
| Recency-Weighted EWMA (`alpha = 0.5`) | `0.3500` | `0.3981` | `0.4619` | `0.4988` | `0.4981` |

### 4.4 Causal Warm-Up & Window-Position Profile
| Window Pos | Span (s) | Windows | 10 s Accuracy |
|---:|---|---:|---:|
| `0` | `[0, 10]` | `1,600` | `0.3500` |
| `1` | `[5, 15]` | `1,600` | `0.4025` |
| `2` | `[10, 20]` | `1,600` | **`0.4225`** |
| `3` | `[15, 25]` | `1,600` | **`0.4188`** |
| `4` | `[20, 30]` | `1,600` | **`0.4194`** |

### 4.5 Probabilistic Calibration & Negative Controls
- **NLL (nats)**: `1.3176` | **CE (bits)**: `1.9009` | **Skill (`2 − CE_bits`)**: **`+0.0991` bits**
- **Multiclass Brier**: `0.7119` | **10-bin ECE**: **`0.0848`** | **Mean entropy**: `1.6785` bits
- **Audio-only shortcut probe (Mode B causal windows)**: **`0.2696`** (training cache probe: `0.2641`; gate `≤ 0.2800`)

| Negative Control | Accuracy | Paired Delta (`Real − Ctrl`) | 95% Cluster CI | Paired Perm `p` |
|---|---:|---:|---|---:|
| `zero_eeg` | `0.2500` | **`+0.1526`** | `[+0.0675, +0.2321]` | **`0.0006`** |
| `shuffled_eeg` | `0.2537` | **`+0.1489`** | `[+0.1324, +0.1653]` | **`0.0002`** |
| `same_subj_diff_trial` | `0.2447` | **`+0.1579`** | `[+0.1410, +0.1751]` | **`0.0002`** |
| `time_shift` | `0.2384` | **`+0.1642`** | `[+0.1470, +0.1803]` | **`0.0002`** |
| `mismatched_audio` | `0.2411` | **`+0.1615`** | `[+0.1451, +0.1774]` | **`0.0002`** |

---

## 5. Complete-System Latency, Queue, Hardware & Power Telemetry (`R2`, `cuda`, `fast` replay)

- **Queue config**: `maxsize = 64`, `overflow_policy = block`, `deadline = 5000.0 ms`
- **Enqueued / Processed / Dropped**: `8,000 / 8,000 / 0`
- **Max observed queue depth**: `20` | **Deadline misses (`> 5000 ms`)**: **`0`**
- **End-to-end window latency**: mean **`901.81 ms`** | median **`796.49 ms`** | P90 **`1,370.78 ms`** | P95 **`1,434.64 ms`** | P99 **`1,549.03 ms`** | max **`1,822.16 ms`**

### 5.1 15-Stage Latency Breakdown
| Stage | Mean (ms) | Median (ms) | P90 (ms) | P95 (ms) | P99 (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `eeg_packet_rx_ms` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` |
| `audio_packet_rx_ms` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` |
| `sync_align_ms` | `0.128` | `0.101` | `0.211` | `0.225` | `0.255` | `3.246` |
| `eeg_preproc_ms` | `13.144` | `10.666` | `22.177` | `23.971` | `27.216` | `34.589` |
| `gammatone_extract_ms` | **`749.436`** | `625.467` | `1262.980` | **`1310.233`** | `1379.964` | `1517.265` |
| `audio_resample_norm_ms` | `4.365` | `4.227` | `5.043` | `5.523` | `9.301` | `17.905` |
| `queue_wait_ms` | `110.925` | `93.204` | `241.825` | `290.702` | `379.344` | `635.999` |
| `mod_eq_ms` | `1.928` | `1.337` | `4.327` | `4.501` | `6.427` | `188.308` |
| `qmatch_ms` | `8.238` | `6.474` | `12.261` | `13.654` | `16.641` | `26.887` |
| `tensor_transfer_ms` | `0.561` | `0.367` | `0.530` | `2.585` | `3.615` | `8.825` |
| `model_forward_ms` | **`5.407`** | `4.058` | `9.917` | **`10.434`** | `12.709` | `39.383` |
| `candidate_scoring_ms` | **`6.322`** | `4.863` | `10.793` | **`11.299`** | `14.072` | `24.745` |
| `final_decision_ms` | `0.739` | `0.496` | `0.717` | `3.524` | `3.809` | `34.382` |
| `total_window_processing_ms` | `790.883` | `665.397` | `1315.708` | `1365.723` | `1438.869` | `1579.744` |
| **`end_to_end_window_latency_ms`** | **`901.808`** | **`796.493`** | **`1370.784`** | **`1434.637`** | **`1549.034`** | **`1822.155`** |

### 5.2 Compute, Memory & Power Accounting
- **Neural model (`RefCAADModel`)**: `9,766` params | `67,195,520` MACs / 10 s window
- **DSP ops (reported separately)**: `546,920,043` ops / 10 s window
- **Process tree CPU & RAM (4 workers)**: wall `1,645.12 s`, CPU time `6,433.66 s`, tree CPU avg/peak `391.02% / 761.4%`, RAM avg/peak `6,310.29 / 6,770.25 MB`
- **GPU**: util avg/peak `0.53% / 8.0%`, torch peak VRAM `561.55 MB`
- **Power telemetry (`nvml`, scope: `gpu_device_only_NOT_whole_system`)**: avg power `48.6243 W`, total active energy `79,992.85 J`, per prediction **`9.9991 J`** *(dominated by idle GPU waiting on CPU Gammatone extraction — 83% of E2E latency)*.

---

## 6. Smooth Option 2 EEG-Steered Audio Demo Verification

Implemented in [35_render_eeg_steered_audio.py](file:///scripts/35_render_eeg_steered_audio.py):
- Strictly causal gain law: `target_gain[k] = g_min + (g_max - g_min) * p_ewma[k]` (`g_min = 0.15`, `g_max = 1.80`, `ewma_alpha = 0.5`), smoothed causally with `150 ms` first-order ramp.
- Verified on 4 demo trials (raw un-normalized `.flac` mixes before `--equalize-input-rms` was added):

| Trial | Outcome | `SIR raw` (`10–30 s`) | `SIR steered` (`10–30 s`) | **Pure EEG-Driven ΔSIR** |
|---|---|---:|---:|---:|
| `S01_eval_018_correct` | Correct (5/5 windows) | `+8.09 dB` | **`+17.20 dB`** | **`+9.11 dB`** |
| `S02_eval_021_correct` | Correct (5/5 windows) | `+9.06 dB` | **`+13.70 dB`** | **`+4.65 dB`** |
| `S03_eval_025_correct` | Correct (5/5 windows) | `+10.07 dB` | **`+17.06 dB`** | **`+6.99 dB`** |
| `S04_eval_006_incorrect` | Incorrect (uncertain) | `+3.98 dB` | `+4.21 dB` | `+0.22 dB` |

*(For fair equal-loudness listening demos starting at `−4.77 dB` SIR, pass `--equalize-input-rms` — the EEG decoder input itself is untouched.)*

---

## 7. Honest Limitations & Next Phase (IMU Fusion)

1. **Paced wall-clock telemetry**: `R2` above used `--pace-mode fast` for dataset-scale validation. For strict real-time wall-clock deadline slack and idle-vs-active power claims, run a separate `--tier R1 --pace-mode realtime --pace-speedup 1.0` benchmark.
2. **Power telemetry scope**: `nvml` measures **GPU device power only**, not whole-system CPU + DRAM + headset power.
3. **Pre-separated audio & scalp sites**: In real-world deployment, a multi-mic front-end (beamformer / real-time source separator) is required to produce the candidate speaker streams, and switching from `FC5/T7/CP5/FC6/T8/CP6` to behind-the-ear cEEGrid sites requires domain adaptation / retraining.
4. **Per-trial reset lifecycle**: Both training and `R2` evaluation reset DSP/normalizer state per trial with `0.5 s` pre-anchor warm-up. `start_continuous_segment()` is available in `ModeBStreamingRuntime` for continuous multi-segment operation.
5. **Next Phase**: Build **IMU head-orientation / gaze fusion** on top of this frozen **40.26% (10 s) / 52.00% (30 s)** causal 6-channel EEG-only module.

---

## 8. Key Repository Scripts on `final-eeg-only-causal-v2`
- [causal_dsp.py](file:///src/deployment/causal_dsp.py) — Stateful causal EEG (`sosfilt_zi`) & 4-stream Gammatone DSP
- [streaming_runtime.py](file:///src/deployment/streaming_runtime.py) — `ModeBStreamingRuntime`, `BoundedInferenceQueue`, `OnlinePredictionAggregator`
- [streaming_simulator.py](file:///src/deployment/streaming_simulator.py) — Chronological timestamped packet scheduler & replay simulator
- [causal_dataset_builder.py](file:///src/data/causal_dataset_builder.py) — Deployment-matched causal dataset builder (`causal_mode_b_v2`)
- [24_train_ref_c.py](file:///scripts/24_train_ref_c.py) — Ref-C training, audit, and multi-band lag diagnostic
- [30_realtime_streaming_mode_b.py](file:///scripts/30_realtime_streaming_mode_b.py) — Full Mode B causal streaming evaluator & hardware/power telemetry
- [34_audit_audio_timestamps.py](file:///scripts/34_audit_audio_timestamps.py) — Full 1,600-trial audio-device timestamp metadata audit
- [35_render_eeg_steered_audio.py](file:///scripts/35_render_eeg_steered_audio.py) — Smooth Option 2 probability-weighted EEG-steered audio demo renderer
