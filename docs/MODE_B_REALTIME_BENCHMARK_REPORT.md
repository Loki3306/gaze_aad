# Mode B Causal Real-Time Streaming Benchmark Report (Frozen H1b)

> **Strict Separation of Evidence**: This report distinguishes **(A) Measured Mode B Real-Time System & DSP Benchmarks** executed directly on the SHA-256-verified frozen H1b checkpoints (`20261211T165817Z`), **(B) Historical Mode A R2 Reference Results** (`42.44%` 10s / `55.56%` 30s on 8,000 MAESTRO windows), and **(C) Pending Dataset-Scale Mode B Scientific Evaluation on Kaggle** (where the `HF_TOKEN`-gated raw 1,600-trial MAESTRO `.parquet`/`.flac` corpus resides). Mode B causal accuracy on MAESTRO is **not** assumed equal to Mode A and must be read from the Kaggle execution of `scripts/30_realtime_streaming_mode_b.py`.

---

## 1. Frozen H1b Checkpoint & Hardware Verification

All five frozen H1b fold checkpoints (`ref_c_groupnorm_nce0.3_rank0_seg5_gammatone8_modeq4_8_qmatch_v2_repaired_L3_temporal_6ch_fc_cp_good_subset_car_within_w10_h5_s42_20261211T165817Z`) were loaded with `strict=True` without retraining or architectural modification:

| Fold | Checkpoint SHA-256 |
|---|---|
| `fold_00.pt` | `646b51e3ebf16ec893cc93a645b4bd8c210d7a08a38f39a7ed6a944977c4867e` |
| `fold_01.pt` | `017f4d7b91d95337ea8035c8a198dce71147541d7e4b011bb0362f113104d4d2` |
| `fold_02.pt` | `7df1c01d5a693d80afc0e36f6b95fa17014509f10f5d22fcae8daef57dcebe51` |
| `fold_03.pt` | `475e132bdd41803a3f6eb347e75eee00da92094798b19c1d06b7871c1348215b` |
| `fold_04.pt` | `45d55b5888e0c95665480aaf4b93ae5264d7f4415a13ae915a2316855cc6b5c4` |

### Local Profiling Host Hardware Manifest
- **OS / Platform**: `Windows-11-10.0.26300-SP0` (`AMD64`)
- **CPU**: `Intel64 Family 6 Model 186 Stepping 2` (`12` physical cores, `16` logical threads, `15.64 GB` RAM)
- **PyTorch**: `2.7.1+cu118` (executed on `cpu`, `12` threads; `cuda_available = False` on local host)
- **Neural Model Complexity (`RefCAADModel`)**: `9,766` parameters | `67,195,520` MACs (`134,391,040` FLOPs) per 10s window
- **Analytical DSP Operations (reported separately)**: `546,920,043` ops per 10s window

---

## 2. Measured Gammatone Vectorization & Chunk-Size Profiling

Gammatone feature extraction was identified in Mode A (`R1`/`R2`) as the dominant compute stage (`367.1 ms` per window on single-thread CPU; `627.8 ms` on T4 `--gpu-gammatone`).

In Mode B (`StatefulCausalGammatonePreprocessor`), we vectorized:
1. All `K = 4` candidate speaker streams across each Slaney 4-biquad SOS filter `(4, N_chunk)` in a single C-level `scipy.signal.sosfilt` call with unified persistent state `_gt_zi` `(28, 4, 4, 2)`.
2. All `4 speakers * 8 groups = 32` envelope channels through a **single** causal 4th-order 20 Hz Butterworth `sosfilt` call `(32, N_chunk)` with persistent state `_lp_zi` `(4, 4, 8, 2)`.
3. Exact `16,000 -> 64 Hz` causal Kaiser polyphase FIR decimation (`StatefulPolyphaseResampler`).

### Measured 5-Second Hop (`80,000` samples @ 16 kHz × 4 speakers) Latency vs Chunk Size

| Packet Chunk Size | Samples / Packet (`16 kHz`) | Vectorized 4-Stream (`ms` / 5s hop) | Sequential Per-Stream (`ms` / 5s hop) | Measured Speedup | Numerical Diff (`max |vec - seq|`) |
|---:|---:|---:|---:|---:|---:|
| `20 ms` | `320` | `1,152.92 ms` | `2,805.05 ms` | **`2.43x`** | `0.0` |
| `50 ms` | `800` | `588.49 ms` | `1,469.92 ms` | **`2.50x`** | `0.0` |
| **`100 ms`** *(default)* | `1,600` | **`403.41 ms`** | `952.05 ms` | **`2.36x`** | `0.0` |
| `250 ms` | `4,000` | `386.15 ms` | `630.99 ms` | **`1.63x`** | `0.0` |
| `500 ms` | `8,000` | `374.78 ms` | `432.36 ms` | **`1.15x`** | `0.0` |

**Key Engineering Finding**:
- At `100 ms` packet cadence (`50` packets per `5,000 ms` hop), vectorized causal Gammatone extraction requires **`403.41 ms` total per 5,000 ms hop** (`8.07 ms` per `100 ms` packet — a `0.081` real-time factor on CPU alone) with **exact `0.0` numerical difference** relative to per-stream stateful filtering.
- Because DSP is performed **incrementally as each 100 ms packet arrives** rather than batch-computed after 10 seconds, only the final `100 ms` packet (`~3–4 ms` DSP) + window normalization + `modeq4_8` + `qmatch` + `RefCAADModel` forward pass stands between the 10-second timestamp and decision emission!

---

## 3. Measured `1.0x` Wall-Clock Paced Mode B Streaming Benchmark (`BoundedInferenceQueue`)

Executed a genuine `1.0x` wall-clock paced 30-second streaming session (`0.5s` pre-anchor causal filter warmup + `30.0s` active multi-device streams, `100 ms` packets released at physical wall-clock cadence) through `ModeBStreamingRuntime` and the background `BoundedInferenceQueue` worker thread (`maxsize=8`, `overflow_policy='drop_oldest'`, `deadline=5000.0 ms`, CPU-only):

- **Total session wall-clock duration**: `30.436 s`
- **Enqueued / Processed / Dropped windows**: `5` / `5` / **`0`**
- **Deadline misses (`> 5,000 ms`)**: **`0`** (`max_observed_queue_depth = 1`)

### Per-Window Timestamp & Queue Telemetry (`0.500s` pre-anchor warmup offset)

| Window Pos | Audio/EEG Span (s) | Decision Emitted (`wall s`) | Final-Packet DSP (`ms`) | Queue Wait (`ms`) | Worker Inference (`ms`) | **End-to-End Decision Latency (`ms`)** | Queue Depth | Deadline Missed |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| `0` | `[0.0, 10.0]` | `10.548 s` | `2.801` | `0.153` | `55.778` | **`58.732 ms`** | `0` | `False` |
| `1` | `[5.0, 15.0]` | `15.543 s` | `2.820` | `0.091` | `50.786` | **`53.697 ms`** | `0` | `False` |
| `2` | `[10.0, 20.0]` | `20.528 s` | `2.987` | `0.088` | `35.844` | **`38.920 ms`** | `0` | `False` |
| `3` | `[15.0, 25.0]` | `25.504 s` | `3.753` | `0.082` | `10.920` | **`14.755 ms`** | `0` | `False` |
| `4` | `[20.0, 30.0]` | `30.435 s` | `2.821` | `0.075` | `18.558` | **`21.454 ms`** | `0` | `False` |

### Measured Process-Tree Resource & Power Accounting (`1.0x` Live Paced Session)
- **Process-tree CPU time (including threads/children)**: `3.953 s` over `30.435 s` wall time
- **Process-tree CPU utilization (avg / peak)**: `12.83%` / `41.40%` (system-wide CPU avg `7.33%`)
- **Process-tree RAM RSS (avg / peak)**: `482.44 MB` / `490.60 MB`
- **Power telemetry**: `['unavailable']` on Windows laptop without external wall meter or Linux RAPL (`power_scope = 'unavailable'`; zero fabricated TDP estimates reported, per engineering policy). On Kaggle T4 (`nvml`), GPU power is reported explicitly under `gpu_device_only_NOT_whole_system`.

---

## 4. Automated Test Verification Summary

All **17** automated test suites covering Mode B's 18 testing requirements and Mode A's regression gates were executed via `python -m pytest tests/test_mode_b_causal_streaming.py tests/test_realtime_h1b_phase0.py -q`:
- **Result**: **`17 passed, 0 failed`** (`125.62 s`).
- Verified invariants include:
  - Counterfactual strict causality (`max_abs_diff == 0.0` on `[0, 10s]` when `(10s, 20s]` is perturbed by 1000× shocks across all 4 causal normalization modes: `rolling_30s`, `window_10s`, `expanding`, `ewma`).
  - Exact chunk-size invariance across `50 ms`, `250 ms`, prime-sized irregular packets (`13, 71, 257, 1, 509, 89`), and `40 ms / 80 ms` asynchronous per-speaker packets.
  - Exact `00:00 .. 00:40` window emission schedule (`0` windows at `1..9s`, `7` windows at `10, 15, 20, 25, 30, 35, 40s`) and exact 50% (`320`-sample) ring-buffer overlap.
  - Missing-packet gap detection (`StreamTimestampError` / `record_and_halt` without silent interpolation), out-of-order rejection/trimming, `BoundedInferenceQueue` overflow (`drop_oldest` and `reject_newest`), complete session reset isolation, static & dynamic proof of zero ground-truth label leakage, and canonical speaker permutation invariance.

---

## 5. Mode A Reference Baseline vs Pending Kaggle Mode B Dataset Evaluation

| Metric | Mode A R2 Reference (Measured on Kaggle, `n=8,000`) | Mode B Causal Streaming (Kaggle Run Command Below) |
|---|---:|---|
| **10s Window Accuracy** | `42.44%` (`95% CI [40.89%, 44.15%]`, `p=0.0002`) | *Run `scripts/30_realtime_streaming_mode_b.py` on Kaggle* |
| **30s Trial Accuracy (CumSum)** | `55.56%` (`16/16` subjects > chance) | *Reported alongside Disjoint-Sum & EWMA* |
| **`zero_eeg` / `shuffled_eeg`** | `25.00%` / `24.92%` | *Evaluated automatically in Script 30* |
| **`same_subj_diff_trial` / `time_shift` / `mismatched_audio`** | `25.06%` / `23.95%` / `24.90%` | *Evaluated automatically in Script 30* |
| **Decision Latency after Window End** | `512.12 ms` P95 (R1 batch trial amort.) | **`14.8–58.7 ms`** measured locally (`1.0x` incremental CPU) |

### Ready-to-Run Kaggle Commands (Mode B R1 Wall-Clock + Mode B R2 vs Mode A R2)

```python
%cd /kaggle/working/gaze_aad
!git pull origin realtime-h1b-deployment

import glob
ckpt = glob.glob("/kaggle/input/**/*165817Z", recursive=True)[0]

# 1. Mode B Real-Time Wall-Clock Paced R1 (20 trials, 5x speedup or 1.0x physical clock)
!python scripts/30_realtime_streaming_mode_b.py \
  --ckpt-dir "{ckpt}" \
  --tier R1 \
  --pace-mode realtime \
  --pace-speedup 5.0 \
  --device cuda \
  --norm-mode rolling_30s \
  --align-mode abs_time_pad \
  --cache-dir /kaggle/working/maestro_cache \
  --out-dir /kaggle/working/h1b_mode_b_R1_paced_cuda

# 2. Full 8,000-Window Mode B R2 Scientific Validation + Paired Comparison vs Mode A R2
!python scripts/30_realtime_streaming_mode_b.py \
  --ckpt-dir "{ckpt}" \
  --mode-a-dir /kaggle/working/h1b_replay_R2_cuda \
  --tier R2 \
  --pace-mode fast \
  --num-workers 4 \
  --device cuda \
  --norm-mode rolling_30s \
  --align-mode abs_time_pad \
  --cache-dir /kaggle/working/maestro_cache \
  --out-dir /kaggle/working/h1b_mode_b_R2_vs_mode_a
```

---

## 6. Limitations and Known Gaps

1. **Dataset-Scale Mode B Accuracy Not Yet Executed Locally**: Because raw MAESTRO `.parquet` and `.flac` files are hosted on an authenticated Hugging Face repository (`aspire-osu/maestro-eeg-dataset`, requiring `HF_TOKEN` on Kaggle), the 1,600-trial (`8,000`-window) scientific accuracy comparison between Mode A and Mode B has been implemented and integration-tested (`test_18`) but not yet executed on Kaggle. Mode B causal accuracy may differ from Mode A (`42.44%`) due to causal IIR phase response and shorter normalization history (`10s` at `pos 0` vs `30s` full-trial in Mode A).
2. **Zero-Phase Training vs Causal Streaming Filter Mismatch**: Frozen H1b checkpoints were trained on signals filtered with zero-phase `filtfilt`/`sosfiltfilt`. Although Mode B matches the `32.0 ms` polyphase resampler group delay across EEG and audio and uses causal 4th-order Butterworth filters on both streams, nonlinear IIR phase dispersion near the `1 Hz` EEG highpass corner cannot be eliminated without either a causal-preprocessed fine-tune (prohibited here) or a long-delay linear-phase FIR highpass (which would add `> 500 ms` latency).
3. **First-Window (`[0, 10s]`) Cold-Start Transients**: When `pre_anchor_warmup_sec = 0.0`, the `1 Hz` EEG Butterworth highpass filter requires `~1.0–1.5 s` for startup step transients to decay, and `rolling_30s` normalization has only `10s` of statistics at `T = 10s` (growing to `30s` by `T = 30s`). Allowing `>= 0.5–1.0 s` of pre-anchor stream warmup (`--pre-anchor-warmup-sec 0.5`, default) substantially damps filter startup ringing without using future samples.
4. **Physical Hardware & Source-Separation Requirements**: Mode B validates compatibility strictly for `500 Hz` EEG containing `FC5, T7, CP5, FC6, T8, CP6` and `4` separated `16 kHz` candidate audio streams. Deploying on behind-the-ear cEEGrid electrodes or unseparated microphone mixtures requires an upstream speech-separation front-end and domain-transfer validation.
5. **Whole-System Power Telemetry**: Hardware energy counters on Windows (`unavailable`) and Kaggle (`nvml`, `gpu_device_only_NOT_whole_system`) do not measure whole-system AC wall power or wireless EEG headset battery draw unless an external wattmeter trace is supplied via `--external-active-watts`.
