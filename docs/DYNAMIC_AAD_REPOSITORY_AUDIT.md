# Dynamic Candidate AAD — Stage 0 Repository, Baseline & Scientific Audit

> **Branch**: `product-dynamic-candidate-aad`  
> **HEAD Commit**: `236701cadb4f653231b80920499fb0ae7ad1cd9c` (`fix(62): support slow/fast keys from imu_seq_64hz_v1.npz`)  
> **Audit Scope**: Read-only forensic inspection of the Stage 3.6 frozen baseline, `DynamicCandidateAADNet`, headset-frame geometry, `ConfidenceAwareAudioController`, streaming runtimes, training/benchmark scripts, and `tests/test_dynamic_candidate_aad.py`.

---

## 1. Repository State & Baseline Verification

### 1.1 Git & Working-Tree State
- **Checked-out branch**: `product-dynamic-candidate-aad`
- **HEAD**: `236701cadb4f653231b80920499fb0ae7ad1cd9c`
- **Recent commits**:
  1. `236701cadb4f653231b80920499fb0ae7ad1cd9c` — `fix(62): support slow/fast keys from imu_seq_64hz_v1.npz`
  2. `598977366c577de83622f31f74c62c399d2ff9b1` — `feat(product): fix proportional time-aware audio controller, oracle benchmark, and dual-path IMU integration`
  3. `ac2bc0dd0ffaaa10b4d301bf8b81aff38842d1d3` — `feat(product): add DynamicCandidateAADNet, headset-frame relative geometry, and decoupled audio controller`
- **Pre-existing uncommitted changes** (untouched):
  - `M scripts/55_stage3_6_raw_realtime_system_benchmark.py`
  - `M src/evaluation/melt_telemetry.py`
  - `M src/evaluation/resource_monitor.py`
  - `M src/evaluation/stage3_6_system_metrics.py`
  - `M tests/test_stage3_6_raw_streaming_runtime.py`
  - `?? docs/FINAL_CAUSAL_6CH_EEG_AAD_REPORT.pdf`
  - `?? references/`

### 1.2 Baseline Test Execution
Executed `python -m pytest tests/test_dynamic_candidate_aad.py -q`:
- **Result**: `12 passed in 12.48s` (exit code `0`).
- **Coverage caveat**: All 12 tests use **synthetic** tensors/multi-sine audio (`_build_synthetic_inputs`, random unit vectors, constant-target 5-hop sessions) and do not test `cand_mask`, time-varying `K_t`, mid-trial target switches, real MAESTRO `.flac` audio, or pure `couple_logits` extraction from frozen H1b checkpoints.

### 1.3 Provisional Baseline Snapshot
| Metric / System | Observed Value | Source & Verification Status |
|---|---:|---|
| `H1b_3Seed` (10s, `n=8,000`) | `41.10%` (`0.4110`) | Verified in [`FINAL_CONFIRMATORY_STAGE3_6_REPORT.md`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/docs/FINAL_CONFIRMATORY_STAGE3_6_REPORT.md#L25) (`n=7,990`: `0.4108`, 30s overlap-agg: `0.5331`). **Note**: includes `spatial_heads["eeg"]` (`couple_logits + slot_sp`). |
| `STAGE3_6_FULL_FACTORIZED` (10s, `n=8,000`) | `49.60%` (`0.4960`) | Verified in [`FINAL_CONFIRMATORY_STAGE3_6_REPORT.md`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/docs/FINAL_CONFIRMATORY_STAGE3_6_REPORT.md#L29) (`n=7,990`: `0.4957`, 30s: `0.5719`). Fixed 4-chair-slot ensemble. |
| Provisional `EA + Gaze` (script `62` Kaggle) | `45.81%` | **Unverified locally** (reported from external Kaggle run; no `outputs/dynamic_candidate_aad/` JSON/NPZ persisted in repo; trained on contaminated `h1b_3seed_logits` + `probs_stage3_6_full`). |
| Provisional `EA + Gaze + IMU` (script `62` Kaggle) | `46.04%` | **Unverified locally** (same caveat as above). |
| `oracle_selection` SI-SDR gain | `+8.98 dB` (`+8.9778 dB`) | Verified in [`product_audio_benchmark_summary.json`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/outputs/product_benchmark/product_audio_benchmark_summary.json#L6) (`si_sdr_raw_db=-4.7948`, `si_sdr_enhanced_db=4.1830`, `tir_gain_db=+9.0730`, `n_sessions=10` synthetic). |

---

## 2. Full Call-Graph & Tensor Shapes

```text
[Offline / Kaggle Stage 3.6 & 3.8 Caches]
  ├── EEG (N, 640, 6) + Audio 8-band Gammatone (N, 4, 640, 8)
  │     └── RefCAADModel (src/models/ref_c_aad.py)
  │           ├── forward(..., include_spatial_head=True)  --> couple_logits (B,K) + slot_sp (B,K)  [CONTAMINATED]
  │           └── forward_candidate_coupling(eeg, audio)   --> couple_logits (B,K)                   [PURE EA]
  ├── Gaze causal 64 Hz (N, 640, 16) [CAUSAL_GAZE_CHANNELS]
  │     └── extract_headset_gaze_unit_vectors()            --> g_unit (N, T, 3), g_valid (N, T)
  └── IMU causal 64 Hz (N, 640, 8) slow + (N, 640, 10) fast [SLOW_CHANNELS, FAST_CHANNELS]
        ├── gx_corr_s, gy_corr_s, gz_corr_s * 30 deg/s -> rad/s  --> imu_gyro_head (N, T, 3)
        └── acc_dyn_x_s, acc_dyn_y_s, acc_dyn_z_s * 9.80665      --> imu_acc_head  (N, T, 3)

[Headset-Frame Candidate Geometry] (src/preprocessing/candidate_relative_geometry.py)
  └── compute_candidate_relative_features(g_unit, g_valid, cand_dir_head, doa_conf, imu_gyro_head, imu_acc_head, imu_valid)
        └── rel_feats (B, K, 14) [CANDIDATE_REL_FEATURE_NAMES]

[Dynamic Selector] (src/models/dynamic_candidate_aad.py)
  └── DynamicCandidateAADNet.forward(rel_feats, ea_logits, imu_slow, imu_fast, has_imu)
        ├── s_ea   = ea_logits * exp(log_ea_scale)                        (B, K)
        ├── s_gaze = gaze_scorer(rel_feats[..., _GAZE_IDX (8)])           (B, K)
        ├── h_imu  = DualPathCausalIMUTCN.encode(imu_slow, imu_fast)      (B, 16)  [zeroed if imu_conf==0]
        ├── s_imu  = imu_scorer([rel_feats[..., _IMU_IDX (7)], h_imu])    (B, K)
        ├── alpha_gaze = sigmoid(gate(q_vec)) * gaze_ok                   (B, K)
        ├── alpha_imu  = sigmoid(gate(q_vec)) * imu_ok                    (B, K)
        └── logits = s_ea + alpha_gaze * s_gaze + alpha_imu * s_imu       (B, K)  --> softmax -> probs (B, K)

[Decoupled Audio Controller] (src/deployment/audio_controller.py)
  ├── DynamicCandidateRollingAdapter.step_selector(...)  --> ctrl.update_attention(probs, delta_t, source_ids, has_doa)
  │     └── Time-aware EMA -> entropy/margin conf_level -> hysteresis -> target_gains_by_id[sid]
  └── Audio Callback Thread: ctrl.process_audio_frame(frames (K, N_samp), source_ids)
        └── Exponential gain ramp -> sum(frames * gain_traj, axis=0) / K -> tanh soft limiter -> out (N_samp,)
```

---

## 3. Confirmed Bugs, Scientific Risks & Exact Citations

### 3.1 Critical: H1b Spatial-Head & Teacher Contamination
1. **How `h1b_3seed_logits` was generated**:
   - In [`src/models/ref_c_aad.py`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/models/ref_c_aad.py#L494), `RefCAADModel` instantiates `self.spatial_heads = nn.ModuleDict({"eeg": SpatialHead(D_common, n_spk=n_classes)})`.
   - In [`RefCAADModel.forward`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/models/ref_c_aad.py#L712-L747), when `include_spatial_head=True`, `out["logits"] = couple_logits + slot_sp`, adding the fixed 4-speaker chair-slot head `spk_logits["eeg"]` gathered via `spk_of_slot`.
   - In [`scripts/54_stage3_6_confirmatory_audit_and_run.py`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/scripts/54_stage3_6_confirmatory_audit_and_run.py#L503-L508), `_eval_h1b_split_and_controls` explicitly computes `lg_c + slot_sp`, converts to canonical 4-speaker order via `_slots_to_canon`, and saves the sum into `worker_h1b_s{seed}.npz` ([`L652-L665`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/scripts/54_stage3_6_confirmatory_audit_and_run.py#L652-L665)). The 3-seed average is written to `stage3_6_oof_predictions.npz` as `h1b_3seed_logits` ([`L1850`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/scripts/54_stage3_6_confirmatory_audit_and_run.py#L1850), [`L1942`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/scripts/54_stage3_6_confirmatory_audit_and_run.py#L1942)).
   - Similarly, [`H1bOfflineRuntime.infer_single_window_timed`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/deployment/h1b_runtime.py#L217-L220) and [`BoundedInferenceQueue._execute_item`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/deployment/streaming_runtime.py#L540-L542) both add `spatial_heads["eeg"]` to `couple_logits` for `"logits"` (while returning `"couple_logits"` separately).
2. **Contamination in `scripts/62_dynamic_candidate_aad_train.py`**:
   - Line [`L456`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/scripts/62_dynamic_candidate_aad_train.py#L456) loads `ea_logits = z36["h1b_3seed_logits"]` (contains `spatial_heads["eeg"]`!).
   - Line [`L457`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/scripts/62_dynamic_candidate_aad_train.py#L457) loads `teacher_lg = log(probs_stage3_6_full)` for KL distillation (`distill_alpha=0.3`), which embeds `H1b` spatial head + `BiEEG` + `M1v2` + `WarmJoint` + `RichEEG96` fixed-room chair-slot priors!
   - **Impact**: Any `DynamicCandidateAADNet` trained with `62` as currently written is **not** location-independent; it leaks fixed MAESTRO room-slot biases through both `ea_logits` and the KL teacher.
3. **Pure extraction path**:
   - [`RefCAADModel.forward_candidate_coupling`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/models/ref_c_aad.py#L755-L761) calls `self.forward(eeg=eeg, audio=audio, include_spatial_head=False)["couple_logits"]`, which returns pure EEG-audio compatibility logits `(B, K)` for any `K` without `spatial_heads["eeg"]`.
   - **Important artifact note**: `worker_h1b_s*.npz` only store summed logits (`te_real`, `cal_real_f{fnum}`), and the frozen H1b checkpoint files (`checkpoints/h1b_s{42,100,2026}/fold_{00..04}.pt`) are external (Kaggle) artifacts not checked into this repository. Pure `couple_logits` therefore cannot be recovered from `worker_h1b_s*.npz` or `stage3_6_oof_predictions.npz` alone; Stage 1 must re-forward EEG + 8-band audio through the frozen H1b checkpoints via `forward_candidate_coupling`.

### 3.2 Critical: Candidate Geometry, Coordinate Frames & Physical Sign Contract
1. **Static world azimuths passed as headset-frame vectors**:
   - [`scripts/62_dynamic_candidate_aad_train.py`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/scripts/62_dynamic_candidate_aad_train.py#L475-L478) broadcasts the 4 fixed room azimuths `MAESTRO_SPEAKER_AZIMUTH_DEG = (-67.5, -22.5, 22.5, 67.5)` into `c_dirs_b` of shape `(n_win, 4, 3)` and passes them as `cand_dir_head` to `compute_candidate_relative_features`.
   - This ignores head rotation `R_head(t)` within each 10 s window / 30 s trial, treating world-fixed speakers as if they were glued to the headset frame.
2. **Axis & Sign Contract (`gaze3d` vs `azimuth_deg_to_head_unit_vec` vs Tobii IMU)**:
   - `azimuth_deg_to_head_unit_vec` ([`candidate_relative_geometry.py`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/preprocessing/candidate_relative_geometry.py#L45-L51)) defines `d_k = [sin(az), 0, cos(az)]` (`+X` = right, `+Y` = up, `+Z` = forward).
   - `gaze3d` in MAESTRO ([`54_stage3_6_confirmatory_audit_and_run.py`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/scripts/54_stage3_6_confirmatory_audit_and_run.py#L1095), [`gaze_features.py`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/preprocessing/gaze_features.py#L159)) computes `az = arctan2(g3x, g3z)`, which matches `+X` = right, `+Z` = forward.
   - Tobii IMU ([`imu_preprocessing.py`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/preprocessing/imu_preprocessing.py#L5), [`L148`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/preprocessing/imu_preprocessing.py#L148)) has `ay ≈ +9.81 m/s^2` (`+Y` = up).
   - However, [`40_er_aad_stage2_2_signed_yaw_vel.py`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/scripts/40_er_aad_stage2_2_signed_yaw_vel.py#L90) explicitly negates `gy_corr` (`gy_corr = -kin["gyro_corr"][:, 1]`) to match MAESTRO azimuths, and [`imu_preprocessing.py`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/preprocessing/imu_preprocessing.py#L186) flags that the native Tobii `gy` sign must be calibrated against `+az`!
   - **Physical sign of `dot(omega, cross(g, d_k))`** ([`candidate_relative_geometry.py`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/preprocessing/candidate_relative_geometry.py#L148-L149)):
     - With `+X` right / `+Y` up / `+Z` forward (left-handed), `g = (0, 0, 1)` (straight ahead) and `d_k = (sin(az), 0, cos(az))` (`az > 0` right) give `cross(g, d_k) = (0, +sin(az), 0)`.
     - Under the right-hand gyro rule about `+Y` (up), a right turn is clockwise-from-above ⇒ `ω_y < 0`.
     - [`scripts/62_dynamic_candidate_aad_train.py`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/scripts/62_dynamic_candidate_aad_train.py#L465-L470) feeds native `gx_corr_s, gy_corr_s, gz_corr_s` without sign calibration against `gaze3d` and `azimuth_deg_to_head_unit_vec`. Thus native `+gy` vs `-gy_corr` (used in [`40_er_aad_stage2_2_signed_yaw_vel.py`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/scripts/40_er_aad_stage2_2_signed_yaw_vel.py#L90)) remains **UNRESOLVED**, and the physical sign of `dot(omega, cross(g, d_k))` is **unverified** until empirically tested on MAESTRO trials with simultaneous `Δgaze_x` / `Δaz` and `gy_corr` during head turns.

### 3.3 High: Dynamic Candidate-Set Gaps (`cand_mask`, `K_t`, Arrival/Disappearance)
1. **No `cand_mask` in `DynamicCandidateAADNet`**:
   - [`DynamicCandidateAADNet.forward`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/models/dynamic_candidate_aad.py#L99-L152) accepts no `cand_mask` and applies `F.softmax(logits, dim=-1)` ([`L151`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/models/dynamic_candidate_aad.py#L151)) across all `n_cand` slots. Padded/inactive slots receive non-zero `s_gaze` / `s_imu` (due to `bias=True` in `nn.Linear` at [`L54-L61`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/models/dynamic_candidate_aad.py#L54-L61) and [`L78-L85`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/models/dynamic_candidate_aad.py#L78-L85)), stealing softmax probability mass from active candidates.
2. **No `cand_mask` in `compute_candidate_relative_features`**:
   - [`compute_candidate_relative_features`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/preprocessing/candidate_relative_geometry.py#L70-L97) clamps `d_norm` to `1e-6` ([`L96`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/preprocessing/candidate_relative_geometry.py#L96)) without masking inactive candidates.
3. **Hardcoded `K = 4` in training**:
   - [`scripts/62_dynamic_candidate_aad_train.py`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/scripts/62_dynamic_candidate_aad_train.py#L477-L478) hardcodes `(n_win, 4, 3)` and `doa_c = np.ones((n_win, 4))`, never training with variable `K_t ∈ {2, 3, 4, 5, 6}` or `cand_mask`.
4. **Stale state & abrupt drop bugs in `ConfidenceAwareAudioController`**:
   - [`ConfidenceAwareAudioController.update_attention`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/deployment/audio_controller.py#L204-L216) updates `self.ema_by_id`, `self.current_gains_by_id`, and `self.target_gains_by_id` for `sid in sids`, **never pruning** disappeared `sid`s. If a source leaves and later re-enters (or an ID is recycled), it inherits stale EMA probability and stale gain!
   - At [`L256-L265`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/deployment/audio_controller.py#L256-L265), if `self.active_source_id` disappears from `sids` while `conf_level > 0.0`, `target_gains_by_id` is reset to `1.0`, but `self.active_source_id` is NOT cleared to `None`, leaving `source_switch_count` and hysteresis state inconsistent until a new winner passes `hysteresis_updates`.

### 3.4 High: Reliability Gates & Stale Sensors
1. **Binary cliff at `q_gaze > 0.0` / `q_imu > 0.0`**:
   - [`DynamicCandidateAADNet.forward`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/models/dynamic_candidate_aad.py#L121-L122) computes `gaze_ok = (q_vec[:, :, 0] > 0.0) & (q_vec[:, :, 1] > 0.0)` and `imu_ok = (q_vec[:, :, 2] > 0.0) & (q_vec[:, :, 1] > 0.0)`.
   - A window with `q_gaze = 0.01` (99% missing/stale gaze) passes `gaze_ok = 1.0` identically to `q_gaze = 1.0`, and `gaze_reliability_gate` ([`L88-L92`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/models/dynamic_candidate_aad.py#L88-L92)) is an unconstrained MLP with no monotonicity or zero-floor guarantee at low `q_gaze`.
2. **Entangled `s_imu` / `imu_ok` gating**:
   - [`compute_candidate_relative_features`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/preprocessing/candidate_relative_geometry.py#L141-L159) zeroes `head_toward` and `head_toward_abs` when `gaze_conf == 0` (`all_ok`), while `head_acc_toward` uses `imu_doa_ok` (does not need gaze).
   - Meanwhile, [`DynamicCandidateAADNet`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/models/dynamic_candidate_aad.py#L122-L148) gates all of `s_imu` (including `h_imu` from `DualPathCausalIMUTCN`) by `imu_ok = (q_imu > 0) & (q_doa > 0)`. Neither `h_imu` nor `head_acc_toward` should require gaze, and `h_imu` should not be conflated with DOA-dependent directional terms.

### 3.5 High: Audio Controller & Benchmark Gaps
1. **Synthetic multi-sine signals vs real MAESTRO `.flac` mixtures**:
   - [`scripts/63_product_audio_benchmark.py`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/scripts/63_product_audio_benchmark.py#L86-L90) synthesizes `env * (0.25 * sin(2*pi*f0*t) + 0.08 * normal)`. It never loads real MAESTRO `.flac` audio streams.
2. **Hardcoded telemetry**:
   - [`scripts/63_product_audio_benchmark.py`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/scripts/63_product_audio_benchmark.py#L161-L162) hardcodes `"no_doa_fallback_frac": 0.0 if has_doa else 1.0` and `"invalid_sensor_fallback_frac": 0.0`, ignoring `ctrl.n_no_doa` and `ctrl.n_invalid_sensor` tracked in [`audio_controller.py`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/deployment/audio_controller.py#L197-L200).
3. **No mid-trial target switching**:
   - [`scripts/63_product_audio_benchmark.py`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/scripts/63_product_audio_benchmark.py#L79-L82) holds `yt = int(y_true[start])` constant over each 5-hop session, yielding `source_switch_count = 0` in [`product_audio_benchmark_summary.json`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/outputs/product_benchmark/product_audio_benchmark_summary.json#L19).
4. **`1/K` mix scaling in `process_audio_frame`**:
   - [`ConfidenceAwareAudioController.process_audio_frame`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/deployment/audio_controller.py#L319) computes `mixed = np.sum(frames * gain_traj, axis=0) / max(float(k), 1.0)`. Dividing by `K` causes `-20 log10(K)` dB attenuation and an abrupt loudness jump whenever `K_t` changes, instead of `y[n] = sum_k G_k[n] s_k[n]` (or unity-target-gain normalization).
5. **Missing temperature calibration `T`**:
   - [`AudioControllerConfig.temperature`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/deployment/audio_controller.py#L49) is bypassed whenever `probs` (not `logits`) are passed ([`L175-L185`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/deployment/audio_controller.py#L175-L185)), which is how both [`DynamicCandidateRollingAdapter.step_selector`](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/src/deployment/stage3_6_streaming_runtime.py#L2793-L2800) and `63_product_audio_benchmark.py` invoke it.

---

## 4. Concrete Stage 1–6 Remediation Contracts

- **Stage 1 (Pure `couple_logits` & Coordinate/Sign Contract)**:
  - Export pure `couple_logits` (and `calibration_16` / `outer_test_20` indices) directly from frozen H1b checkpoints via `RefCAADModel.forward_candidate_coupling(eeg, audio)` — zero `spatial_heads["eeg"]` contamination.
  - Verify Tobii `gy_corr` sign vs `gaze3d` (`arctan2(g3x, g3z)`) on MAESTRO trials; enforce a single documented headset-frame convention (`+X` right, `+Y` up, `+Z` forward, or explicit RH basis) across `imu_sequence_builder`, `candidate_relative_geometry`, and `AudioSourceManager`.
  - Compute time-varying `cand_dir_head (B, K, T, 3)` by rotating world-frame DOAs with causal 6D VQF-style short-horizon head orientation `R_head(t)` rather than broadcasting static room azimuths.
- **Stage 2 (`DynamicCandidateAADNet` & Reliability Hygiene)**:
  - Add `cand_mask: torch.Tensor | None` to `compute_candidate_relative_features` and `DynamicCandidateAADNet.forward`, masking inactive slots to `-inf` before `F.softmax` and zeroing masked outputs.
  - Replace the `q > 0.0` binary cliff with smooth/thresholded reliability gating (`alpha_k^G`, `alpha_k^M` anchored at `0` when `q < q_min`), decouple gaze-free IMU terms (`h_imu`, `head_acc_toward`) from `gaze_conf`, and train with variable `K_t ∈ {2..6}` and `cand_mask` + pure `couple_logits` (no `probs_stage3_6_full` teacher).
  - Fit calibration temperature `T` strictly on `calibration_16` logits.
- **Stage 3 (`AudioSourceManager` & Causal Temporal Filtering)**:
  - Implement `AudioSourceManager` separating `source_id`, `track_id`, `stream_id`, and `candidate_index`, with Hungarian/Bayesian moving-source association and track birth/death lifecycle.
  - Compare Time-Aware EMA vs Causal Bayesian/HMM switch-aware filter + latency compensation.
- **Stage 4 (Audio Controllers A/B/C & Topology Renderers)**:
  - Remove `1/K` mix scaling in `process_audio_frame` (use `y[n] = sum_k G_k[n] s_k[n]` with safety limiter), prune disappeared `source_id`s from `ema_by_id` / `gains_by_id`, and clear `active_source_id` cleanly on disappearance.
  - Implement Controller B (Heintz 2024 chance-centred probabilistic gain `delta_k = (1/N)*(p_k - 1/K_t)`) and Controller C (Hybrid), plus Topology A/B/C renderers.
- **Stage 5 & 6 (Real-Audio Benchmark, Negative Controls & Product E2E)**:
  - Upgrade `63_product_audio_benchmark.py` to evaluate on real MAESTRO `.flac` mixtures, mid-trial target switches, dynamic `K_t` arrival/disappearance, aggregated `ctrl.n_no_doa` / `ctrl.n_invalid_sensor` telemetry, and full negative controls (zero EEG, shuffled EEG, mismatched EEG-audio, wrong source association, random ordering, source arrival/removal, random gain, oracle).
