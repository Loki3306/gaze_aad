# Dynamic Candidate-Conditioned Multimodal AAD — Staged Implementation Plan

**Status:** Execution Plan (Part V)  
**Prerequisite:** Stage 0 Repository Audit (`docs/DYNAMIC_AAD_REPOSITORY_AUDIT.md`) and Architecture Spec (`docs/DYNAMIC_AAD_FINAL_ARCHITECTURE.md`).

---

## 1. Stage Dependency Graph

```
Stage 0 (Audit & Baseline Freeze)
   │
   ▼
Stage 1 (Pure couple_logits Extraction & Coordinate-Sign Verification)
   │
   ▼
Stage 2 (Dynamic Candidate Core: AudioSourceManager, cand_mask, Continuous Gates, Temp T)
   │
   ├──────────────────────────────┐
   ▼                              ▼
Stage 3 (6D VQF Orientation &     Stage 4 (Controllers A/B/C, Renderers Top-A/B/C,
 Causal HMM Switch Filter)         & Real MAESTRO .flac Mixture Benchmark)
   │                              │
   └──────────────┬───────────────┘
                  ▼
Stage 5 (Full 8-Control Negative-Control & Stress-Test Suite)
                  │
                  ▼
Stage 6 (End-to-End Streaming Integration, MELT Telemetry & Release Freeze)
```

---

## 2. Parallel Worker File Ownership Matrix

To prevent merge conflicts, parallel workers must strictly respect these disjoint file boundaries:

| Stage / Worker | Owned Files (Write) | Read-Only Dependencies |
|---|---|---|
| **Stage 0 (`@auditor`)** | `docs/DYNAMIC_AAD_REPOSITORY_AUDIT.md` | All `src/`, `scripts/`, `tests/` |
| **Stage 1 (`@stage1-extract`)** | `scripts/64_extract_pure_h1b_couple_logits.py`, `tests/test_stage1_pure_coupling_and_signs.py` | `src/models/ref_c_aad.py`, `src/preprocessing/candidate_relative_geometry.py` |
| **Stage 2 (`@stage2-core`)** | `src/deployment/audio_source_manager.py`, `src/models/dynamic_candidate_aad.py`, `src/preprocessing/candidate_relative_geometry.py`, `scripts/62_dynamic_candidate_aad_train.py`, `tests/test_dynamic_candidate_core.py` | `src/models/ref_c_aad.py`, `src/models/imu_dual_path_tcn.py` |
| **Stage 3 (`@stage3-vqf-hmm`)** | `src/deployment/imu_streaming_preprocessor.py`, `src/deployment/temporal_attention_filter.py`, `tests/test_vqf_and_hmm_filter.py` | `src/data/imu_sequence_builder.py` |
| **Stage 4 (`@stage4-audio`)** | `src/deployment/audio_controller.py`, `src/deployment/audio_renderer.py`, `scripts/63_product_audio_benchmark.py`, `tests/test_audio_controllers_and_renderers.py` | `src/deployment/audio_source_manager.py`, `src/data/audio_loader.py` |
| **Stage 5 (`@stage5-controls`)** | `scripts/65_dynamic_aad_negative_controls.py`, `tests/test_dynamic_aad_negative_controls.py` | Outputs of Stages 1–4 |
| **Stage 6 (`@stage6-runtime`)** | `src/deployment/stage3_6_streaming_runtime.py`, `src/evaluation/melt_telemetry.py`, `scripts/66_dynamic_aad_streaming_e2e.py`, `tests/test_dynamic_aad_streaming_e2e.py` | Outputs of Stages 2–5 |

---

## 3. Detailed Stage Specifications & Acceptance Criteria

### Stage 0: Repository, Baseline & Scientific Audit *(Gate)*
- **Deliverable:** `docs/DYNAMIC_AAD_REPOSITORY_AUDIT.md`.
- **Scope:** Document branch/HEAD, baseline numbers, H1b `spatial_heads["eeg"]` contamination in `h1b_3seed_logits`, Tobii coordinate/sign conventions, `cand_mask` gaps, binary `> 0` gate flaw, and synthetic-audio benchmark gaps.
- **Acceptance:** `pytest tests/test_dynamic_candidate_aad.py -q` baseline recorded; all file:line citations verified.

### Stage 1: Pure `couple_logits` Extraction & Axis/Sign Verification
- **Tasks:**
  1. Load frozen 5-fold H1b checkpoints (`h1b_s{42,100,2026}/fold_{00..04}.pt`) and re-forward with `include_spatial_head=False` to extract uncontaminated `couple_logits` on `calibration_16` and `outer_test_20` across all 8,000 MAESTRO windows. **Artifact Boundary:** `h1b_s*/` checkpoints are external (Kaggle) artifacts not committed in the local repository, and `worker_h1b_s*.npz` only stores summed logits (`te_real`). If the external checkpoints are missing, Stage 1 must **stop and report** the missing artifact rather than falling back to contaminated `te_real`.
  2. Empirically verify `gyro_axis_sign` (`+gy` vs `-gy`) and `gaze3d` (`+x, +z`) against MAESTRO speaker azimuths `(-67.5, -22.5, +22.5, +67.5)` so `dot(omega_head, cross(g, d_k)) > 0` during rightward turns. Any required sign fix in `src/preprocessing/candidate_relative_geometry.py` is handed off to `@stage2-core` (Stage 1 remains read-only on `src/`).
- **Acceptance Criteria:**
  - Zero `spatial_heads["eeg"]` contribution: `max |couple_logits(zero_eeg)| <= 1e-6`.
  - Canonical **slot-permutation equivariance** of extracted `couple_logits`: `max_diff < 1e-5` (logits permute identically with candidates).
  - Sign verification test passes on synthetic and MAESTRO turn-onset windows.
  - Missingness audit of `has_gaze_w` and `has_imu` stratified by subject, trial, window index, attended speaker, and split.

### Stage 2: Dynamic Candidate Core (`AudioSourceManager`, `cand_mask`, Continuous Gates, Temp `T`)
- **Tasks:**
  1. Implement `AudioSourceManager` (`src/deployment/audio_source_manager.py`) with `source_id`, `track_id`, `stream_id`, `candidate_index`, Hungarian bipartite matching (`linear_sum_assignment`), head-motion prediction, and `TENTATIVE -> CONFIRMED -> COASTING -> DELETED` lifecycle.
  2. Add `cand_mask: (B, K_max)` to `compute_candidate_relative_features`, `DynamicCandidateAADNet`, masked `couple_logits` centering, and masked `quantile_match_multiband_candidates`.
  3. Replace binary `q > 0` gates with continuous multiplicative gating `q_gaze * q_doa * sigmoid(...)` and `q_imu * q_doa * sigmoid(...)`; decouple `head_acc_toward` and `h_imu` from `gaze_conf`.
  4. **Drop `probs_stage3_6_full` KL teacher** in `scripts/62_dynamic_candidate_aad_train.py` (it contains `spatial_heads` and fixed-layout logits); train and fit calibration temperature $T > 0$ strictly on `calibration_16` using **pure `couple_logits` only** (with variable-$K_t$ masking augmentation $K_t \in \{2,3,4,5,6\}$).
  5. **Dependency Note:** Stage 2 uses static `MAESTRO_SPEAKER_AZIMUTH_DEG` strictly as a **labelled oracle-DOA proxy** (no location-independence claim from static azimuths alone). Time-varying `cand_dir_head(t)` with headset rotation compensation (`R_head(t)`) depends on Stage 3's 6D VQF orientation.
- **Acceptance Criteria:**
  - Exact `cand_mask` invariance: padding 0..4 inactive dummy slots changes active `probs` by `< 1e-5` and `sum_{active} probs == 1.0`.
  - Permutation equivariance for $K_t \in \{2, 3, 4, 5, 6\}$ (`< 1e-5`), SO(3) rotation invariance (`< 1e-4`).
  - Smooth gate attenuation: `q_gaze = 0.01` yields `alpha_gaze <= 0.01`; `q_doa = 0.0` yields `logits == s_ea` (`0.0` diff).
  - All primary accuracy/CE claims reported with **content- AND subject-clustered bootstrap 95% CIs** (window-level McNemar p-values treated as nominal only), alongside missingness audit by subject/trial/window/speaker/split. Non-significant results reported strictly as *no evidence under the tested configuration*.

### Stage 3: Causal 6D VQF Orientation & Causal Bayesian/HMM Switch Filter
- **Tasks:**
  1. Upgrade `StatefulCausalIMUPreprocessor` with causal 6D quaternion strapdown + motion-gated accelerometer inclination correction (VQF-style), explicitly retaining short-horizon relative yaw ($\le 10\text{ s}$) without magnetometer world-heading claims.
  2. Implement `CausalTemporalAttentionFilter` (`ema` vs `hmm` switch-aware filter with birth/death renormalization and turn/saccade onset latency compensation).
- **Acceptance Criteria:**
  - Strict causality bit-exactness: perturbing IMU/probability inputs at $t' > t$ produces `0.0` diff for $\le t$.
  - 6D VQF inclination error $< 1.5^\circ$ on synthetic dynamic-acceleration + rotation profiles.
  - On simulated mid-trial attention switches ($T_{\text{switch}} = 10\text{ s}$), HMM+latency compensation reduces switching latency vs baseline EMA without increasing false-switch rate on stationary trials.

### Stage 4: Audio Controllers (A, B, C), Topology Renderers & Real MAESTRO Audio Benchmark
- **Tasks:**
  1. Extend `audio_controller.py` with Controller B (Heintz 2024 $\delta_k = \frac{1}{N_{\text{step}}}(p_k - \frac{1}{K_t})$) and Controller C (Hybrid certainty-modulated Heintz). Any `ConfidenceAwareAudioController.update_attention` signature changes must preserve backward compatibility or be coordinated with `DynamicCandidateRollingAdapter` in `src/deployment/stage3_6_streaming_runtime.py` (Stage 6).
  2. Implement `audio_renderer.py` with Topology A (`StreamMixerRenderer` with fixed-headroom loudness preservation), Topology B (`BeamformerRendererAdapter` MVDR/LCMV interface), and Topology C (`MonoExtractionBoundary` protocol).
  3. Upgrade `scripts/63_product_audio_benchmark.py` to support **real MAESTRO `.flac` 4-speaker mixtures** (and dynamic $K_t$ arrival/removal/switch episodes), comparing Controllers A, B, and C.
- **Acceptance Criteria:**
  - Controller B & C handle dynamic $K_t$ arrival/departure without gain discontinuities or `NaN`s.
  - Real-audio MAESTRO benchmark achieves positive SI-SDR and TIR gain under oracle and calibrated multimodal predictions, with `clipping_rate < 1e-3` and `max_output_peak <= safety_peak`.

### Stage 5: Full 8-Control Negative-Control & Stress-Test Suite
- **Tasks:** Implement `scripts/65_dynamic_aad_negative_controls.py` and `tests/test_dynamic_aad_negative_controls.py` executing all 8 mandatory controls on identical `outer_test_20` / real-audio splits:

| # | Negative Control | Intervention | Expected Result / Pass Gate |
|---|---|---|---|
| 1 | **Zero EEG** | `eeg = 0` | `couple_logits == 0` (`<= 1e-6`), selector falls back to gaze/IMU if present, or `1/K_t` if `no_doa`. |
| 2 | **Shuffled EEG** | Trial/subject-matched wrong-trial EEG | `s_ea` accuracy collapses to chance (`~1/K_t`), no EEG-spatial shortcut leakage. |
| 3 | **Mismatched EEG-Audio** | Permute audio candidate streams relative to EEG | `s_ea` collapses to chance; overall accuracy drops significantly vs matched. |
| 4 | **Wrong Source Association** | Mis-map `source_id -> stream_id` or invert `d_k` | Controller boosts wrong speaker (`SI-SDR` / `TIR` gain drops `< 0 dB`), proving real spatial/ID dependence. |
| 5 | **Random Candidate Ordering** | Randomize `candidate_index` per window | Exact identical `source_id` accuracy, SI-SDR, and TIR (`diff < 1e-5`). |
| 6 | **Source Arrival / Removal** | Drop/add candidates mid-session ($K_t: 4 \to 3 \to 5 \to 2$) | No crash, `sum(probs) == 1.0`, smooth gain ramp without clicks, `1/K_t` adapts. |
| 7 | **Random Gain** | Uniform random gains in `[-6, +4] dB` | `TIR gain ≈ 0 dB` (null audio floor); model-driven controller must significantly exceed random gain. |
| 8 | **Oracle Selection** | Ground-truth `p_k = 0.97` | Establishes upper-bound SI-SDR / TIR ceiling for Topology A & controller comparison. |

### Stage 6: End-to-End Streaming Validation, MELT Telemetry & Freeze
- **Tasks:** Integrate Modules A–J into `Stage36StreamingRuntime` (or `DynamicAADStreamingRuntime`), emit full MELT telemetry (`metrics.csv`, `events.jsonl`, `logs.jsonl`, `traces.jsonl`), run paced `1x` real-time replay + 16-fold LOSO audit.
- **Acceptance Criteria:**
  - Zero deadline misses (`deadline_missed == 0`) at `1.0x` real-time pacing (`hop_sec = 0.5–1.0 s`).
  - Audio callback thread p99 latency `< 5.0 ms` (decoupled from neural inference).
  - Full regression suite passes (`pytest` across all Stage 1–6 tests).

---

## 4. Real-Audio vs. Synthetic Validation Boundaries

1. **Synthetic Fixtures (`--synthetic-smoke`):** Permitted *only* for unit tests, shape/causality/equivariance checks, and CI smoke verification. **Never** report synthetic SI-SDR, TIR, or accuracy numbers as product or scientific performance.
2. **MAESTRO Real-Audio Mixtures:** Required for all Stage 1, 2, 4, 5, and 6 quantitative claims. Note explicitly that MAESTRO provides clean separated `.flac` speaker tracks (Topology A) and fixed room azimuths (`-67.5°..+67.5°` as an **Oracle-DOA geometric proxy**, not a real microphone-array DOA estimator).
3. **Topology B & C Boundary:** Until multi-microphone array recordings (Topology B) or a causal mono TSE front-end (Topology C) are evaluated on real overlapping mixtures, Topology B/C interfaces are validated as architectural adapters/contracts rather than claimed end-to-end acoustic gains.
