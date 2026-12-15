# Dynamic Candidate-Conditioned Multimodal AAD — Validation Report

**Status:** Stages 0–6 Implemented; Local CI / Synthetic Verification Complete; Real-Data Kaggle Evaluation Pending  
**Scope:** End-to-end validation summary for the causal, location-independent, permutation-equivariant, arbitrary-$K_t$ Dynamic Candidate-Conditioned AAD system (`docs/DYNAMIC_AAD_FINAL_ARCHITECTURE.md`, `docs/DYNAMIC_AAD_IMPLEMENTATION_PLAN.md`).

> [!IMPORTANT]
> **Strict Honest Boundary:** All local test numbers below are **unit, contract, causality, equivariance, and `--synthetic-smoke` CI verifications**. They must **NOT** be reported as scientific AAD accuracy, real-audio SI-SDR, or TIR product performance. Real-data evaluation on MAESTRO requires external Kaggle artifacts listed in Section 3.

---

## 1. Stage 0–6 Implementation Summary

| Stage | Key Deliverables | Status |
|---|---|---|
| **Stage 0 — Audit** | `docs/DYNAMIC_AAD_REPOSITORY_AUDIT.md` documenting baseline, `spatial_heads["eeg"]` contamination in `h1b_3seed_logits`, Tobii IMU axis/sign hypotheses, `cand_mask` gaps, binary `> 0` gate flaw, and synthetic-audio gaps. | Complete |
| **Stage 1 — Pure `couple_logits` & Sign Check** | `scripts/64_extract_pure_h1b_couple_logits.py`, `tests/test_stage1_pure_coupling_and_signs.py`. Enforces `forward_candidate_coupling` (`include_spatial_head=False`), fail-closed exit code `2` when external H1b checkpoints are missing (never touches `te_real`), slot-permutation equivariance, empirical `s_gy in {+1, -1}` check, and stratified missingness audit. | Implemented & unit-verified (real extraction pending Kaggle checkpoints) |
| **Stage 2 — Dynamic Candidate Core** | `src/deployment/audio_source_manager.py` (Hungarian matching, Rodrigues head-motion prediction, `TENTATIVE -> CONFIRMED -> COASTING -> DELETED` lifecycle), `src/preprocessing/candidate_relative_geometry.py` (`cand_mask`, gravity-removed linear accel contract), `src/models/dynamic_candidate_aad.py` (masked `ea_logits` centering/softmax, continuous multiplicative gates `q_gaze * q_doa * sigmoid`, `q_imu * q_doa * sigmoid`, decoupled `h_imu`, temperature `T` buffer + `fit_temperature`), `scripts/62_dynamic_candidate_aad_train.py` (dropped `probs_stage3_6_full` KL teacher, variable-$K_t$ masking, clustered bootstrap CIs). | Implemented & unit-verified (real training pending Stage 1 outputs) |
| **Stage 3 — 6D VQF & HMM Switch Filter** | `src/deployment/imu_streaming_preprocessor.py` (`CausalVQF6D` attached additively to `StatefulCausalIMUPreprocessor(enable_vqf=True)`, short-horizon relative yaw `<= 10 s`, no-magnetometer caveat), `src/deployment/temporal_attention_filter.py` (`CausalTemporalAttentionFilter` with `ema` / `hmm`, dynamic birth/death renormalization, turn/saccade onset hazard boost). | Implemented & unit-verified |
| **Stage 4 — Controllers & Renderers** | `src/deployment/audio_controller.py` (Controller A `A_conf`, B `B_heintz`, C `C_hybrid`, stale-ID purge, `active_source_id` clearing on disappearance/`K_t==1`, fixed `mix_reference_k`, temperature `T`), `src/deployment/audio_renderer.py` (Topology A `StreamMixerRenderer`, Topology B `BeamformerRendererAdapter` stub, Topology C `MonoExtractionBoundary` protocol), `scripts/63_product_audio_benchmark.py`. | Implemented & synthetic-verified (real `.flac` benchmark pending MAESTRO audio) |
| **Stage 5 — 8-Control Negative-Control Suite** | `scripts/65_dynamic_aad_negative_controls.py`, `tests/test_dynamic_aad_negative_controls.py` covering Zero EEG, Shuffled EEG, Mismatched EEG-Audio, Wrong Source Association, Random Candidate Ordering, Source Arrival/Removal, Random Gain, and Oracle Selection. | Implemented & synthetic-verified (real-data run pending Stage 1/2/4 artifacts) |
| **Stage 6 — Streaming Runtime & MELT** | `src/evaluation/melt_telemetry.py` (`DYNAMIC_AAD_METRIC_KEYS`, Module-J event types, thread-safe `record_dynamic_aad_hop_metrics`, heterogeneous CSV flush), `src/deployment/stage3_6_streaming_runtime.py` (`DynamicAADRuntimeConfig`, `DynamicAADStreamingRuntime` with lock-separated decoupled `render_audio_frame`), `scripts/66_dynamic_aad_streaming_e2e.py`, `tests/test_dynamic_aad_streaming_e2e.py`. | Implemented & synthetic-verified |

---

## 2. Verified Local Test Results (Exact `pytest` Outputs)

All results below are from independent verifier runs or Stage 6 local verification on CPU:

| Stage | Command | Exact Result | Source |
|---|---|---|---|
| **Stage 1** | `pytest tests/test_stage1_pure_coupling_and_signs.py -q` | `9 passed in 5.24s` | Verifier #51 |
| **Stage 2** | `pytest tests/test_dynamic_candidate_core.py tests/test_dynamic_candidate_aad.py -q` | `24 passed in 13.63s` | Verifier #58 |
| **Stage 3** | `pytest tests/test_vqf_and_hmm_filter.py -q` | `8 passed in 18.30s` | Verifier #59 |
| **Stage 4** | `pytest tests/test_audio_controllers_and_renderers.py tests/test_dynamic_candidate_aad.py -q` | `35 passed in 15.06s` | Verifier #53 |
| **Stage 5** | `pytest tests/test_dynamic_aad_negative_controls.py -q` | `5 passed in 6.62s` | Verifier #61 |
| **Stage 6** | `python -m pytest tests/test_dynamic_aad_streaming_e2e.py -q` | `10 passed in 4.24s` | Stage 6 local run |

### Key Verified Stage 6 Properties
- **Decoupled Audio Callback Latency:** `p99_ms < 5.0 ms` under concurrent 35 ms blocked neural forward pass (`_SlowSelector`).
- **Paced Replay:** `scripts/66_dynamic_aad_streaming_e2e.py --synthetic-smoke --duration-sec 1.5 --hop-sec 0.5 --speedup 1.0` reports `deadline_missed == 0`, `p99_ms < 5.0 ms`, and `data_label == "SYNTHETIC_CI_SMOKE_ONLY_NOT_REAL_PERFORMANCE"`.
- **MELT Telemetry:** `metrics.csv`, `events.jsonl`, `logs.jsonl`, and `traces.jsonl` are all emitted atomically, non-empty, and contain required Module-J fields (`active_k`, `audio_callback_ms`, `deadline_missed`, `filter_type`, `controller_mode`, trace parent/child spans).
- **Fail-Closed Real-Data Mode:** `scripts/66_dynamic_aad_streaming_e2e.py` exits with code `2` when `--data-npz` or `--selector-ckpt` is missing.
- **Stage 3.6 Backward Compatibility:** `RUNTIME_IDENTITY == "STAGE3_6_FULL_FACTORIZED"`, `len(STAGE3_6_LATENCY_SPAN_KEYS) == 25`, `DynamicCandidateRollingAdapter.step_selector` backward compatible, and mixed Stage 3.6 + Dynamic AAD rows flush cleanly to `metrics.csv`.

---

## 3. Real-Data Kaggle Blockers

The following external artifacts are **not present in the local repository**, blocking real-data claims for Stages 1, 2, 4, 5, and 6:

1. **Frozen 5-fold H1b checkpoints** (`h1b_s{42,100,2026}/fold_{00..04}.pt`) — required by Stage 1 to extract uncontaminated `couple_logits` (`include_spatial_head=False`). Local `worker_h1b_s*.npz` files contain summed logits (`te_real`) contaminated by `spatial_heads["eeg"]` and are explicitly rejected by Stage 1.
2. **MAESTRO preprocessed `.npz` bundles & raw `.flac` 4-speaker audio** — required for:
   - Stage 1 empirical IMU `gyro_axis_sign` verification (`+gy` vs `-gy`) on real Tobii turn-onset windows (`ay ≈ +9.81 m/s^2`, `+Y = up`).
   - Stage 2 real training and `calibration_16` temperature fitting ($T > 0$) + content-/subject-clustered bootstrap CIs.
   - Stage 4 real-audio Topology-A SI-SDR / TIR benchmark across Controllers `A_conf`, `B_heintz`, and `C_hybrid`.
   - Stage 5 real-data 8-control negative-control evaluation on `outer_test_20`.
   - Stage 6 real-data 1.0x paced replay with real `.flac` audio and trained selector checkpoint.

---

## 4. Scientific & Causality Boundaries

1. **Window-Level Neural Scorer (Non-Causal Within Window):** `RefCAADModel` (`direction="centred"`, `GroupNorm` over time, symmetric crop `bw = (RF - 1) // 2`) is **window-level non-causal** within each 10 s window. It is **not** prefix-causal or sample-by-sample streaming causal. Note from Stage 5: `direction="past"` leaks boundary transients on zero EEG due to uncropped left zero-pad + conv bias, whereas `direction="centred"` yields exact `0.0`.
2. **Causal Downstream Stack:** `CausalVQF6D`, `CausalTemporalAttentionFilter` (`ema` / `hmm`), `AudioSourceManager`, `AudioController` (`A_conf` / `B_heintz` / `C_hybrid`), and `StreamMixerRenderer` are strictly causal step-by-step.
3. **6D Orientation Drift Limit:** `CausalVQF6D` has no magnetometer. It provides drift-free tilt (pitch/roll) and gravity vector plus **short-horizon relative yaw (`<= 10 s`)** only — never absolute world/compass heading.
4. **IMU Sign Verification Caveat:** `TOBII_SENSOR_TO_BODY` assumes the documented Tobii `+y = up` convention. Empirical sign verification on real MAESTRO turn-onset windows via Stage 1 `--sign-npz` is mandatory before claiming real-data IMU-DOA alignment.
5. **Oracle-DOA Proxy:** Static `MAESTRO_SPEAKER_AZIMUTH_DEG = (-67.5, -22.5, +22.5, +67.5)` is strictly an **Oracle-DOA geometric proxy**, not a microphone-array DOA estimator.
6. **Topology B & C Boundary:** Topology B (`BeamformerRendererAdapter`) is an architectural adapter only; Topology C (`MonoExtractionBoundary`) requires an external causal speech separator. Neither claims end-to-end acoustic gain on overlapping mixtures yet.
7. **Clustered Inference Discipline:** On MAESTRO (5 overlapping 10 s windows per 30 s trial, shared content across subjects), window-level McNemar p-values are nominal only; primary claims require content- and subject-clustered bootstrap 95% CIs.
8. **Synthetic Non-Performance Rule:** Results from `--synthetic-smoke` validate software contracts, causality, equivariance, and latency plumbing only.

---

## 5. Exact Kaggle Commands to Run Stages 1–6 on Real Data

Adjust `/kaggle/input/...` and `/kaggle/working/...` paths to match your mounted Kaggle datasets:

```bash
# Stage 1: Extract pure H1b couple_logits (zero spatial_heads) & verify Tobii gyro_axis_sign
python scripts/64_extract_pure_h1b_couple_logits.py \
  --ckpt-root /kaggle/input/gaze-aad-h1b-ckpts \
  --manifest /kaggle/input/maestro-preprocessed/split_manifest_52_12_16_20.json \
  --data-npz /kaggle/input/maestro-preprocessed/maestro_windows.npz \
  --sign-npz /kaggle/input/maestro-preprocessed/maestro_imu_turns.npz \
  --out-dir /kaggle/working/stage1_pure_couple

# Stage 2: Train DynamicCandidateAADNet on pure couple_logits + fit temperature T on calibration_16
python scripts/62_dynamic_candidate_aad_train.py \
  --gaze-cache-npz /kaggle/input/maestro-preprocessed/gaze_cache.npz \
  --pure-couple-logits-npz /kaggle/working/stage1_pure_couple/pure_couple_logits.npz \
  --meta-npz /kaggle/input/maestro-preprocessed/maestro_meta.npz \
  --split-manifest /kaggle/input/maestro-preprocessed/split_manifest_52_12_16_20.json \
  --imu-seq-npz /kaggle/input/maestro-preprocessed/imu_seq.npz \
  --out-dir /kaggle/working/stage2_dynamic_core

# Stage 4: Real MAESTRO .flac 4-speaker benchmark (Controllers A/B/C, dynamic K_t episodes)
python scripts/63_product_audio_benchmark.py \
  --flac-dir /kaggle/input/maestro-audio/flac \
  --out-dir /kaggle/working/stage4_audio_benchmark

# Stage 5: Full 8-control negative-control suite on outer_test_20
python scripts/65_dynamic_aad_negative_controls.py \
  --ea-logits-npz /kaggle/working/stage1_pure_couple/pure_couple_logits.npz \
  --audio-dir /kaggle/input/maestro-audio/flac \
  --output-json /kaggle/working/stage5_negative_controls/summary.json

# Stage 6: Paced 1.0x real-time end-to-end streaming replay with MELT telemetry
python scripts/66_dynamic_aad_streaming_e2e.py \
  --data-npz /kaggle/working/stage1_pure_couple/pure_couple_logits.npz \
  --selector-ckpt /kaggle/working/stage2_dynamic_core/selector_best.pt \
  --flac-dir /kaggle/input/maestro-audio/flac \
  --filter-mode hmm \
  --controller-mode A_conf \
  --hop-sec 0.5 \
  --speedup 1.0 \
  --out-dir /kaggle/working/stage6_streaming_e2e
```
