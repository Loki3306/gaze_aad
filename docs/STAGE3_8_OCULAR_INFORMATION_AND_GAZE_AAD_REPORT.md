# Stage 3.8: Ocular Information, Gaze-Based AAD & Ocular Speech Tracking Report

**Status:** Infrastructure, pipelines, prior-art audit, and synthetic validation **complete**; real-data HF execution **pending Kaggle run** (gated dataset `aspire-osu/maestro-eeg-dataset` requires `HF_TOKEN` configured on Kaggle).

---

## 1. Gate 0: Official MAESTRO Prior-Art Audit

Before implementing any Stage 3.8 model, we audited `references/aad_research/official_maestro/repo/` (`RESULTS.md`, `scripts/dataloader.py`, `scripts/model_classification.py`, and the 10-second `qmatch` result JSONs).

### 1.1 Official 10-Second Results (`res_within_w10_h5_qmatch` & `res_loso_w10_h5_qmatch`)

| Setting | Modality | Accuracy | Null Mean (Permuted) | Recording Contribution | Zeros-Input Acc | Perm p-val |
|---|---|---:|---:|---:|---:|---:|
| **Within-Subject** | `gaze` | `0.3758 ± 0.0175` | `0.2515` | `+0.1243` | `0.2497` | `0.0476` |
| Within-Subject | `imu` | `0.3875 ± 0.0213` | `0.2506` | `+0.1369` | `0.2503` | `0.0476` |
| Within-Subject | `gaze_imu` | `0.4351 ± 0.0246` | `0.2518` | `+0.1833` | `0.2503` | `0.0476` |
| Within-Subject | `eeg` | `0.4757 ± 0.0408` | `0.3163` | `+0.1595` | `0.3485` | `0.1333` |
| Within-Subject | `eeg_imu` | `0.5150 ± 0.0397` | `0.2777` | `+0.2373` | `0.2797` | `0.0476` |
| Within-Subject | `eeg_gaze` | `0.5527 ± 0.0179` | `0.2817` | `+0.2710` | `0.3518` | `0.0476` |
| Within-Subject | `eeg_gaze_imu` | `0.5493 ± 0.0146` | `0.2606` | `+0.2887` | `0.2691` | `0.0476` |
| **LOSO (16-fold)** | `gaze` | `0.3495 ± 0.0938` | `0.2501` | `+0.0994` | `0.2475` | `0.2083` |
| LOSO (16-fold) | `imu` | `0.3477 ± 0.0946` | `0.2519` | `+0.0957` | `0.2508` | `0.2351` |
| LOSO (16-fold) | `gaze_imu` | `0.4124 ± 0.0915` | `0.2502` | `+0.1622` | `0.2475` | `0.0982` |
| LOSO (16-fold) | `eeg` | `0.5019 ± 0.0698` | `0.2927` | `+0.2092` | `0.3219` | `0.0536` |
| LOSO (16-fold) | `eeg_imu` | `0.5093 ± 0.0782` | `0.2813` | `+0.2280` | `0.3059` | `0.0625` |
| LOSO (16-fold) | `eeg_gaze` | `0.5214 ± 0.1016` | `0.2699` | `+0.2515` | `0.2887` | `0.0476` |
| LOSO (16-fold) | `eeg_gaze_imu` | `0.5478 ± 0.1184` | `0.2793` | `+0.2685` | `0.3007` | `0.0476` |

### 1.2 Why Official MAESTRO Results Are Not Directly Comparable to Stage 3.6
1. **Non-causal gaze preprocessing**: Official `dataloader.py` slices `[t_start - 0.1, t_end + 0.1]`, performs linear interpolation across NaNs, applies zero-phase `sosfiltfilt` (10 Hz), and applies full-trial z-scoring.
2. **Pupil merging**: Official code computes `R_pupil.fillna(L_pupil)`, discarding left/right pupil asymmetry.
3. **Architecture**: Official `SpatialHead` treats gaze purely as a static/spatial 4-class speaker classifier without audio input, explicitly assuming gaze has no temporal relationship to speech envelopes (`model_classification.py` lines 48–53).
4. **Split protocol**: Stage 3.6 uses a locked 5-fold content-disjoint 52/12/16/20 split (Train/Inner-Val/Calibration/Outer-Test) with 6-channel temporal EEG + causal IMU, achieving **49.60%** (8,000 windows) / **49.57%** (7,990 valid-IMU windows) and **57.19%** 30s trial accuracy.

---

## 2. Dataset Coverage & Synchronization Audit

Verified against `aspire-osu/maestro-eeg-dataset` at pinned revision `534710be3a1132a83774bb6a80b7bf3f69a6d511`:
- **EEG & Timing**: 1,680 files (16 subjects × 105 trials: 1,600 `eval` + 80 `training`).
- **Gaze & IMU**: 1,678 files each. The exact 2 missing files are `subject=S02/trial=eval_077.parquet` and `subject=S02/trial=eval_078.parquet` (matching the 10 missing windows at indices `880..889` in `stage3_6_oof_predictions.npz`, leaving **7,990 / 8,000** valid windows).
- **Synchronization**: Reuses `src/synchronization/timing_parser.py` (`parse_timing_json`, `TrialTimingInfo.gaze_trim_sec = (anchor_unix - tobii_recording_start_unix) + gaze_t_first`).

---

## 3. Implemented Stage 3.8 Pipelines & Modules

- **Phase A (`scripts/57_stage3_8_gaze_data_audit.py`)**: Audits schema, coverage, timestamp monotonicity, `gaze_trim_sec` formula consistency, NaN rates, and L/R pupil correlation.
- **Phase B (`src/data/gaze_loader.py`, `src/preprocessing/gaze_preprocessing.py`, `src/preprocessing/gaze_features.py`)**:
  - `preprocess_gaze_offline_compat`: Exact non-causal official MAESTRO reproduction.
  - `preprocess_gaze_causal`: Strictly causal past-only ZOH with `max_hold_sec`, steady-state `sosfilt` (10 Hz), explicit `*_valid` and `gap_sec` provenance, and separate `L_pupil` / `R_pupil`.
  - Feature groups `G1_spatial`, `G2_dynamics`, `G3_fixation` (causal I-VT), `G4_saccade`, `G5_pupillometry` (L/R separate + blink heuristics), `G6_quality`.
- **Phase C & E (`scripts/58_stage3_8_ocular_baselines.py`)**: Baselines `O0`–`O9` on locked 52/12/16/20 split, plus spatial shortcut controls (trial-demeaned gaze, `G6` quality-only confound, no-spatial `G2–G5`, window-shuffle control), 5s/10s/15s/30s sweep, and optional 16-fold LOSO.
- **Phase D (`scripts/59_stage3_8_ocular_speech_tracking.py`)**: Multi-speaker Ridge TRF (4 candidate streams: broadband envelope + acoustic onset) predicting 7 separate ocular signals over a nuisance-only baseline, comparing strictly causal (`[0, +0.75] s`) vs symmetric (`[-0.5, +0.75] s`) lags, with 1,000-permutation significance and negative controls.
- **Phase F (`scripts/60_stage3_8_ocular_fusion.py`)**: Evaluates `M0` (Frozen Stage 3.6 EEG+IMU), `M1` (Ocular), `M2` (EEG+Ocular), `M3` (IMU+Ocular), and `M4` (EEG+IMU+Ocular) with fold-specific calibration-only fusion weights, cluster-bootstrap 95% CIs, McNemar p-values, and disagreement analysis.

---

## 4. Verification Summary

- **Verified locally**: All unit tests (`test_gaze_loader.py`, `test_gaze_preprocessing.py`, `test_gaze_features.py`) and end-to-end synthetic smoke tests (`test_stage3_8_gaze_study.py`), including bit-for-bit strict-prefix causality invariance of `preprocess_gaze_causal`.
- **Pending Kaggle execution**: Real-data MAESTRO numbers for Phases A, C, D, E, and F (requires `HF_TOKEN` on Kaggle; see [STAGE3_8_KAGGLE_EXECUTION_GUIDE.md](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/docs/STAGE3_8_KAGGLE_EXECUTION_GUIDE.md)).
