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

### 1.2 Methodological Comparison vs. Official MAESTRO & Non-Novelty Guardrails

> **Statistical note on Section 1.1:** All official MAESTRO standard deviations above are population standard deviations (`ddof=0`) computed across the `5` within-subject folds or `16` LOSO folds in the `mean` summary of `results_*_{within,loso}.json`. In the 20-permutation null test, `perm_p = 0.0476` (`1 / 21`) is the minimum achievable p-value floor.  
> **Non-novelty disclaimer:** All numbers in Section 1.1 and the `SpatialHead` / `CouplingHead` architectures belong solely to the official MAESTRO prior-art benchmark and are cited strictly as reference context without any novelty claim.

| Dimension | Official MAESTRO (`res_*_w10_h5_qmatch`) | Stage 3.6 / 3.8 Confirmatory Protocol |
|---|---|---|
| **Splits** | `within` uses 5-fold content split carved into `inner_tr` / `inner_vl` (`inner_val_frac=0.2`, ~64/16/20, no separate calibration split); `loso` layers a 20% global content holdout atop 16 held-out subjects. | Locked 5-fold content-disjoint `52 / 12 / 16 / 20` (`Train / Inner-Val / Calibration / Outer-Test`) across all 8,000 windows; `calibration_gidx` is untouched by all base model weights and early stopping. |
| **Gaze Preprocessing** | Non-causal `dataloader.py`: slices `[t_start - 0.1, t_end + 0.1]`, linearly interpolates across NaNs, applies zero-phase `sosfiltfilt` (10 Hz), and applies full-trial z-scoring. | Strictly separates `preprocess_gaze_offline_compat` (parity baseline only) from strictly causal `preprocess_gaze_causal` (past-only ZOH, gap-aware causal IIR `sosfilt`, no future interpolation or trial-level z-score). |
| **Pupil Handling** | Merges `R_pupil.fillna(L_pupil)` into 1 combined channel (`N_GAZE_CH=6`). | Preserves `L_pupil` and `R_pupil` strictly separate (`16` causal channels including 4 explicit validity masks and 5 `gap_sec` age channels). |
| **Missing Trials** | Skips entire missing trials (`return None`), evaluating fewer windows (e.g., `zeros_accuracy = 0.2497` vs `0.25` exact due to missing `S02` trials). | Retains all `8,000` aligned global indices, distinguishes file presence (`1,598/1,600` trials = `7,990` file-present windows) from window usability (`has_gaze` = `7,511/8,000` valid gaze windows; `489` invalid = `6.11%`), and never silently drops rows. |
| **Architecture & Fusion** | `SpatialHead` (centred `DilatedEncoder` + `[mean_t, std_t]` pooling -> 4 loudspeaker logits with zero audio input); `late_fusion.py` learns softmax weights on `inner_tr`/`inner_vl`. | Adds causal tabular feature ablations (`G1..G6`), causal `1D-TCN`, Phase E spatial shortcut controls, Phase D multi-speaker Ridge TRF, and fold-specific `calibration_gidx` fusion against frozen Stage 3.6 `M0` (**49.60%** all / **49.57%** 7,990 valid IMU / **57.19%** 30s in `STAGE_3_6_CONFIRMATORY_REPORT.md`, using 6-ch causal EEG + causal IMU + 8-band Gammatone envelopes). |

---

## 2. Dataset Coverage & Synchronization Audit

Verified against `aspire-osu/maestro-eeg-dataset` at pinned revision `534710be3a1132a83774bb6a80b7bf3f69a6d511`:
- **EEG & Timing**: 1,680 files (16 subjects × 105 trials: 1,600 `eval` + 80 `training`).
- **Gaze & IMU**: 1,678 files each. The exact 2 missing files are `subject=S02/trial=eval_077.parquet` and `subject=S02/trial=eval_078.parquet` (10 file-absent windows at indices `880..889` in `stage3_6_oof_predictions.npz`, leaving `7,990 / 8,000` file-present windows and **7,511 / 8,000** valid `has_gaze` windows after accounting for 479 additional windows with zero valid 2D gaze samples).
- **Synchronization**: Reuses `src/synchronization/timing_parser.py` (`parse_timing_json`, `TrialTimingInfo.gaze_trim_sec = (anchor_unix - tobii_recording_start_unix) + gaze_t_first`); `load_gaze_trial` canonicalizes non-finite/non-monotonic/duplicate Tobii timestamps defensively.

---

## 3. Implemented Stage 3.8 Pipelines & Causal Audit Safeguards

- **Phase A (`scripts/57_stage3_8_gaze_data_audit.py`)**: Audits schema, coverage, timestamp monotonicity, `t_raw_first` vs `gaze_t_first` alignment, NaN rates, and L/R pupil correlation with multi-threaded HF prefetch (`--num-workers`).
- **Phase B (`src/data/gaze_loader.py`, `src/preprocessing/gaze_preprocessing.py`, `src/preprocessing/gaze_features.py`)**:
  - `preprocess_gaze_offline_compat`: Exact non-causal official MAESTRO reproduction.
  - `preprocess_gaze_causal`: Strictly causal past-only ZOH (`max_hold_sec=0.5`) with **gap-aware segment-wise IIR re-initialization** (`sosfilt` with `sosfilt_zi` per contiguous valid segment so post-dropout `0.0` steps never bleed into valid samples), `gap_sec = clip(max(gx_gap, gy_gap), 0, 5.0)` independent of pupil-only NaNs, and separate `L_pupil` / `R_pupil`.
  - Feature groups `G1_spatial`, `G2_dynamics`, `G3_fixation` (causal I-VT requiring `gap <= 0.06` so held dropouts are never counted as fixations), `G4_saccade`, `G5_pupillometry` (L/R separate + blink-hold detection via `any_invalid | (gap > 0.06)`), and `G6_quality`. Note: `O6c` (`G2–G5`) removes `G1` but still retains `fix_x_mean`, `fix_y_mean`, `sacc_dir_asym`, and `sacc_net_dx`.
- **Shortcut-Resistant O10 & O11 (`src/models/o10_nonspatial_pupil.py`, `scripts/61_stage3_8_o10_nonspatial_pupil.py`)**:
  - `O10_strict_nonspatial_pupil_tcn`: Primary `strict_nonspatial_pupil_model` receiving **only** `("L_pupil", "R_pupil", "dL_pupil_dt", "dR_pupil_dt")` with an enforced allowlist, separate `has_pupil` eligibility (`both_eyes_fresh_frac >= 0.50`), per-timestep `LayerNorm` (no cross-time `GroupNorm`/`BatchNorm`), causal left-padded dilated convolutions, endpoint readout `h[:, :, -1]`, whole-trial within-subject permutation testing, metadata controls, 16-fold LOSO, and Phase F integration (`M1-O10`, `M2-O10`, `M4-O10`).
  - `O11_nonspatial_event`: Secondary exploratory event-summary baseline excluding `fix_x_mean`, `fix_y_mean`, `sacc_dir_asym`, `sacc_net_dx`, `sacc_amp_mean`, `sacc_peak_speed`, and all `G1`/`G2`/`G6` features.
  - **Scientific scope**: MAESTRO maps speaker classes 1..4 to fixed physical azimuths (`-67.5°, -22.5°, +22.5°, +67.5°`). Above-chance decoding in `O10` establishes predictive non-positional pupil information under this fixed-location paradigm, not location-independent auditory attention without target-to-location counterbalancing.
- **Phase C & E (`scripts/58_stage3_8_ocular_baselines.py`)**: Evaluates `O0`–`O9` on the locked `52/12/16/20` split with train-fold `SimpleImputer(strategy="median")` for missing-eye/3D features, valid-sample-masked `CausalGazeTCN` normalization, **per-window causal spatial demeaning** (`E_ctrl_per_window_demeaned_G1_G5__logreg`, recentered to `0.5`/`0.0`, zero future lookahead), `G6` quality-only & window-shuffle controls, 5s/10s/15s/30s sweep, optional 16-fold LOSO, fold-specific `cal_logits_*_f{k}` calibration exports, and `stage3_8_gaze_v3` cache provenance (including per-channel `gaze2d_gap_sec`, `gaze3d_gap_sec`, `L_pupil_gap_sec`, and `R_pupil_gap_sec`).
- **Phase D (`scripts/59_stage3_8_ocular_speech_tracking.py`)**: Multi-speaker Ridge TRF (4 candidate streams: broadband envelope + acoustic onset) predicting 7 separate ocular signals over a nuisance-only baseline, applying **sample-level post-lag valid + freshness masking** (`gap <= 0.06` s per channel for `gaze2d`, `L_pupil`, and `R_pupil` targets, plus valid-eye-only `pupil_deriv`), strictly causal (`[0, +0.75] s`) vs symmetric (`[-0.5, +0.75] s`) vs `noncausal_only` (`[-0.5, -0.0625] s`) lags, **within-subject blocked trial-level** speaker permutations (`n_perm >= 1000`, a **conditional test-set label-association permutation test** conditioned on the fixed fold-trained TRF weights), BH-FDR `perm_p_value_fdr` across the 7 targets, and fail-fast verification of all 1,600 audio trials.
- **Phase F (`scripts/60_stage3_8_ocular_fusion.py`)**: Evaluates `M0` (Frozen Stage 3.6 EEG+IMU), `M1` (Ocular), `M2` (EEG `H1b` + Ocular), `M3` (pure IMU `M1v2` + Ocular and `M3b` WarmJoint + Ocular), and `M4` (EEG+IMU+Ocular) using the **predeclared primary** causal ocular model (`O6_causal_G1_G5__logreg` / `probs_O6_causal_G1_G5__logreg`, keeping `O7_causal_tcn` / `probs_O7_causal_tcn` strictly as an **optional secondary** model—never selected via outer-test `acc_10s_*`), **strictly fold-specific `calibration_gidx` logits** (frozen Stage 3.6 worker `cal` + RichEEG96 exact 5-stream `M0` `cal` parity when `--b2-cache-dir` is supplied + Stage 3.8 `cal_logits_*_f{k}`), paired cluster-bootstrap 95% CIs (window & valid-gaze), and 10s/30s trial-level McNemar p-values.

---

## 4. Verification Summary

- **Verified locally**: All unit tests (`test_gaze_loader.py`, `test_gaze_preprocessing.py`, `test_gaze_features.py`) and end-to-end synthetic smoke tests (`test_stage3_8_gaze_study.py`), including bit-for-bit strict-prefix causality invariance of `preprocess_gaze_causal`.
- **Pending Kaggle execution**: Real-data MAESTRO numbers for Phases A, C, D, E, and F (requires `HF_TOKEN` on Kaggle; see [STAGE3_8_KAGGLE_EXECUTION_GUIDE.md](file:///c:/Users/lokes/OneDrive/Documents/GitHub/gaze_aad/docs/STAGE3_8_KAGGLE_EXECUTION_GUIDE.md)).
