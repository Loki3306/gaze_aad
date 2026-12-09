# MAESTRO EEG-Only Model & Preprocessing Block Audit

## 1. Architecture & Normalization Review (`src/models/ref_c_aad.py`, `src/models/eeg_backbones.py`)

### 1.1 `RefCAADModel` Baseline (`ref_c`)
- **EEG Encoder (`DilatedEncoder`)**:
  - `1x1` spatial Conv1d (`6 -> 8`), 5 dilated temporal Conv1d blocks (`kernel=3`, dilations `1, 2, 4, 8, 16`, `16` channels), linear projection `16 -> 16`.
  - Convolutional receptive field: `RF = 63` (`~984 ms` at 64 Hz), symmetric center crop `bw = 31` (`640 -> 578` samples).
- **Audio Encoder (`DilatedEncoder`)**:
  - `1 -> 8` Conv1d + 5 dilated temporal blocks (`RF = 63`, symmetric center crop `640 -> 578`).
- **Coupling Head (`StableCouplingHead`)**:
  - Time-centred Pearson correlation `corr(b, a)` with `norm_tol = 1e-4` guard mapping zero/near-constant EEG to exact zero correlation (`zero_eeg` = `25.00%`).
  - Supports global pooling (`n_segments=1`) and segmented temporal pooling (`n_segments=3, 5`).
- **Spatial & Adversary Heads**:
  - `SpatialHead` + `AudioOnlyAdversary` attached to `RefCAADModel`; `scripts/24_train_ref_c.py` now exposes `--w-adv` alongside `--w-aux` and logs their loss and gradient norms separately.

### 1.2 Why `GroupNorm(1, C)` vs `step_layer` Matters for Boundary Independence
- `GroupNorm(1, C)` computes statistics across **all `C` channels AND all `T` timesteps** (`640` samples). Thus, boundary samples (`0..30`, `609..639`) still influence interior normalized activations (`31..608`) even after symmetric cropping.
- `step_layer` (`LayerNorm` over channel dimension `C` per timestep) normalizes each timestep independently, preserving strict boundary independence when paired with symmetric center cropping (verified in `tests/test_ref_c_aad.py::test_ref_c_boundary_perturbation_step_layer_vs_group`).
- Empirical comparison on `seg5`: `GroupNorm` (`39.45%`) vs `step_layer` (`39.20%`) showed minimal degradation (`-0.25 pp`).

### 1.3 Alternative Backbones (`msr_tcn`, `eegnet_tcn`, `eeg_conformer`, `graph_tcn`)
- All four alternative backbones preserve symmetric center cropping (`578` samples) and exact `zero_eeg` invariance (`25.00%`).
- Under `GroupNorm` on the legacy `v1_legacy` pipeline, all four regressed sharply (`26.19%`–`29.44%` vs `39.45%` for `Ref-C`).
- `graph_tcn` has **not** yet been evaluated under `step_layer` on Kaggle (the logged run used `norm=group`).
- Before adding further deep architectures, the repaired `v2_repaired` + `abs_time_pad` + `L3` pipeline and classical linear baselines (`Ridge`, `ForwardTRF`, `CCA`) must establish the true signal floor.

## 2. Bad-Channel Observability & Policy (`src/preprocessing/montage.py`, `src/data/maestro_builder.py`)
- Added `compute_channel_diagnostics(eeg_tc, ch_names, bads=None)` returning `flat_channels`, `saturated_channels`, `ch_std`, `ch_rms`, `ch_kurtosis`, `ch_mad`, `mean_inter_ch_corr`, and `bad_mask`.
- `filter_reference_subset_eeg()` and `preprocess_subset_and_align_eeg()` now support `bad_ch_policy`:
  - `keep`: Historical behavior (exclude bad channels from CAR mean, retain all 6 channels).
  - `mask_zero`: Exclude bad channels from CAR mean and zero out bad channels in the output tensor.
  - `exclude_trial`: In `build_eeg_subset_dataset()`, drop trials where `n_bad > max_bad_channels` (default `3`).
- `build_eeg_subset_dataset()` now returns `bad_channels_mask` and `trial_meta_bad_channels` in the dataset dictionary.

## 3. Classical Linear Baselines (`src/models/classical_baselines.py`)
Implemented three leak-free linear baselines sharing `DEFAULT_BASIL_LAGS = (0, 2, 4, 6, 8, 10, 12, 14, 16)` (0–250 ms at 64 Hz), interior-valid lag cropping without zero-padding, inner-validation hyperparameter selection, and exact zero-EEG invariance:
1. `BackwardRidgeDecoder`: Closed-form Ridge regression `(X^T X + alpha I)^{-1} X^T y` mapping multi-lag 6-channel EEG to speech envelope (`alpha` tuned on inner validation).
2. `ForwardTRFDecoder`: Per-channel Temporal Response Function predicting 6-channel EEG from multi-lag speech envelope, scored by mean Pearson correlation across channels.
3. `RegularizedCCADecoder`: Generalized eigenvalue regularized CCA (`scipy.linalg.eigh`) projecting both multi-lag EEG and multi-lag speech envelope into correlated canonical components.
